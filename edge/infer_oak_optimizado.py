"""
Inferencia YOLO optimizada en OAK usando NeuralNetwork + decodificacion ligera.

Esta version conserva el script original edge/infer_oak.py intacto y evita el
fallback CPU de Ultralytics en el bucle principal. La OAK ejecuta el blob y el
host solo decodifica la salida tipo YOLOv8/YOLOv5u, mucho mas ligero que inferir
el modelo completo en CPU.

Uso:
    python edge/infer_oak_optimizado.py --blob models/yolov5n_openvino.blob
"""
import argparse
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import depthai as dai
import numpy as np

from utils.benchmark import FPSCounter
from utils.io import load_config, load_labels
from utils.logger import get_logger


def _resolve_project_path(path_value):
    if not path_value:
        return None

    path = Path(path_value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def build_pipeline(blob_path: str, cfg: dict, preview_size):
    pipeline = dai.Pipeline()

    cam = pipeline.createColorCamera()
    cam.setPreviewSize(preview_size[0], preview_size[1])
    cam.setInterleaved(False)
    cam.setFps(int(cfg.get("camera", {}).get("fps", 30)))

    nn = pipeline.createNeuralNetwork()
    nn.setBlobPath(blob_path)
    nn.input.setBlocking(False)

    cam.preview.link(nn.input)

    xout_rgb = pipeline.createXLinkOut()
    xout_rgb.setStreamName("rgb")
    cam.preview.link(xout_rgb.input)

    xout_nn = pipeline.createXLinkOut()
    xout_nn.setStreamName("nn")
    nn.out.link(xout_nn.input)

    return pipeline


def decode_yolo_output(nn_packet, frame_shape, cfg):
    """Decodifica salidas YOLO anchor-free habituales: [1, 84, 8400] o [1, 8400, 84]."""
    model_cfg = cfg.get("model", {})
    conf_th = float(model_cfg.get("confidence_threshold", 0.4))
    iou_th = float(model_cfg.get("iou_threshold", 0.45))
    num_classes = int(model_cfg.get("num_classes", 80))
    input_w = int(model_cfg.get("input_width", 640))
    input_h = int(model_cfg.get("input_height", 640))
    frame_h, frame_w = frame_shape[:2]

    raw = np.array(nn_packet.getFirstLayerFp16(), dtype=np.float32)
    values_per_box = num_classes + 4

    if raw.size % values_per_box != 0:
        return []

    pred = raw.reshape(values_per_box, -1).T
    if pred.shape[0] < pred.shape[1] and pred.shape[1] != values_per_box:
        pred = pred.T

    boxes = pred[:, :4]
    class_scores = pred[:, 4 : 4 + num_classes]
    class_ids = np.argmax(class_scores, axis=1)
    confidences = class_scores[np.arange(class_scores.shape[0]), class_ids]
    keep = confidences >= conf_th

    if not np.any(keep):
        return []

    boxes = boxes[keep]
    class_ids = class_ids[keep]
    confidences = confidences[keep]

    scale_x = frame_w / input_w
    scale_y = frame_h / input_h
    decoded_boxes = []

    for x_center, y_center, width, height in boxes:
        x1 = int((x_center - width / 2) * scale_x)
        y1 = int((y_center - height / 2) * scale_y)
        box_w = int(width * scale_x)
        box_h = int(height * scale_y)
        decoded_boxes.append([x1, y1, box_w, box_h])

    nms_indices = cv2.dnn.NMSBoxes(decoded_boxes, confidences.tolist(), conf_th, iou_th)
    if len(nms_indices) == 0:
        return []

    detections = []
    for idx in np.array(nms_indices).flatten():
        x, y, width, height = decoded_boxes[idx]
        detections.append(
            {
                "x1": max(0, x),
                "y1": max(0, y),
                "x2": min(frame_w - 1, x + width),
                "y2": min(frame_h - 1, y + height),
                "label": int(class_ids[idx]),
                "confidence": float(confidences[idx]),
            }
        )

    return detections


def draw_detections(frame, detections, labels=None):
    h, w = frame.shape[:2]

    for det in detections:
        x1 = max(0, min(w - 1, int(det["x1"])))
        y1 = max(0, min(h - 1, int(det["y1"])))
        x2 = max(0, min(w - 1, int(det["x2"])))
        y2 = max(0, min(h - 1, int(det["y2"])))

        cls = int(det["label"])
        conf = float(det["confidence"])
        label = labels[cls] if labels and cls < len(labels) else str(cls)

        cv2.rectangle(frame, (x1, y1), (x2, y2), (10, 200, 255), 2)
        cv2.putText(
            frame,
            f"{label} {conf:.2f}",
            (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--blob", type=str, default=None, help="Ruta al .blob OpenVINO para MyriadX")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Ruta al config YAML")
    parser.add_argument("--headless", action="store_true", help="No mostrar ventana OpenCV")
    parser.add_argument("--frames", type=int, default=0, help="Numero de frames antes de cerrar; 0 = infinito")
    args = parser.parse_args()

    config_path = _resolve_project_path(args.config)
    cfg = load_config(str(config_path))

    blob_path = _resolve_project_path(args.blob or cfg.get("model", {}).get("blob_path"))
    labels_path = _resolve_project_path(cfg.get("model", {}).get("labels_path"))
    labels = load_labels(str(labels_path)) if labels_path else []

    logger = get_logger(
        "infer_oak_optimizado",
        logfile=cfg.get("logging", {}).get("file"),
        level=cfg.get("logging", {}).get("level", "INFO"),
    )

    if not blob_path:
        logger.error("No se proporciono blob path. Edita configs/config.yaml o pasa --blob.")
        return

    model_cfg = cfg.get("model", {})
    preview_size = (
        int(model_cfg.get("input_width", cfg.get("camera", {}).get("preview_width", 640))),
        int(model_cfg.get("input_height", cfg.get("camera", {}).get("preview_height", 640))),
    )

    logger.info(f"Usando NeuralNetwork + decodificacion host con preview_size={preview_size}.")
    logger.info(f"Blob: {blob_path}")

    pipeline = build_pipeline(str(blob_path), cfg, preview_size)

    with dai.Device(pipeline) as device:
        q_rgb = device.getOutputQueue(name="rgb", maxSize=4, blocking=False)
        q_nn = device.getOutputQueue(name="nn", maxSize=4, blocking=False)

        fps = FPSCounter()
        frame_count = 0
        detections = []
        window_name = "OAK Infer Optimizado"

        if not args.headless:
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

        logger.info("Iniciando inferencia optimizada en OAK...")

        while True:
            in_rgb = q_rgb.tryGet()
            in_nn = q_nn.tryGet()

            if in_rgb is None:
                time.sleep(0.001)
                continue

            frame = in_rgb.getCvFrame()
            frame_count += 1

            if in_nn is not None:
                detections = decode_yolo_output(in_nn, frame.shape, cfg)

            if detections:
                draw_detections(frame, detections, labels)

            cur_fps = fps.tick()
            if cur_fps:
                cv2.putText(frame, f"FPS: {cur_fps:.1f}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            if not args.headless:
                cv2.imshow(window_name, frame)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break

            if args.frames and frame_count >= args.frames:
                logger.info("Frames de prueba completados.")
                break

    if not args.headless:
        cv2.destroyAllWindows()

    logger.info("Terminando inferencia optimizada y cerrando dispositivo.")


if __name__ == "__main__":
    main()
