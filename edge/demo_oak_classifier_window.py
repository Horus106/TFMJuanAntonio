"""
Demo visual del clasificador de incidentes en Luxonis OAK.

Muestra la imagen de la camara con la clase predicha, confianza, FPS y barras
de probabilidad para fire/flood/collapse/discard. Esta pensado para comprobar
empiricamente el comportamiento del blob exportado a OAK.

Uso recomendado:
    python edge/demo_oak_classifier_window.py

Controles:
    q / Esc  cerrar
    s        guardar captura en results/oak_demo_captures
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import depthai as dai
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.benchmark import FPSCounter
from utils.logger import get_logger


DEFAULT_BLOB = "models/classifier_oak/incidents_resnet18_oak_160_sh6.blob"
DEFAULT_CLASSES = "models/classifier_oak/incidents_resnet18_oak_160_classes.txt"
DEFAULT_LABELS = ["fire", "flood", "collapse", "discard"]
LABEL_COLORS = {
    "fire": (0, 80, 255),
    "flood": (255, 140, 20),
    "collapse": (80, 220, 220),
    "discard": (170, 170, 170),
}


def resolve_project_path(path_value):
    path = Path(path_value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def load_classes(path_value):
    path = resolve_project_path(path_value)
    if not path.exists():
        return DEFAULT_LABELS
    classes = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return classes or DEFAULT_LABELS


def build_pipeline(blob_path, input_size, fps):
    pipeline = dai.Pipeline()

    cam = pipeline.createColorCamera()
    cam.setPreviewSize(input_size, input_size)
    cam.setInterleaved(False)
    cam.setColorOrder(dai.ColorCameraProperties.ColorOrder.RGB)
    cam.setFps(fps)

    nn = pipeline.createNeuralNetwork()
    nn.setBlobPath(str(blob_path))
    nn.input.setBlocking(False)
    cam.preview.link(nn.input)

    xout_rgb = pipeline.createXLinkOut()
    xout_rgb.setStreamName("rgb")
    cam.preview.link(xout_rgb.input)

    xout_nn = pipeline.createXLinkOut()
    xout_nn.setStreamName("nn")
    nn.out.link(xout_nn.input)

    return pipeline


def softmax(logits):
    logits = np.asarray(logits, dtype=np.float32)
    logits = logits - np.max(logits)
    exp = np.exp(logits)
    return exp / np.sum(exp)


def decode_output(nn_packet, classes):
    layer_names = nn_packet.getAllLayerNames()
    if layer_names:
        raw = np.array(nn_packet.getLayerFp16(layer_names[0]), dtype=np.float32)
    else:
        raw = np.array(nn_packet.getFirstLayerFp16(), dtype=np.float32)
    raw = raw.reshape(-1)
    probs = softmax(raw[: len(classes)])
    pred_id = int(np.argmax(probs))
    return pred_id, probs


def draw_panel(frame, classes, probs, pred_id, fps_value, nn_fps):
    h, w = frame.shape[:2]
    panel_h = 150
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, panel_h), (0, 0, 0), -1)
    frame[:] = cv2.addWeighted(overlay, 0.68, frame, 0.32, 0)

    if probs is None:
        title = "Esperando inferencia..."
        color = (255, 255, 255)
        confidence = 0.0
    else:
        label = classes[pred_id]
        confidence = float(probs[pred_id])
        title = f"{label.upper()}  {confidence:.2f}"
        color = LABEL_COLORS.get(label, (255, 255, 255))

    cv2.putText(frame, title, (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    cv2.putText(
        frame,
        f"RGB FPS: {fps_value:.1f}   NN FPS: {nn_fps:.1f}",
        (14, 62),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (220, 220, 220),
        1,
    )

    x0, y0 = 14, 84
    bar_w, bar_h = max(120, w - 155), 12
    for idx, cls in enumerate(classes):
        y = y0 + idx * 16
        prob = 0.0 if probs is None else float(probs[idx])
        fill = int(bar_w * prob)
        color = LABEL_COLORS.get(cls, (200, 200, 200))
        cv2.putText(frame, cls, (x0, y + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 230, 230), 1)
        cv2.rectangle(frame, (x0 + 72, y), (x0 + 72 + bar_w, y + bar_h), (55, 55, 55), -1)
        cv2.rectangle(frame, (x0 + 72, y), (x0 + 72 + fill, y + bar_h), color, -1)
        cv2.putText(
            frame,
            f"{prob:.2f}",
            (x0 + 82 + bar_w, y + 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (230, 230, 230),
            1,
        )

    cv2.putText(
        frame,
        "q/Esc: salir   s: captura",
        (14, h - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (235, 235, 235),
        1,
    )


def main():
    parser = argparse.ArgumentParser(description="Demo visual OAK del clasificador de incidentes.")
    parser.add_argument("--blob", default=DEFAULT_BLOB, help="Ruta al blob MyriadX.")
    parser.add_argument("--classes", default=DEFAULT_CLASSES, help="Ruta a classes.txt.")
    parser.add_argument("--input-size", type=int, default=160, help="Resolucion cuadrada de entrada.")
    parser.add_argument("--camera-fps", type=int, default=30, help="FPS solicitado a la camara.")
    parser.add_argument("--window-scale", type=int, default=4, help="Escalado visual de la ventana.")
    parser.add_argument("--save-dir", default="results/oak_demo_captures", help="Directorio para capturas.")
    args = parser.parse_args()

    logger = get_logger("demo_oak_classifier_window", logfile=None, level="INFO")
    blob_path = resolve_project_path(args.blob)
    classes = load_classes(args.classes)
    save_dir = resolve_project_path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    if not blob_path.exists():
        raise FileNotFoundError(f"No existe el blob: {blob_path}")

    logger.info(f"Blob: {blob_path}")
    logger.info(f"Clases: {classes}")
    logger.info(f"Input size: {args.input_size}x{args.input_size}")

    pipeline = build_pipeline(blob_path, args.input_size, args.camera_fps)

    with dai.Device(pipeline) as device:
        q_rgb = device.getOutputQueue(name="rgb", maxSize=4, blocking=False)
        q_nn = device.getOutputQueue(name="nn", maxSize=4, blocking=False)

        fps_counter = FPSCounter()
        nn_timestamps = []
        probs = None
        pred_id = 0
        window_name = "OAK Incident Classifier Demo"

        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, args.input_size * args.window_scale, args.input_size * args.window_scale)

        logger.info("Demo iniciada. Pulsa q/Esc para salir, s para guardar captura.")

        while True:
            in_rgb = q_rgb.tryGet()
            in_nn = q_nn.tryGet()

            if in_rgb is None:
                time.sleep(0.001)
                continue

            if in_nn is not None:
                pred_id, probs = decode_output(in_nn, classes)
                now = time.time()
                nn_timestamps.append(now)
                nn_timestamps = [t for t in nn_timestamps if now - t <= 3.0]

            frame = in_rgb.getCvFrame()
            fps_value = fps_counter.tick() or 0.0
            nn_fps = len(nn_timestamps) / 3.0 if nn_timestamps else 0.0
            draw_panel(frame, classes, probs, pred_id, fps_value, nn_fps)

            display = cv2.resize(frame, (args.input_size * args.window_scale, args.input_size * args.window_scale))
            cv2.imshow(window_name, display)

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if key == ord("s"):
                label = classes[pred_id] if probs is not None else "pending"
                conf = 0.0 if probs is None else float(probs[pred_id])
                out_path = save_dir / f"oak_demo_{time.strftime('%Y%m%d_%H%M%S')}_{label}_{conf:.2f}.jpg"
                cv2.imwrite(str(out_path), display)
                logger.info(f"Captura guardada: {out_path}")

    cv2.destroyAllWindows()
    logger.info("Demo finalizada.")


if __name__ == "__main__":
    main()
