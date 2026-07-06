"""
Inferencia de clasificador de incidentes en OAK usando un blob MyriadX.

Este script esta pensado para blobs generados desde export_classifier_for_oak.py:
la red espera una imagen NCHW en rango [0,255] y realiza la normalizacion
ImageNet dentro del grafo ONNX convertido a blob.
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


DEFAULT_CLASSES = ["fire", "flood", "collapse", "discard"]


def resolve_project_path(path_value):
    path = Path(path_value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def load_classes(path_value):
    if not path_value:
        return DEFAULT_CLASSES
    path = resolve_project_path(path_value)
    if not path.exists():
        return DEFAULT_CLASSES
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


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


def decode_classifier_output(nn_packet, classes):
    layer_names = nn_packet.getAllLayerNames()
    if layer_names:
        raw = np.array(nn_packet.getLayerFp16(layer_names[0]), dtype=np.float32)
    else:
        raw = np.array(nn_packet.getFirstLayerFp16(), dtype=np.float32)

    if raw.ndim > 1:
        raw = raw.reshape(-1)

    probs = softmax(raw[: len(classes)])
    pred_id = int(np.argmax(probs))
    return {
        "class_id": pred_id,
        "label": classes[pred_id],
        "confidence": float(probs[pred_id]),
        "probs": probs,
    }


def draw_prediction(frame, prediction, fps_value):
    label = prediction["label"] if prediction else "waiting"
    confidence = prediction["confidence"] if prediction else 0.0
    text = f"{label} {confidence:.2f}"

    cv2.rectangle(frame, (8, 8), (360, 74), (0, 0, 0), -1)
    cv2.putText(frame, text, (18, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    if fps_value:
        cv2.putText(frame, f"FPS: {fps_value:.1f}", (18, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)


def main():
    parser = argparse.ArgumentParser(description="Inferencia OAK para clasificador fire/flood/collapse/discard.")
    parser.add_argument("--blob", required=True, help="Ruta al .blob generado para MyriadX")
    parser.add_argument("--classes", default="", help="Ruta a classes.txt")
    parser.add_argument("--input-size", type=int, default=224, help="Resolucion cuadrada de entrada")
    parser.add_argument("--fps", type=int, default=30, help="FPS solicitado a la camara")
    parser.add_argument("--headless", action="store_true", help="No mostrar ventana OpenCV")
    parser.add_argument("--frames", type=int, default=0, help="Numero de frames antes de cerrar; 0 = infinito")
    parser.add_argument("--nn-frames", type=int, default=0, help="Numero de inferencias NN antes de cerrar; 0 = infinito")
    parser.add_argument("--log-interval", type=int, default=30, help="Cada cuantos frames imprimir prediccion")
    args = parser.parse_args()

    blob_path = resolve_project_path(args.blob)
    classes = load_classes(args.classes)
    logger = get_logger("infer_oak_classifier", logfile=None, level="INFO")

    if not blob_path.exists():
        raise FileNotFoundError(f"No existe el blob: {blob_path}")

    logger.info(f"Blob: {blob_path}")
    logger.info(f"Clases: {classes}")
    logger.info(f"Input size: {args.input_size}x{args.input_size}")

    pipeline = build_pipeline(blob_path, args.input_size, args.fps)

    with dai.Device(pipeline) as device:
        q_rgb = device.getOutputQueue(name="rgb", maxSize=4, blocking=False)
        q_nn = device.getOutputQueue(name="nn", maxSize=4, blocking=False)

        fps_counter = FPSCounter()
        frame_count = 0
        nn_count = 0
        prediction = None
        window_name = "OAK Incident Classifier"
        start_time = time.time()

        if not args.headless:
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

        logger.info("Iniciando inferencia de clasificador en OAK...")

        while True:
            in_rgb = q_rgb.tryGet()
            in_nn = q_nn.tryGet()

            if in_rgb is None:
                time.sleep(0.001)
                continue

            frame = in_rgb.getCvFrame()
            frame_count += 1

            if in_nn is not None:
                nn_count += 1
                prediction = decode_classifier_output(in_nn, classes)
                if args.log_interval and frame_count % args.log_interval == 0:
                    probs_text = ", ".join(
                        f"{cls}={prediction['probs'][idx]:.3f}" for idx, cls in enumerate(classes)
                    )
                    logger.info(f"frame={frame_count} pred={prediction['label']} conf={prediction['confidence']:.3f} {probs_text}")

            current_fps = fps_counter.tick()

            if not args.headless:
                draw_prediction(frame, prediction, current_fps)
                cv2.imshow(window_name, frame)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break

            if args.frames and frame_count >= args.frames:
                logger.info("Frames de prueba completados.")
                break

            if args.nn_frames and nn_count >= args.nn_frames:
                logger.info("Inferencias NN de prueba completadas.")
                break

    if not args.headless:
        cv2.destroyAllWindows()

    elapsed = max(1e-9, time.time() - start_time)
    logger.info(
        f"Resumen: rgb_frames={frame_count} nn_inferences={nn_count} "
        f"elapsed_s={elapsed:.2f} rgb_fps={frame_count / elapsed:.2f} nn_fps={nn_count / elapsed:.2f}"
    )
    logger.info("Inferencia terminada.")


if __name__ == "__main__":
    main()
