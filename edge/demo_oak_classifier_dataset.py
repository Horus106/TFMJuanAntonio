"""
Demo visual del clasificador OAK usando imagenes del dataset.

El script toma muestras del manifest, envia cada imagen al blob MyriadX mediante
XLinkIn -> NeuralNetwork y muestra en una ventana la imagen, la etiqueta real,
la prediccion y las probabilidades por clase.

Uso recomendado:
    python edge/demo_oak_classifier_dataset.py

Controles:
    espacio / n  siguiente imagen
    p            imagen anterior
    s            guardar captura
    q / Esc      salir
"""
import argparse
import csv
import random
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

from utils.logger import get_logger


DEFAULT_BLOB = "models/classifier_oak/incidents_resnet18_oak_160_sh6.blob"
DEFAULT_CLASSES = "models/classifier_oak/incidents_resnet18_oak_160_classes.txt"
DEFAULT_MANIFEST = "datasets/incidents_manual_batches01_02_720_hflip_v1/manifest.csv"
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


def load_samples(manifest_path, classes, split, per_class, seed, include_augmented):
    grouped = {label: [] for label in classes}
    with manifest_path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            if split != "all" and row.get("split") != split:
                continue
            if not include_augmented and row.get("is_augmented", "0") == "1":
                continue
            label = row.get("target_class") or row.get("manual_label")
            if label not in grouped:
                continue
            image_path = Path(row.get("image_path", ""))
            if not image_path.exists():
                continue
            grouped[label].append(row)

    rng = random.Random(seed)
    samples = []
    for label in classes:
        rows = grouped[label]
        rng.shuffle(rows)
        samples.extend(rows[:per_class])

    rng.shuffle(samples)
    return samples


def build_pipeline(blob_path):
    pipeline = dai.Pipeline()

    xin = pipeline.createXLinkIn()
    xin.setStreamName("input")

    nn = pipeline.createNeuralNetwork()
    nn.setBlobPath(str(blob_path))
    nn.input.setBlocking(True)
    xin.out.link(nn.input)

    xout = pipeline.createXLinkOut()
    xout.setStreamName("nn")
    nn.out.link(xout.input)

    return pipeline


def image_to_imgframe(image_bgr, input_size, sequence_num):
    resized = cv2.resize(image_bgr, (input_size, input_size), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    planar = rgb.transpose(2, 0, 1).copy()

    frame = dai.ImgFrame()
    frame.setType(dai.ImgFrame.Type.RGB888p)
    frame.setWidth(input_size)
    frame.setHeight(input_size)
    frame.setSequenceNum(sequence_num)
    frame.setData(planar.flatten())
    return frame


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


def draw_prediction(image_bgr, row, classes, probs, pred_id, index, total, input_size):
    canvas_h = 760
    canvas_w = 1120
    canvas = np.full((canvas_h, canvas_w, 3), 22, dtype=np.uint8)

    img = image_bgr.copy()
    h, w = img.shape[:2]
    scale = min(680 / max(1, w), 680 / max(1, h))
    new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
    img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    x_img = 20 + (700 - new_w) // 2
    y_img = 40 + (680 - new_h) // 2
    canvas[y_img : y_img + new_h, x_img : x_img + new_w] = img

    true_label = row.get("target_class") or row.get("manual_label", "")
    pred_label = classes[pred_id]
    confidence = float(probs[pred_id])
    ok = pred_label == true_label
    status = "ACIERTA" if ok else "FALLA"
    status_color = (60, 220, 100) if ok else (60, 80, 255)

    x0 = 745
    cv2.putText(canvas, f"{index + 1}/{total}", (x0, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (235, 235, 235), 2)
    cv2.putText(canvas, status, (x0, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.95, status_color, 2)

    cv2.putText(canvas, "true", (x0, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)
    cv2.putText(canvas, true_label, (x0, 162), cv2.FONT_HERSHEY_SIMPLEX, 0.85, LABEL_COLORS.get(true_label, (255, 255, 255)), 2)

    cv2.putText(canvas, "pred", (x0, 212), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)
    cv2.putText(
        canvas,
        f"{pred_label} {confidence:.2f}",
        (x0, 244),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        LABEL_COLORS.get(pred_label, (255, 255, 255)),
        2,
    )

    cv2.putText(canvas, f"input OAK: {input_size}x{input_size}", (x0, 294), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)

    bar_w = 260
    bar_h = 18
    y0 = 335
    for cls_idx, cls in enumerate(classes):
        y = y0 + cls_idx * 42
        prob = float(probs[cls_idx])
        fill = int(bar_w * prob)
        color = LABEL_COLORS.get(cls, (200, 200, 200))
        cv2.putText(canvas, cls, (x0, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1)
        cv2.rectangle(canvas, (x0, y + 8), (x0 + bar_w, y + 8 + bar_h), (60, 60, 60), -1)
        cv2.rectangle(canvas, (x0, y + 8), (x0 + fill, y + 8 + bar_h), color, -1)
        cv2.putText(canvas, f"{prob:.3f}", (x0 + bar_w + 12, y + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1)

    source = row.get("relative_path") or row.get("image_path", "")
    downloaded_label = row.get("downloaded_label", "")
    cv2.putText(canvas, f"source: {source[:48]}", (20, 735), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (225, 225, 225), 1)
    cv2.putText(canvas, f"downloaded_label: {downloaded_label[:38]}", (745, 735), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
    cv2.putText(canvas, "space/n: siguiente   p: anterior   s: captura   q/Esc: salir", (20, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1)
    return canvas


def save_results(results_path, results):
    if not results:
        return
    fieldnames = [
        "index",
        "image_path",
        "true_label",
        "pred_label",
        "confidence",
        "correct",
        "probs",
        "relative_path",
        "downloaded_label",
    ]
    with results_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)


def main():
    parser = argparse.ArgumentParser(description="Demo OAK sobre imagenes del dataset por clase.")
    parser.add_argument("--blob", default=DEFAULT_BLOB, help="Ruta al blob MyriadX.")
    parser.add_argument("--classes", default=DEFAULT_CLASSES, help="Ruta a classes.txt.")
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST, help="Manifest CSV del dataset.")
    parser.add_argument("--split", default="test", choices=["train", "val", "test", "all"], help="Split de origen.")
    parser.add_argument("--per-class", type=int, default=8, help="Numero de imagenes por clase.")
    parser.add_argument("--seed", type=int, default=42, help="Semilla de muestreo.")
    parser.add_argument("--input-size", type=int, default=160, help="Resolucion de entrada del blob.")
    parser.add_argument("--include-augmented", action="store_true", help="Incluye imagenes aumentadas del manifest.")
    parser.add_argument("--auto-delay", type=float, default=0.0, help="Segundos antes de avanzar automaticamente; 0 = manual.")
    parser.add_argument("--save-dir", default="results/oak_dataset_demo", help="Directorio de capturas y CSV.")
    args = parser.parse_args()

    logger = get_logger("demo_oak_classifier_dataset", logfile=None, level="INFO")
    blob_path = resolve_project_path(args.blob)
    classes_path = resolve_project_path(args.classes)
    manifest_path = resolve_project_path(args.manifest)
    save_dir = resolve_project_path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    classes = load_classes(str(classes_path))
    samples = load_samples(manifest_path, classes, args.split, args.per_class, args.seed, args.include_augmented)
    if not samples:
        raise RuntimeError("No se encontraron muestras con los filtros seleccionados.")

    run_id = time.strftime("%Y%m%d_%H%M%S")
    results_path = save_dir / f"oak_dataset_demo_results_{run_id}.csv"

    logger.info(f"Blob: {blob_path}")
    logger.info(f"Manifest: {manifest_path}")
    logger.info(f"Split: {args.split}")
    logger.info(f"Muestras: {len(samples)} ({args.per_class} por clase maximo)")
    logger.info(f"Resultados CSV: {results_path}")

    pipeline = build_pipeline(blob_path)
    results_by_index = {}

    with dai.Device(pipeline) as device:
        q_in = device.getInputQueue(name="input")
        q_nn = device.getOutputQueue(name="nn", maxSize=1, blocking=True)
        window_name = "OAK Dataset Classifier Demo"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 1120, 760)

        index = 0
        while 0 <= index < len(samples):
            row = samples[index]
            image_path = Path(row["image_path"])
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                logger.warning(f"No se pudo leer: {image_path}")
                index += 1
                continue

            if row.get("augmentation") == "horizontal_flip":
                image = cv2.flip(image, 1)

            q_in.send(image_to_imgframe(image, args.input_size, index))
            pred_id, probs = decode_output(q_nn.get(), classes)

            true_label = row.get("target_class") or row.get("manual_label", "")
            pred_label = classes[pred_id]
            result = {
                "index": index,
                "image_path": str(image_path),
                "true_label": true_label,
                "pred_label": pred_label,
                "confidence": f"{float(probs[pred_id]):.6f}",
                "correct": int(pred_label == true_label),
                "probs": ";".join(f"{classes[i]}={float(probs[i]):.6f}" for i in range(len(classes))),
                "relative_path": row.get("relative_path", ""),
                "downloaded_label": row.get("downloaded_label", ""),
            }
            results_by_index[index] = result

            canvas = draw_prediction(image, row, classes, probs, pred_id, index, len(samples), args.input_size)
            cv2.imshow(window_name, canvas)

            delay_ms = max(1, int(args.auto_delay * 1000)) if args.auto_delay > 0 else 0
            key = cv2.waitKey(delay_ms) & 0xFF

            if args.auto_delay > 0 and key == 255:
                index += 1
                continue
            if key in (27, ord("q")):
                break
            if key in (ord("n"), ord(" "), 13, 255):
                index += 1
                continue
            if key == ord("p"):
                index = max(0, index - 1)
                continue
            if key == ord("s"):
                out_path = save_dir / f"oak_dataset_demo_{run_id}_{index:04d}_{true_label}_pred_{pred_label}.jpg"
                cv2.imwrite(str(out_path), canvas)
                logger.info(f"Captura guardada: {out_path}")
                continue

        cv2.destroyAllWindows()

    results = [results_by_index[idx] for idx in sorted(results_by_index)]
    save_results(results_path, results)
    if results:
        correct = sum(int(row["correct"]) for row in results)
        logger.info(f"Resumen demo: {correct}/{len(results)} correctas ({correct / len(results):.3f})")
    logger.info("Demo finalizada.")


if __name__ == "__main__":
    main()
