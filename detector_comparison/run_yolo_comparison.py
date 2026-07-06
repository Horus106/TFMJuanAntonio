"""
Compara el clasificador prioritario con un detector YOLO preentrenado.

La comparacion es cualitativa/semi-cuantitativa: YOLO COCO no detecta clases
fire/collapse/flood como tal, pero sus detecciones ayudan a inspeccionar
contexto, objetos y posibles fuentes de confusion del clasificador.
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[1]


DEFAULT_PREDICTIONS = (
    "results/classification_priority_fire_collapse_flood_cache160_pretrained_lr1e4_ls01_epochs10_test_eval/"
    "test_predictions.csv"
)


CONFUSION_PAIRS = [
    ("collapse", "fire"),
    ("fire", "collapse"),
    ("flood", "collapse"),
    ("flood", "fire"),
    ("collapse", "flood"),
    ("fire", "flood"),
]


def resolve_path(path_value):
    path = Path(path_value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def read_csv(path):
    with path.open("r", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def write_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def safe_name(value):
    return "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in value)


def add_sample(selected, seen, row, group):
    key = row["relative_path"]
    if key in seen:
        return False
    item = dict(row)
    item["sample_group"] = group
    item["is_correct"] = str(row["true_id"] == row["pred_id"])
    selected.append(item)
    seen.add(key)
    return True


def select_samples(rows, per_class, per_pair, high_conf_errors):
    selected = []
    seen = set()

    by_true = defaultdict(list)
    by_pair = defaultdict(list)
    errors = []

    for row in rows:
        true_class = row["true_class"]
        pred_class = row["pred_class"]
        is_correct = row["true_id"] == row["pred_id"]
        if is_correct:
            by_true[true_class].append(row)
        else:
            by_pair[(true_class, pred_class)].append(row)
            errors.append(row)

    for class_name in sorted(by_true):
        class_rows = sorted(by_true[class_name], key=lambda item: float(item["pred_confidence"]), reverse=True)
        for row in class_rows[:per_class]:
            add_sample(selected, seen, row, f"correct_{class_name}")

    for true_class, pred_class in CONFUSION_PAIRS:
        pair_rows = sorted(
            by_pair[(true_class, pred_class)],
            key=lambda item: float(item["pred_confidence"]),
            reverse=True,
        )
        for row in pair_rows[:per_pair]:
            add_sample(selected, seen, row, f"error_{true_class}_to_{pred_class}")

    high_conf = sorted(errors, key=lambda item: float(item["pred_confidence"]), reverse=True)
    for row in high_conf[:high_conf_errors]:
        add_sample(selected, seen, row, "high_confidence_error")

    for index, row in enumerate(selected):
        row["sample_id"] = f"{index:04d}"

    return selected


def run_detector(samples, model_path, output_dir, conf, imgsz, device, save_annotated):
    model = YOLO(str(model_path))
    detections = []
    image_summaries = []
    annotated_dir = output_dir / "annotated"
    if save_annotated:
        annotated_dir.mkdir(parents=True, exist_ok=True)

    for sample in samples:
        image_path = Path(sample.get("source_image_path") or sample["image_path"])
        if not image_path.exists():
            image_path = Path(sample["image_path"])

        results = model.predict(
            source=str(image_path),
            conf=conf,
            imgsz=imgsz,
            device=device,
            verbose=False,
        )
        result = results[0]
        boxes = result.boxes
        names = result.names
        label_counter = Counter()

        if boxes is not None:
            for det_index, box in enumerate(boxes):
                cls_id = int(box.cls.item())
                yolo_class = names[cls_id]
                confidence = float(box.conf.item())
                x1, y1, x2, y2 = [float(value) for value in box.xyxy[0].tolist()]
                label_counter[yolo_class] += 1
                detections.append(
                    {
                        "sample_id": sample["sample_id"],
                        "sample_group": sample["sample_group"],
                        "relative_path": sample["relative_path"],
                        "true_class": sample["true_class"],
                        "classifier_pred_class": sample["pred_class"],
                        "classifier_confidence": sample["pred_confidence"],
                        "det_index": det_index,
                        "yolo_class_id": cls_id,
                        "yolo_class": yolo_class,
                        "yolo_confidence": round(confidence, 6),
                        "x1": round(x1, 2),
                        "y1": round(y1, 2),
                        "x2": round(x2, 2),
                        "y2": round(y2, 2),
                    }
                )

        annotated_path = ""
        if save_annotated:
            plotted = result.plot()
            filename = (
                f"{sample['sample_id']}_"
                f"{safe_name(sample['sample_group'])}_"
                f"{safe_name(sample['true_class'])}_to_{safe_name(sample['pred_class'])}.jpg"
            )
            annotated_path = str((annotated_dir / filename).resolve())
            cv2.imwrite(annotated_path, plotted)

        image_summaries.append(
            {
                "sample_id": sample["sample_id"],
                "sample_group": sample["sample_group"],
                "relative_path": sample["relative_path"],
                "true_class": sample["true_class"],
                "classifier_pred_class": sample["pred_class"],
                "classifier_confidence": sample["pred_confidence"],
                "yolo_num_detections": sum(label_counter.values()),
                "yolo_detected_classes": ";".join(sorted(label_counter)),
                "yolo_detected_counts": ";".join(
                    f"{label}:{count}" for label, count in sorted(label_counter.items())
                ),
                "source_image_path": str(image_path),
                "annotated_path": annotated_path,
            }
        )

    return detections, image_summaries


def summarize(samples, detections, image_summaries, args):
    sample_groups = Counter(row["sample_group"] for row in samples)
    sample_true = Counter(row["true_class"] for row in samples)
    sample_pred = Counter(row["pred_class"] for row in samples)
    yolo_classes = Counter(row["yolo_class"] for row in detections)
    images_with_detections = sum(int(row["yolo_num_detections"]) > 0 for row in image_summaries)

    return {
        "predictions_csv": str(resolve_path(args.predictions)),
        "model": str(resolve_path(args.model)),
        "output_dir": str(resolve_path(args.output_dir)),
        "sample_count": len(samples),
        "detected_boxes": len(detections),
        "images_with_yolo_detections": images_with_detections,
        "images_without_yolo_detections": len(image_summaries) - images_with_detections,
        "sample_groups": dict(sample_groups),
        "sample_true_classes": dict(sample_true),
        "sample_classifier_pred_classes": dict(sample_pred),
        "yolo_classes_seen": dict(yolo_classes.most_common()),
        "conf_threshold": args.conf,
        "imgsz": args.imgsz,
        "device": args.device,
        "note": (
            "YOLO preentrenado en COCO no contiene clases fire/collapse/flood; "
            "la comparacion sirve para inspeccion contextual y no como metrica directa "
            "equivalente al clasificador."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description="Compara clasificador prioritario con YOLO.")
    parser.add_argument("--predictions", default=DEFAULT_PREDICTIONS)
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--output-dir", default="results/detector_comparison_priority_yolov8n")
    parser.add_argument("--per-class", type=int, default=12)
    parser.add_argument("--per-pair", type=int, default=12)
    parser.add_argument("--high-conf-errors", type=int, default=24)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-annotated", action="store_true")
    args = parser.parse_args()

    predictions_path = resolve_path(args.predictions)
    model_path = resolve_path(args.model)
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = read_csv(predictions_path)
    samples = select_samples(rows, args.per_class, args.per_pair, args.high_conf_errors)

    sample_fieldnames = list(samples[0].keys()) if samples else []
    write_csv(output_dir / "sample_manifest.csv", samples, sample_fieldnames)

    detections, image_summaries = run_detector(
        samples=samples,
        model_path=model_path,
        output_dir=output_dir,
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device,
        save_annotated=not args.no_annotated,
    )

    detection_fieldnames = [
        "sample_id",
        "sample_group",
        "relative_path",
        "true_class",
        "classifier_pred_class",
        "classifier_confidence",
        "det_index",
        "yolo_class_id",
        "yolo_class",
        "yolo_confidence",
        "x1",
        "y1",
        "x2",
        "y2",
    ]
    write_csv(output_dir / "yolo_detections.csv", detections, detection_fieldnames)

    summary_fieldnames = [
        "sample_id",
        "sample_group",
        "relative_path",
        "true_class",
        "classifier_pred_class",
        "classifier_confidence",
        "yolo_num_detections",
        "yolo_detected_classes",
        "yolo_detected_counts",
        "source_image_path",
        "annotated_path",
    ]
    write_csv(output_dir / "image_detection_summary.csv", image_summaries, summary_fieldnames)

    summary = summarize(samples, detections, image_summaries, args)
    write_json(output_dir / "summary.json", summary)

    print(f"Output dir: {output_dir}")
    print(f"Samples: {len(samples)}")
    print(f"YOLO boxes: {len(detections)}")
    print(f"Images with detections: {summary['images_with_yolo_detections']}")
    print(f"Images without detections: {summary['images_without_yolo_detections']}")
    print("Top YOLO classes:")
    for class_name, count in list(summary["yolo_classes_seen"].items())[:15]:
        print(f"  {class_name}: {count}")


if __name__ == "__main__":
    main()
