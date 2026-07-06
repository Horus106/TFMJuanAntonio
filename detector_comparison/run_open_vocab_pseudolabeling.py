"""
Pseudo-etiquetado open-vocabulary para fire/collapse/flood.

Usa YOLO-World de Ultralytics con prompts textuales para generar cajas
candidatas. Las cajas no se consideran ground truth: son pseudo-etiquetas que
deben revisarse antes de entrenar un detector supervisado.
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
from ultralytics import YOLOWorld


PROJECT_ROOT = Path(__file__).resolve().parents[1]


DEFAULT_PREDICTIONS = (
    "results/classification_priority_fire_collapse_flood_cache160_pretrained_lr1e4_ls01_epochs10_test_eval/"
    "test_predictions.csv"
)


PROMPT_GROUPS = {
    "fire": [
        "fire",
        "flames",
        "smoke",
        "wildfire",
        "burning building",
        "burning vehicle",
    ],
    "collapse": [
        "collapsed building",
        "rubble",
        "debris",
        "landslide",
        "rockslide",
        "sinkhole",
    ],
    "flood": [
        "flood",
        "flooded street",
        "flooded road",
        "flood water",
        "storm surge",
        "submerged car",
    ],
}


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


def select_rows(rows, per_class, include_errors):
    selected = []
    seen = set()

    grouped = defaultdict(list)
    for row in rows:
        key = row["true_class"]
        if include_errors and row["true_id"] != row["pred_id"]:
            key = f"error_{row['true_class']}_to_{row['pred_class']}"
        grouped[key].append(row)

    for group_name in sorted(grouped):
        items = sorted(grouped[group_name], key=lambda item: float(item["pred_confidence"]), reverse=True)
        count = 0
        for row in items:
            if row["relative_path"] in seen:
                continue
            item = dict(row)
            item["sample_group"] = group_name
            item["sample_id"] = f"{len(selected):04d}"
            selected.append(item)
            seen.add(row["relative_path"])
            count += 1
            if count >= per_class:
                break

    return selected


def prompt_to_group(prompt):
    for group_name, prompts in PROMPT_GROUPS.items():
        if prompt in prompts:
            return group_name
    return ""


def xyxy_to_yolo_norm(x1, y1, x2, y2, width, height):
    x_center = ((x1 + x2) / 2.0) / width
    y_center = ((y1 + y2) / 2.0) / height
    box_width = (x2 - x1) / width
    box_height = (y2 - y1) / height
    return x_center, y_center, box_width, box_height


def run_pseudolabeling(samples, args):
    output_dir = resolve_path(args.output_dir)
    annotated_dir = output_dir / "annotated"
    labels_dir = output_dir / "labels"
    images_dir = output_dir / "images"
    annotated_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)

    model = YOLOWorld(args.model)
    prompts = [prompt for prompts in PROMPT_GROUPS.values() for prompt in prompts]
    model.set_classes(prompts)
    prompt_to_id = {prompt: index for index, prompt in enumerate(prompts)}

    pseudo_rows = []
    image_rows = []
    prompt_counts = Counter()
    group_counts = Counter()

    for sample in samples:
        source_path = Path(sample.get("source_image_path") or sample["image_path"])
        if not source_path.exists():
            source_path = Path(sample["image_path"])

        result = model.predict(
            source=str(source_path),
            conf=args.conf,
            imgsz=args.imgsz,
            device=args.device,
            verbose=False,
        )[0]

        image = cv2.imread(str(source_path))
        if image is None:
            continue
        height, width = image.shape[:2]

        image_name = f"{sample['sample_id']}_{safe_name(sample['relative_path'])}.jpg"
        label_name = f"{Path(image_name).stem}.txt"
        copied_image_path = images_dir / image_name
        cv2.imwrite(str(copied_image_path), image)

        yolo_label_lines = []
        detections_for_image = 0
        boxes = result.boxes
        names = result.names
        if boxes is not None:
            for det_index, box in enumerate(boxes):
                cls_id = int(box.cls.item())
                prompt = names[cls_id]
                confidence = float(box.conf.item())
                x1, y1, x2, y2 = [float(value) for value in box.xyxy[0].tolist()]
                x_center, y_center, box_width, box_height = xyxy_to_yolo_norm(
                    x1, y1, x2, y2, width, height
                )
                prompt_group = prompt_to_group(prompt)
                prompt_counts[prompt] += 1
                group_counts[prompt_group] += 1
                detections_for_image += 1

                yolo_label_lines.append(
                    f"{prompt_to_id[prompt]} {x_center:.6f} {y_center:.6f} {box_width:.6f} {box_height:.6f}"
                )
                pseudo_rows.append(
                    {
                        "sample_id": sample["sample_id"],
                        "relative_path": sample["relative_path"],
                        "true_class": sample["true_class"],
                        "classifier_pred_class": sample["pred_class"],
                        "classifier_confidence": sample["pred_confidence"],
                        "det_index": det_index,
                        "prompt_id": prompt_to_id[prompt],
                        "prompt": prompt,
                        "prompt_group": prompt_group,
                        "confidence": round(confidence, 6),
                        "x1": round(x1, 2),
                        "y1": round(y1, 2),
                        "x2": round(x2, 2),
                        "y2": round(y2, 2),
                        "x_center_norm": round(x_center, 6),
                        "y_center_norm": round(y_center, 6),
                        "width_norm": round(box_width, 6),
                        "height_norm": round(box_height, 6),
                    }
                )

        (labels_dir / label_name).write_text("\n".join(yolo_label_lines) + ("\n" if yolo_label_lines else ""), encoding="utf-8")

        annotated = result.plot()
        annotated_path = annotated_dir / image_name
        cv2.imwrite(str(annotated_path), annotated)

        image_rows.append(
            {
                "sample_id": sample["sample_id"],
                "sample_group": sample["sample_group"],
                "relative_path": sample["relative_path"],
                "true_class": sample["true_class"],
                "classifier_pred_class": sample["pred_class"],
                "classifier_confidence": sample["pred_confidence"],
                "pseudo_boxes": detections_for_image,
                "source_image_path": str(source_path),
                "pseudo_image_path": str(copied_image_path),
                "pseudo_label_path": str(labels_dir / label_name),
                "annotated_path": str(annotated_path),
            }
        )

    return prompts, pseudo_rows, image_rows, prompt_counts, group_counts


def main():
    parser = argparse.ArgumentParser(description="Genera pseudo-etiquetas open-vocabulary.")
    parser.add_argument("--predictions", default=DEFAULT_PREDICTIONS)
    parser.add_argument("--model", default="yolov8s-world.pt")
    parser.add_argument("--output-dir", default="results/open_vocab_pseudolabels_yoloworld")
    parser.add_argument("--per-class", type=int, default=20)
    parser.add_argument("--include-errors", action="store_true")
    parser.add_argument("--conf", type=float, default=0.10)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = read_csv(resolve_path(args.predictions))
    samples = select_rows(rows, args.per_class, args.include_errors)
    write_csv(output_dir / "sample_manifest.csv", samples, list(samples[0].keys()) if samples else [])

    prompts, pseudo_rows, image_rows, prompt_counts, group_counts = run_pseudolabeling(samples, args)

    write_csv(
        output_dir / "pseudo_boxes.csv",
        pseudo_rows,
        [
            "sample_id",
            "relative_path",
            "true_class",
            "classifier_pred_class",
            "classifier_confidence",
            "det_index",
            "prompt_id",
            "prompt",
            "prompt_group",
            "confidence",
            "x1",
            "y1",
            "x2",
            "y2",
            "x_center_norm",
            "y_center_norm",
            "width_norm",
            "height_norm",
        ],
    )
    write_csv(
        output_dir / "image_summary.csv",
        image_rows,
        [
            "sample_id",
            "sample_group",
            "relative_path",
            "true_class",
            "classifier_pred_class",
            "classifier_confidence",
            "pseudo_boxes",
            "source_image_path",
            "pseudo_image_path",
            "pseudo_label_path",
            "annotated_path",
        ],
    )
    write_json(
        output_dir / "summary.json",
        {
            "predictions": str(resolve_path(args.predictions)),
            "model": args.model,
            "sample_count": len(samples),
            "pseudo_boxes": len(pseudo_rows),
            "images_with_boxes": sum(row["pseudo_boxes"] > 0 for row in image_rows),
            "images_without_boxes": sum(row["pseudo_boxes"] == 0 for row in image_rows),
            "prompts": prompts,
            "prompt_counts": dict(prompt_counts.most_common()),
            "prompt_group_counts": dict(group_counts.most_common()),
            "conf": args.conf,
            "imgsz": args.imgsz,
            "note": "Pseudo-etiquetas generadas por IA; requieren revision antes de usarse como ground truth.",
        },
    )

    print(f"Output dir: {output_dir}")
    print(f"Samples: {len(samples)}")
    print(f"Pseudo boxes: {len(pseudo_rows)}")
    print(f"Images with boxes: {sum(row['pseudo_boxes'] > 0 for row in image_rows)}")
    print("Prompt group counts:")
    for group_name, count in group_counts.most_common():
        print(f"  {group_name}: {count}")


if __name__ == "__main__":
    main()
