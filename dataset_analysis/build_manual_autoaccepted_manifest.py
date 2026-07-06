"""
Construye un manifest para reentrenamiento con etiquetas manuales y autoaceptadas.

Estrategia:
    - manual: conserva los splits manuales ya definidos
    - autoaceptadas: solo entran en train
    - test: solo manual verificado
    - val: manual verificado; puede complementarse con auto si se solicita
    - train se duplica con horizontal_flip trazable en manifest
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANUAL_MANIFEST = "datasets/incidents_manual_batches01_02_720_hflip_v1/manifest.csv"
DEFAULT_PREDICTIONS = "dataset_analysis/reports/pending_predictions_manual_batches01_02_resnet18_v1/pending_predictions.csv"
DEFAULT_OUTPUT = "datasets/incidents_manual_auto085_batches01_02_720_hflip_v1"
DEFAULT_CLASSES = ["fire", "flood", "collapse", "discard"]


def resolve_path(path_value):
    path = Path(path_value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def read_csv(path):
    with path.open("r", newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def write_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def should_accept_prediction(row, high_threshold, margin_threshold):
    return (
        float(row.get("pred_confidence", 0.0)) >= high_threshold
        and float(row.get("margin", 0.0)) >= margin_threshold
    )


def base_manifest_row(row, split, class_to_id, label, label_source, augmentation=""):
    return {
        "image_path": row.get("image_path", ""),
        "source_image_path": row.get("source_image_path", ""),
        "relative_path": row.get("relative_path", ""),
        "split": split,
        "class_id": class_to_id[label],
        "target_class": label,
        "label_source": label_source,
        "manual_label": row.get("manual_label", ""),
        "pred_class": row.get("pred_class", ""),
        "pred_confidence": row.get("pred_confidence", ""),
        "top2_class": row.get("top2_class", ""),
        "top2_confidence": row.get("top2_confidence", ""),
        "margin": row.get("margin", ""),
        "augmentation": augmentation,
        "is_augmented": "1" if augmentation else "0",
        "augmented_from_queue_index": row.get("original_queue_index") or row.get("queue_index", ""),
        "original_queue_index": row.get("original_queue_index") or row.get("queue_index", ""),
        "original_batch_tag": row.get("original_batch_tag") or row.get("batch_tag", ""),
        "original_batch_index": row.get("original_batch_index") or row.get("batch_index", ""),
        "original_split": row.get("original_split") or row.get("split", ""),
        "previous_class_id": row.get("previous_class_id", ""),
        "previous_target_class": row.get("previous_target_class", ""),
        "downloaded_label": row.get("downloaded_label", ""),
        "source_folder": row.get("source_folder", ""),
        "cache_relative_path": row.get("cache_relative_path", ""),
        "manual_reviewed_at": row.get("manual_reviewed_at", ""),
        "manual_source": row.get("manual_source", ""),
    }


def add_train_row_with_optional_flip(output_rows, row, class_to_id, label, label_source, add_hflip):
    clean = base_manifest_row(row, "train", class_to_id, label, label_source, "")
    output_rows.append(clean)
    if add_hflip:
        flipped = base_manifest_row(row, "train", class_to_id, label, label_source, "horizontal_flip")
        output_rows.append(flipped)


def counter_by(rows, key):
    return dict(Counter(row.get(key, "") for row in rows))


def nested_counts(rows, outer, inner):
    result = defaultdict(Counter)
    for row in rows:
        result[row.get(outer, "")][row.get(inner, "")] += 1
    return {key: dict(counter) for key, counter in sorted(result.items())}


def main():
    parser = argparse.ArgumentParser(description="Construye manifest manual+autoaceptado para reentrenamiento.")
    parser.add_argument("--manual-manifest", default=DEFAULT_MANUAL_MANIFEST)
    parser.add_argument("--predictions", default=DEFAULT_PREDICTIONS)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT)
    parser.add_argument("--classes", nargs="+", default=DEFAULT_CLASSES)
    parser.add_argument("--high-threshold", type=float, default=0.85)
    parser.add_argument("--margin-threshold", type=float, default=0.20)
    parser.add_argument("--augment-train-hflip", action="store_true", default=True)
    args = parser.parse_args()

    manual_manifest_path = resolve_path(args.manual_manifest)
    predictions_path = resolve_path(args.predictions)
    output_dir = resolve_path(args.output_dir)
    class_to_id = {name: str(index) for index, name in enumerate(args.classes)}

    manual_rows_all = read_csv(manual_manifest_path)
    manual_original_rows = [
        row
        for row in manual_rows_all
        if row.get("is_augmented", "0") == "0" and row.get("target_class", "") in class_to_id
    ]
    prediction_rows = read_csv(predictions_path)
    accepted_predictions = [
        row
        for row in prediction_rows
        if row.get("pred_class", "") in class_to_id
        and should_accept_prediction(row, args.high_threshold, args.margin_threshold)
    ]

    manifest_rows = []
    for row in manual_original_rows:
        label = row["target_class"]
        split = row["split"]
        if split == "train":
            add_train_row_with_optional_flip(
                manifest_rows,
                row,
                class_to_id,
                label,
                "manual_verified",
                args.augment_train_hflip,
            )
        else:
            manifest_rows.append(base_manifest_row(row, split, class_to_id, label, "manual_verified", ""))

    for row in accepted_predictions:
        add_train_row_with_optional_flip(
            manifest_rows,
            row,
            class_to_id,
            row["pred_class"],
            f"auto_accept_{args.high_threshold:.2f}",
            args.augment_train_hflip,
        )

    fieldnames = [
        "image_path",
        "source_image_path",
        "relative_path",
        "split",
        "class_id",
        "target_class",
        "label_source",
        "manual_label",
        "pred_class",
        "pred_confidence",
        "top2_class",
        "top2_confidence",
        "margin",
        "augmentation",
        "is_augmented",
        "augmented_from_queue_index",
        "original_queue_index",
        "original_batch_tag",
        "original_batch_index",
        "original_split",
        "previous_class_id",
        "previous_target_class",
        "downloaded_label",
        "source_folder",
        "cache_relative_path",
        "manual_reviewed_at",
        "manual_source",
    ]

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "manifest.csv", manifest_rows, fieldnames)
    (output_dir / "classes.txt").write_text("\n".join(args.classes) + "\n", encoding="utf-8")

    class_distribution_rows = []
    for split in ["train", "val", "test"]:
        for class_name in args.classes:
            split_class_rows = [
                row for row in manifest_rows
                if row["split"] == split and row["target_class"] == class_name
            ]
            class_distribution_rows.append(
                {
                    "split": split,
                    "target_class": class_name,
                    "count": str(len(split_class_rows)),
                    "manual_verified": str(sum(1 for row in split_class_rows if row["label_source"] == "manual_verified")),
                    "auto_accepted": str(sum(1 for row in split_class_rows if row["label_source"].startswith("auto_accept"))),
                    "original_count": str(sum(1 for row in split_class_rows if row["is_augmented"] == "0")),
                    "augmented_count": str(sum(1 for row in split_class_rows if row["is_augmented"] == "1")),
                }
            )
    write_csv(
        output_dir / "class_distribution_by_split.csv",
        class_distribution_rows,
        ["split", "target_class", "count", "manual_verified", "auto_accepted", "original_count", "augmented_count"],
    )

    # La comprobacion de fuga se hace por imagen original; las copias hflip solo
    # pueden compartir split con su original.
    splits_by_queue = defaultdict(set)
    for row in manifest_rows:
        splits_by_queue[row["original_queue_index"]].add(row["split"])
    split_leaks = {qid: sorted(splits) for qid, splits in splits_by_queue.items() if len(splits) > 1}

    metadata = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "manual_manifest": str(manual_manifest_path),
        "predictions": str(predictions_path),
        "output_dir": str(output_dir),
        "classes": args.classes,
        "class_to_id": class_to_id,
        "high_threshold": args.high_threshold,
        "margin_threshold": args.margin_threshold,
        "manual_original_rows": len(manual_original_rows),
        "accepted_predictions": len(accepted_predictions),
        "manifest_rows": len(manifest_rows),
        "augmentation": {
            "train_horizontal_flip": bool(args.augment_train_hflip),
            "physical_images_created": False,
        },
        "split_distribution": counter_by(manifest_rows, "split"),
        "class_distribution": counter_by(manifest_rows, "target_class"),
        "source_distribution": counter_by(manifest_rows, "label_source"),
        "split_class_distribution": nested_counts(manifest_rows, "split", "target_class"),
        "split_source_distribution": nested_counts(manifest_rows, "split", "label_source"),
        "accepted_prediction_distribution": counter_by(accepted_predictions, "pred_class"),
        "split_leaks_by_original_queue_index": len(split_leaks),
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Output: {output_dir}")
    print(f"Manual original rows: {len(manual_original_rows)}")
    print(f"Accepted predictions: {len(accepted_predictions)}")
    print(f"Manifest rows: {len(manifest_rows)}")
    print(f"Split distribution: {metadata['split_distribution']}")
    print(f"Class distribution: {metadata['class_distribution']}")
    print(f"Source distribution: {metadata['source_distribution']}")
    print(f"Split leaks: {len(split_leaks)}")


if __name__ == "__main__":
    main()
