"""
Construye un manifest de entrenamiento desde el etiquetado manual por batches.

Usa las filas con manual_label consolidada, crea splits estratificados y
duplica solo el split train con una transformacion horizontal_flip descrita en
el manifest. No crea imagenes nuevas ni modifica el dataset original.
"""
import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = "dataset_analysis/reports/full_manual_labeling_720_clean_corrected_v2/manual_labels.csv"
DEFAULT_OUTPUT = "datasets/incidents_manual_batches01_02_720_hflip_v1"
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


def split_class_rows(rows, train_ratio, val_ratio, seed):
    rng = random.Random(seed)
    shuffled = list(rows)
    rng.shuffle(shuffled)
    total = len(shuffled)
    train_n = int(total * train_ratio)
    val_n = int(total * val_ratio)
    train = shuffled[:train_n]
    val = shuffled[train_n : train_n + val_n]
    test = shuffled[train_n + val_n :]
    return train, val, test


def make_manifest_row(row, split, class_to_id, augmentation, source_row_id):
    label = row["manual_label"].strip()
    return {
        "image_path": row.get("image_path", ""),
        "source_image_path": row.get("source_image_path", ""),
        "relative_path": row.get("relative_path", ""),
        "split": split,
        "class_id": class_to_id[label],
        "target_class": label,
        "manual_label": label,
        "augmentation": augmentation,
        "is_augmented": "1" if augmentation else "0",
        "augmented_from_queue_index": source_row_id if augmentation else "",
        "original_queue_index": row.get("queue_index", ""),
        "original_batch_tag": row.get("batch_tag", ""),
        "original_batch_index": row.get("batch_index", ""),
        "original_split": row.get("split", ""),
        "previous_class_id": row.get("previous_class_id", ""),
        "previous_target_class": row.get("previous_target_class", ""),
        "downloaded_label": row.get("downloaded_label", ""),
        "source_folder": row.get("source_folder", ""),
        "cache_relative_path": row.get("cache_relative_path", ""),
        "manual_reviewed_at": row.get("manual_reviewed_at", ""),
        "manual_source": row.get("manual_source", ""),
    }


def counter_by(rows, key):
    return dict(Counter(row.get(key, "") for row in rows))


def nested_split_class_counts(rows):
    counts = defaultdict(Counter)
    for row in rows:
        counts[row["split"]][row["target_class"]] += 1
    return {split: dict(counter) for split, counter in sorted(counts.items())}


def main():
    parser = argparse.ArgumentParser(description="Construye manifest manual con train aumentado por hflip.")
    parser.add_argument("--input-csv", default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT)
    parser.add_argument("--classes", nargs="+", default=DEFAULT_CLASSES)
    parser.add_argument("--batch-tags", nargs="+", default=["batch_001", "batch_002", "prefilled"])
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--augment-train-hflip", action="store_true", default=True)
    args = parser.parse_args()

    input_path = resolve_path(args.input_csv)
    output_dir = resolve_path(args.output_dir)
    rows = read_csv(input_path)
    class_to_id = {name: str(index) for index, name in enumerate(args.classes)}
    allowed_batches = set(args.batch_tags)

    reviewed = [
        row
        for row in rows
        if row.get("batch_tag", "") in allowed_batches
        and (row.get("manual_label") or "").strip() in class_to_id
    ]
    ignored = [
        row
        for row in rows
        if row.get("batch_tag", "") in allowed_batches
        and (row.get("manual_label") or "").strip()
        and (row.get("manual_label") or "").strip() not in class_to_id
    ]

    by_class = defaultdict(list)
    for row in reviewed:
        by_class[row["manual_label"].strip()].append(row)

    manifest_rows = []
    split_plan = {}
    for class_name in args.classes:
        train_rows, val_rows, test_rows = split_class_rows(
            by_class[class_name],
            args.train_ratio,
            args.val_ratio,
            args.seed,
        )
        split_plan[class_name] = {
            "input": len(by_class[class_name]),
            "train_original": len(train_rows),
            "val": len(val_rows),
            "test": len(test_rows),
        }
        for split, split_rows in [("train", train_rows), ("val", val_rows), ("test", test_rows)]:
            for row in split_rows:
                manifest_rows.append(make_manifest_row(row, split, class_to_id, "", row.get("queue_index", "")))
                if split == "train" and args.augment_train_hflip:
                    manifest_rows.append(
                        make_manifest_row(
                            row,
                            split,
                            class_to_id,
                            "horizontal_flip",
                            row.get("queue_index", ""),
                        )
                    )

    fieldnames = [
        "image_path",
        "source_image_path",
        "relative_path",
        "split",
        "class_id",
        "target_class",
        "manual_label",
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
        split_rows = [row for row in manifest_rows if row["split"] == split]
        for class_name in args.classes:
            class_distribution_rows.append(
                {
                    "split": split,
                    "target_class": class_name,
                    "count": str(sum(1 for row in split_rows if row["target_class"] == class_name)),
                    "original_count": str(
                        sum(
                            1
                            for row in split_rows
                            if row["target_class"] == class_name and row["is_augmented"] == "0"
                        )
                    ),
                    "augmented_count": str(
                        sum(
                            1
                            for row in split_rows
                            if row["target_class"] == class_name and row["is_augmented"] == "1"
                        )
                    ),
                }
            )
    write_csv(
        output_dir / "class_distribution_by_split.csv",
        class_distribution_rows,
        ["split", "target_class", "count", "original_count", "augmented_count"],
    )

    metadata = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "input_csv": str(input_path),
        "output_dir": str(output_dir),
        "classes": args.classes,
        "class_to_id": class_to_id,
        "batch_tags": args.batch_tags,
        "seed": args.seed,
        "train_ratio": args.train_ratio,
        "val_ratio": args.val_ratio,
        "test_ratio": round(1.0 - args.train_ratio - args.val_ratio, 6),
        "reviewed_rows_used": len(reviewed),
        "ignored_reviewed_rows": len(ignored),
        "manifest_rows": len(manifest_rows),
        "augmentation": {
            "train_horizontal_flip": bool(args.augment_train_hflip),
            "materialized_as_manifest_rows": True,
            "physical_images_created": False,
        },
        "manual_label_distribution_input": counter_by(reviewed, "manual_label"),
        "manifest_split_distribution": counter_by(manifest_rows, "split"),
        "manifest_class_distribution": counter_by(manifest_rows, "target_class"),
        "manifest_split_class_distribution": nested_split_class_counts(manifest_rows),
        "split_plan_by_class": split_plan,
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Output: {output_dir}")
    print(f"Reviewed rows used: {len(reviewed)}")
    print(f"Manifest rows: {len(manifest_rows)}")
    print(f"Split distribution: {metadata['manifest_split_distribution']}")
    print(f"Class distribution: {metadata['manifest_class_distribution']}")


if __name__ == "__main__":
    main()
