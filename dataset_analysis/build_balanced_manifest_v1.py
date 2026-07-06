"""
Crea una version reducida y balanceada del manifest de incidents_cls_v1.

No copia imagenes. Selecciona un maximo por clase y split desde manifest.csv,
manteniendo la trazabilidad y una seleccion determinista por hash.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path


def resolve_path(path_value):
    path = Path(path_value)
    if not path.is_absolute():
        path = Path.cwd() / path
    return path.resolve()


def stable_score(value):
    digest = hashlib.md5(value.encode("utf-8")).hexdigest()
    return int(digest, 16)


def to_int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def write_csv(path, rows, fieldnames):
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Construye manifest balanceado para pruebas de entrenamiento.")
    parser.add_argument(
        "--manifest",
        default="datasets/incidents_cls_v1/manifest.csv",
        help="Manifest completo de incidents_cls_v1",
    )
    parser.add_argument(
        "--output-dir",
        default="datasets/incidents_cls_v1_balanced",
        help="Carpeta de salida",
    )
    parser.add_argument("--train-per-class", type=int, default=1000)
    parser.add_argument("--val-per-class", type=int, default=200)
    parser.add_argument("--test-per-class", type=int, default=200)
    args = parser.parse_args()

    manifest_path = resolve_path(args.manifest)
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    quotas = {
        "train": args.train_per_class,
        "val": args.val_per_class,
        "test": args.test_per_class,
    }

    selected = []
    seen_counter = Counter()
    selected_counter = Counter()
    selected_class_counter = Counter()
    selected_split_counter = Counter()

    with manifest_path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        fieldnames = reader.fieldnames or []
        rows = sorted(reader, key=lambda row: stable_score(row["relative_path"]))

    for row in rows:
        key = (row["target_class"], row["split"])
        split = row["split"]
        seen_counter[key] += 1
        if selected_counter[key] >= quotas[split]:
            continue
        selected.append(row)
        selected_counter[key] += 1
        selected_class_counter[row["target_class"]] += 1
        selected_split_counter[split] += 1

    selected.sort(key=lambda row: (row["split"], row["target_class"], row["relative_path"]))

    output_manifest = output_dir / "manifest.csv"
    write_csv(output_manifest, selected, fieldnames)

    classes = sorted({row["target_class"] for row in selected})
    class_to_id = {class_name: to_int(next(row["class_id"] for row in selected if row["target_class"] == class_name)) for class_name in classes}

    distribution_rows = []
    for class_name in classes:
        distribution_rows.append(
            {
                "class_id": class_to_id[class_name],
                "target_class": class_name,
                "image_files": selected_class_counter[class_name],
                "train": selected_counter[(class_name, "train")],
                "val": selected_counter[(class_name, "val")],
                "test": selected_counter[(class_name, "test")],
            }
        )

    distribution_rows.sort(key=lambda row: row["class_id"])
    write_csv(
        output_dir / "class_distribution.csv",
        distribution_rows,
        ["class_id", "target_class", "image_files", "train", "val", "test"],
    )

    metadata = {
        "dataset_name": "incidents_cls_v1_balanced",
        "source_manifest": str(manifest_path),
        "manifest": str(output_manifest),
        "selection": "deterministic_hash_by_relative_path",
        "quotas": quotas,
        "classes": classes,
        "class_to_id": class_to_id,
        "included_images": len(selected),
        "splits": dict(selected_split_counter),
        "class_count": len(classes),
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    (output_dir / "classes.txt").write_text("\n".join(classes) + "\n", encoding="utf-8")

    print(f"Output manifest: {output_manifest}")
    print(f"Included images: {len(selected)}")
    print(f"Splits: {dict(selected_split_counter)}")
    print(f"Classes: {len(classes)}")


if __name__ == "__main__":
    main()
