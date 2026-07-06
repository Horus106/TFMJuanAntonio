"""
Construye un subset balanceado del dataset prioritario fire/collapse/flood.

Uso principal:
    - crear un subconjunto de 90.000 imagenes, 30.000 por clase;
    - mantener splits balanceados train/val/test;
    - preparar experimentos de alta resolucion sin procesar todo el dataset.
"""
import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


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


def load_classes(path):
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def select_split_rows(grouped, class_name, split, count, rng):
    rows = list(grouped[(class_name, split)])
    if len(rows) < count:
        raise ValueError(
            f"No hay suficientes filas para {class_name}/{split}: "
            f"necesarias={count}, disponibles={len(rows)}"
        )
    rng.shuffle(rows)
    return sorted(rows[:count], key=lambda row: row["relative_path"])


def distribution(rows, classes):
    counts = Counter()
    split_counts = Counter()
    for row in rows:
        counts[row["target_class"]] += 1
        split_counts[(row["target_class"], row["split"])] += 1

    output = []
    class_to_id = {class_name: index for index, class_name in enumerate(classes)}
    for class_name in classes:
        output.append(
            {
                "class_id": class_to_id[class_name],
                "target_class": class_name,
                "image_files": counts[class_name],
                "train": split_counts[(class_name, "train")],
                "val": split_counts[(class_name, "val")],
                "test": split_counts[(class_name, "test")],
            }
        )
    return output


def main():
    parser = argparse.ArgumentParser(description="Genera subset balanceado del dataset prioritario.")
    parser.add_argument("--input-manifest", default="datasets/incidents_cls_v1_priority_fire_collapse_flood/manifest.csv")
    parser.add_argument("--input-classes", default="datasets/incidents_cls_v1_priority_fire_collapse_flood/classes.txt")
    parser.add_argument("--output-dir", default="datasets/incidents_cls_v1_priority_fire_collapse_flood_balanced_90k")
    parser.add_argument("--train-per-class", type=int, default=24000)
    parser.add_argument("--val-per-class", type=int, default=3000)
    parser.add_argument("--test-per-class", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    input_manifest = resolve_path(args.input_manifest)
    input_classes = resolve_path(args.input_classes)
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    classes = load_classes(input_classes)
    rows = read_csv(input_manifest)
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["target_class"], row["split"])].append(row)

    rng = random.Random(args.seed)
    selected = []
    split_targets = {
        "train": args.train_per_class,
        "val": args.val_per_class,
        "test": args.test_per_class,
    }
    for class_name in classes:
        for split, count in split_targets.items():
            selected.extend(select_split_rows(grouped, class_name, split, count, rng))

    selected.sort(key=lambda row: (row["split"], int(row["class_id"]), row["relative_path"]))
    fieldnames = list(rows[0].keys()) if rows else []
    write_csv(output_dir / "manifest.csv", selected, fieldnames)
    (output_dir / "classes.txt").write_text("\n".join(classes) + "\n", encoding="utf-8")

    dist_rows = distribution(selected, classes)
    write_csv(
        output_dir / "class_distribution.csv",
        dist_rows,
        ["class_id", "target_class", "image_files", "train", "val", "test"],
    )

    metadata = {
        "name": output_dir.name,
        "source_manifest": str(input_manifest),
        "source_classes": str(input_classes),
        "classes": classes,
        "seed": args.seed,
        "train_per_class": args.train_per_class,
        "val_per_class": args.val_per_class,
        "test_per_class": args.test_per_class,
        "images_per_class": args.train_per_class + args.val_per_class + args.test_per_class,
        "num_images": len(selected),
        "splits": {
            "train": args.train_per_class * len(classes),
            "val": args.val_per_class * len(classes),
            "test": args.test_per_class * len(classes),
        },
    }
    write_json(output_dir / "metadata.json", metadata)

    print(f"Output dir: {output_dir}")
    print(f"Images: {len(selected)}")
    print(f"Classes: {len(classes)}")
    print(f"Splits: {metadata['splits']}")
    for row in dist_rows:
        print(
            f"{row['target_class']}: total={row['image_files']} "
            f"train={row['train']} val={row['val']} test={row['test']}"
        )


if __name__ == "__main__":
    main()
