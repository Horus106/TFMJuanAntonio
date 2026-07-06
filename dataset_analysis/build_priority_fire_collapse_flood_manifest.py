"""
Construye un manifest prioritario de 3 clases: fire, collapse y flood.

Parte de datasets/incidents_cls_v1/manifest.csv para conservar los splits
deterministas ya generados y no volver a recorrer el arbol de imagenes.
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


PRIORITY_MAP = {
    "burned": "fire",
    "fire whirl": "fire",
    "on fire": "fire",
    "wildfire": "fire",
    "with smoke": "fire",
    "collapsed": "collapse",
    "landslide": "collapse",
    "mudslide mudflow": "collapse",
    "rockslide rockfall": "collapse",
    "sinkhole": "collapse",
    "flooded": "flood",
    "storm surge": "flood",
}


EXCLUDED_CANDIDATES = {
    "fire": ["nuclear explosion", "volcanic eruption"],
    "collapse": ["blocked", "damaged", "earthquake", "under construction"],
    "flood": ["heavy rainfall"],
}


def resolve_path(path_value):
    path = Path(path_value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def read_classes(path):
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Genera dataset prioritario fire/collapse/flood.")
    parser.add_argument("--input-manifest", default="datasets/incidents_cls_v1/manifest.csv")
    parser.add_argument("--input-classes", default="datasets/incidents_cls_v1/classes.txt")
    parser.add_argument("--output-dir", default="datasets/incidents_cls_v1_priority_fire_collapse_flood")
    args = parser.parse_args()

    input_manifest = resolve_path(args.input_manifest)
    input_classes = resolve_path(args.input_classes)
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    source_classes = read_classes(input_classes)
    priority_classes = ["collapse", "fire", "flood"]
    class_to_id = {name: idx for idx, name in enumerate(priority_classes)}

    selected_rows = []
    source_counts = Counter()
    dropped_source_counts = Counter()
    split_counts = Counter()
    class_counts = Counter()
    class_split_counts = Counter()

    with input_manifest.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        input_fieldnames = reader.fieldnames or []
        for row in reader:
            source_class = row["target_class"]
            target_class = PRIORITY_MAP.get(source_class)
            if target_class is None:
                dropped_source_counts[source_class] += 1
                continue

            out_row = dict(row)
            out_row["source_class_id"] = row["class_id"]
            out_row["source_target_class"] = source_class
            out_row["class_id"] = class_to_id[target_class]
            out_row["target_class"] = target_class
            out_row["priority_rule"] = "priority_fire_collapse_flood_strict_v1"
            selected_rows.append(out_row)

            source_counts[source_class] += 1
            split_counts[row["split"]] += 1
            class_counts[target_class] += 1
            class_split_counts[(target_class, row["split"])] += 1

    selected_rows.sort(key=lambda item: (item["split"], int(item["class_id"]), item["image_path"]))

    fieldnames = list(input_fieldnames)
    for extra in ["source_class_id", "source_target_class", "priority_rule"]:
        if extra not in fieldnames:
            fieldnames.append(extra)

    write_csv(output_dir / "manifest.csv", selected_rows, fieldnames)
    (output_dir / "classes.txt").write_text("\n".join(priority_classes) + "\n", encoding="utf-8")

    distribution_rows = []
    for class_name in priority_classes:
        distribution_rows.append(
            {
                "class_id": class_to_id[class_name],
                "target_class": class_name,
                "image_files": class_counts[class_name],
                "train": class_split_counts[(class_name, "train")],
                "val": class_split_counts[(class_name, "val")],
                "test": class_split_counts[(class_name, "test")],
            }
        )
    write_csv(
        output_dir / "class_distribution.csv",
        distribution_rows,
        ["class_id", "target_class", "image_files", "train", "val", "test"],
    )

    source_rows = [
        {
            "source_class": source_class,
            "target_class": PRIORITY_MAP[source_class],
            "image_files": count,
        }
        for source_class, count in sorted(source_counts.items())
    ]
    write_csv(output_dir / "source_class_distribution.csv", source_rows, ["source_class", "target_class", "image_files"])

    mapping_rows = []
    for source_id, source_class in enumerate(source_classes):
        target_class = PRIORITY_MAP.get(source_class, "")
        mapping_rows.append(
            {
                "source_class_id": source_id,
                "source_class": source_class,
                "target_class": target_class,
                "target_class_id": class_to_id[target_class] if target_class else "",
                "action": "map_priority_strict_v1" if target_class else "drop_not_priority_strict_v1",
            }
        )
    write_csv(
        output_dir / "priority_mapping.csv",
        mapping_rows,
        ["source_class_id", "source_class", "target_class", "target_class_id", "action"],
    )

    metadata = {
        "name": output_dir.name,
        "source_manifest": str(input_manifest),
        "source_classes": str(input_classes),
        "num_source_classes": len(source_classes),
        "num_priority_classes": len(priority_classes),
        "priority_classes": priority_classes,
        "num_images": len(selected_rows),
        "splits": dict(split_counts),
        "priority_map": PRIORITY_MAP,
        "excluded_candidates": EXCLUDED_CANDIDATES,
        "dropped_source_counts": dict(dropped_source_counts),
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Priority dataset: {output_dir}")
    print(f"Images: {len(selected_rows)}")
    print(f"Splits: {dict(split_counts)}")
    print(f"Classes: {len(priority_classes)}")
    print("Distribution:")
    for row in distribution_rows:
        print(
            f"  {row['target_class']}: total={row['image_files']} "
            f"train={row['train']} val={row['val']} test={row['test']}"
        )


if __name__ == "__main__":
    main()
