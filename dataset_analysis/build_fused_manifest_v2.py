"""
Construye manifests con clases fusionadas v2.

La version v2 es mas pragmatica que fused_v1:
- fusiona trafico con accidentes de vehiculos;
- fusiona movimiento del terreno con disrupcion de infraestructura;
- fusiona tormentas severas con baja visibilidad atmosferica;
- excluye temporalmente contamination por baja separabilidad en fused_v1.
"""
import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


DROP_CLASSES = {"dirty contamined", "oil spill"}


FUSION_MAP = {
    "airplane accident": "vehicle traffic incident",
    "bicycle accident": "vehicle traffic incident",
    "bus accident": "vehicle traffic incident",
    "car accident": "vehicle traffic incident",
    "motorcycle accident": "vehicle traffic incident",
    "ship boat accident": "vehicle traffic incident",
    "train accident": "vehicle traffic incident",
    "traffic jam": "vehicle traffic incident",
    "van accident": "vehicle traffic incident",
    "blocked": "geo infrastructure damage",
    "collapsed": "geo infrastructure damage",
    "damaged": "geo infrastructure damage",
    "earthquake": "geo infrastructure damage",
    "landslide": "geo infrastructure damage",
    "mudslide mudflow": "geo infrastructure damage",
    "rockslide rockfall": "geo infrastructure damage",
    "sinkhole": "geo infrastructure damage",
    "under construction": "geo infrastructure damage",
    "burned": "fire smoke explosion",
    "fire whirl": "fire smoke explosion",
    "nuclear explosion": "fire smoke explosion",
    "on fire": "fire smoke explosion",
    "volcanic eruption": "fire smoke explosion",
    "wildfire": "fire smoke explosion",
    "with smoke": "fire smoke explosion",
    "derecho": "atmospheric storm visibility",
    "dust devil": "atmospheric storm visibility",
    "dust sand storm": "atmospheric storm visibility",
    "fog": "atmospheric storm visibility",
    "hailstorm": "atmospheric storm visibility",
    "thunderstorm": "atmospheric storm visibility",
    "tornado": "atmospheric storm visibility",
    "tropical cyclone": "atmospheric storm visibility",
    "flooded": "water incident",
    "heavy rainfall": "water incident",
    "storm surge": "water incident",
    "frozen": "winter weather",
    "ice storm": "winter weather",
    "snow storm": "winter weather",
    "snowslide avalanche": "winter weather",
    "winter storm": "winter weather",
    "drought": "drought",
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


def load_classes(path):
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_fused_rows(rows, fused_classes):
    fused_to_id = {name: idx for idx, name in enumerate(fused_classes)}
    output = []
    dropped = Counter()
    for row in rows:
        source_class = row["target_class"]
        if source_class in DROP_CLASSES:
            dropped[source_class] += 1
            continue
        fused_class = FUSION_MAP[source_class]
        fused_row = dict(row)
        fused_row["source_class_id"] = row["class_id"]
        fused_row["source_target_class"] = source_class
        fused_row["class_id"] = fused_to_id[fused_class]
        fused_row["target_class"] = fused_class
        fused_row["fusion_rule"] = "fusion_v2"
        output.append(fused_row)
    return output, dropped


def balance_rows(rows, seed):
    rng = random.Random(seed)
    grouped = defaultdict(list)
    split_class_counts = Counter()
    for row in rows:
        key = (row["split"], row["target_class"])
        grouped[key].append(row)
        split_class_counts[key] += 1

    splits = sorted({row["split"] for row in rows})
    classes = sorted({row["target_class"] for row in rows})
    caps = {}
    for split in splits:
        counts = [split_class_counts[(split, class_name)] for class_name in classes]
        caps[split] = min(counts)

    balanced = []
    for split in splits:
        for class_name in classes:
            items = grouped[(split, class_name)]
            rng.shuffle(items)
            selected = sorted(items[: caps[split]], key=lambda item: item["image_path"])
            balanced.extend(selected)

    balanced.sort(key=lambda item: (item["split"], int(item["class_id"]), item["image_path"]))
    return balanced, caps


def distribution(rows):
    counts = Counter()
    split_counts = Counter()
    for row in rows:
        counts[row["target_class"]] += 1
        split_counts[(row["split"], row["target_class"])] += 1
    return counts, split_counts


def write_dataset(output_root, rows, fused_classes, source_classes, args, dropped, balanced_caps=None):
    output_root.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    write_csv(output_root / "manifest.csv", rows, fieldnames)
    (output_root / "classes.txt").write_text("\n".join(fused_classes) + "\n", encoding="utf-8")

    counts, split_counts = distribution(rows)
    dist_rows = []
    for class_id, class_name in enumerate(fused_classes):
        item = {"class_id": class_id, "target_class": class_name, "total": counts[class_name]}
        for split in ["train", "val", "test"]:
            item[split] = split_counts[(split, class_name)]
        dist_rows.append(item)
    write_csv(output_root / "class_distribution.csv", dist_rows, ["class_id", "target_class", "total", "train", "val", "test"])

    mapping_rows = []
    for source_id, source_class in enumerate(source_classes):
        if source_class in DROP_CLASSES:
            mapping_rows.append(
                {
                    "source_class_id": source_id,
                    "source_class": source_class,
                    "fused_class_id": "",
                    "fused_class": "",
                    "action": "drop_v2_low_separability",
                }
            )
            continue
        fused_class = FUSION_MAP[source_class]
        mapping_rows.append(
            {
                "source_class_id": source_id,
                "source_class": source_class,
                "fused_class_id": fused_classes.index(fused_class),
                "fused_class": fused_class,
                "action": "map_v2",
            }
        )
    write_csv(output_root / "fusion_mapping.csv", mapping_rows, ["source_class_id", "source_class", "fused_class_id", "fused_class", "action"])

    metadata = {
        "name": output_root.name,
        "source_manifest": str(resolve_path(args.input_manifest)),
        "source_classes": str(resolve_path(args.input_classes)),
        "num_source_classes": len(source_classes),
        "num_fused_classes": len(fused_classes),
        "num_images": len(rows),
        "seed": args.seed,
        "balanced_caps": balanced_caps,
        "drop_classes": sorted(DROP_CLASSES),
        "dropped_counts": dict(dropped),
        "fusion_map": FUSION_MAP,
    }
    write_json(output_root / "metadata.json", metadata)


def main():
    parser = argparse.ArgumentParser(description="Genera manifests fused_v2.")
    parser.add_argument("--input-manifest", default="datasets/incidents_cls_v1_balanced_cache_160/manifest.csv")
    parser.add_argument("--input-classes", default="datasets/incidents_cls_v1_balanced_cache_160/classes.txt")
    parser.add_argument("--output-root", default="datasets/incidents_cls_v1_fused_v2_cache_160")
    parser.add_argument("--balanced-output-root", default="datasets/incidents_cls_v1_fused_v2_balanced_cache_160")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-balanced", action="store_true")
    args = parser.parse_args()

    input_manifest = resolve_path(args.input_manifest)
    input_classes = resolve_path(args.input_classes)
    rows = read_csv(input_manifest)
    source_classes = load_classes(input_classes)

    missing = sorted(set(source_classes) - set(FUSION_MAP) - DROP_CLASSES)
    if missing:
        raise ValueError(f"Clases sin fusion definida: {missing}")

    fused_classes = sorted(set(FUSION_MAP.values()))
    fused_rows, dropped = build_fused_rows(rows, fused_classes)
    fused_rows.sort(key=lambda item: (item["split"], int(item["class_id"]), item["image_path"]))

    output_root = resolve_path(args.output_root)
    write_dataset(output_root, fused_rows, fused_classes, source_classes, args, dropped)

    balanced_root = None
    balanced_rows = []
    balanced_caps = None
    if not args.skip_balanced:
        balanced_rows, balanced_caps = balance_rows(fused_rows, args.seed)
        balanced_root = resolve_path(args.balanced_output_root)
        write_dataset(balanced_root, balanced_rows, fused_classes, source_classes, args, dropped, balanced_caps)

    print(f"Full fused dataset: {output_root}")
    print(f"Full fused images: {len(fused_rows)}")
    print(f"Fused classes: {len(fused_classes)}")
    print(f"Dropped: {dict(dropped)}")
    if balanced_root:
        print(f"Balanced fused dataset: {balanced_root}")
        print(f"Balanced fused images: {len(balanced_rows)}")
        print(f"Balanced caps: {balanced_caps}")


if __name__ == "__main__":
    main()
