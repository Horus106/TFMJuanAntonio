"""
Construye el manifiesto del dataset experimental de clasificacion v1.

No copia imagenes. Genera CSVs reproducibles dentro de experimento1/datasets
usando:
    - imagenes reales en IncidentsDataset/data2/datos_extraidos
    - label_mapping_v2.csv como esquema de clases

El split train/val/test se calcula de forma determinista con hash de la ruta
relativa, para que el resultado sea reproducible sin guardar estado adicional.
"""
import argparse
import csv
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

from analyze_downloaded_images import infer_downloaded_label, load_category_file


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def resolve_path(path_value):
    path = Path(path_value)
    if not path.is_absolute():
        path = Path.cwd() / path
    return path.resolve()


def read_mapping(path):
    mapping = {}
    with path.open("r", newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            mapping[row["downloaded_label"]] = row
    return mapping


def iter_images(folder):
    stack = [str(folder)]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as entries:
                for entry in entries:
                    if entry.is_dir(follow_symlinks=False):
                        stack.append(entry.path)
                    elif entry.is_file(follow_symlinks=False):
                        suffix = Path(entry.name).suffix.lower()
                        if suffix in IMAGE_EXTENSIONS:
                            yield Path(entry.path)
        except OSError:
            continue


def deterministic_split(key, train_ratio=0.8, val_ratio=0.1):
    digest = hashlib.md5(key.encode("utf-8")).hexdigest()
    value = int(digest[:8], 16) / 0xFFFFFFFF
    if value < train_ratio:
        return "train"
    if value < train_ratio + val_ratio:
        return "val"
    return "test"


def write_csv(path, rows, fieldnames):
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Construye manifest CSV para incidents_cls_v1.")
    parser.add_argument(
        "--images-root",
        default="../IncidentsDataset/data2/datos_extraidos",
        help="Carpeta con imagenes descargadas",
    )
    parser.add_argument(
        "--mapping",
        default="dataset_analysis/label_mapping/label_mapping_v2.csv",
        help="CSV de mapeo final de etiquetas",
    )
    parser.add_argument(
        "--categories-root",
        default="../IncidentsDataset/categories",
        help="Carpeta con incidents.txt",
    )
    parser.add_argument(
        "--output-dir",
        default="datasets/incidents_cls_v1",
        help="Carpeta de salida del dataset experimental",
    )
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--max-images", type=int, default=0, help="Limite global para pruebas; 0 = sin limite")
    args = parser.parse_args()

    images_root = resolve_path(args.images_root)
    mapping_path = resolve_path(args.mapping)
    categories_root = resolve_path(args.categories_root)
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    mapping = read_mapping(mapping_path)
    canonical_incidents = set(load_category_file(categories_root / "incidents.txt"))

    classes = sorted({row["target_class"] for row in mapping.values() if row["target_class"]})
    class_to_id = {class_name: index for index, class_name in enumerate(classes)}

    manifest_path = output_dir / "manifest.csv"
    fieldnames = [
        "image_path",
        "relative_path",
        "split",
        "class_id",
        "target_class",
        "downloaded_label",
        "source_folder",
        "mapping_action",
        "mapping_rule",
    ]

    total_images = 0
    included_images = 0
    dropped_images = 0
    unmapped_images = 0
    split_counter = Counter()
    class_counter = Counter()
    class_split_counter = Counter()
    source_label_counter = Counter()

    with manifest_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()

        folders = sorted(path for path in images_root.iterdir() if path.is_dir())
        for folder_index, folder in enumerate(folders, start=1):
            parsed = infer_downloaded_label(folder.name, canonical_incidents)
            downloaded_label = parsed["downloaded_label"]
            mapping_row = mapping.get(downloaded_label)

            for image_path in iter_images(folder):
                total_images += 1
                if args.max_images and total_images > args.max_images:
                    break

                if mapping_row is None:
                    unmapped_images += 1
                    continue

                target_class = mapping_row["target_class"]
                action = mapping_row["action"]
                if action == "drop" or not target_class:
                    dropped_images += 1
                    continue

                relative_path = image_path.relative_to(images_root).as_posix()
                split = deterministic_split(relative_path, args.train_ratio, args.val_ratio)
                class_id = class_to_id[target_class]

                writer.writerow(
                    {
                        "image_path": str(image_path),
                        "relative_path": relative_path,
                        "split": split,
                        "class_id": class_id,
                        "target_class": target_class,
                        "downloaded_label": downloaded_label,
                        "source_folder": folder.name,
                        "mapping_action": action,
                        "mapping_rule": mapping_row["rule"],
                    }
                )

                included_images += 1
                split_counter[split] += 1
                class_counter[target_class] += 1
                class_split_counter[(target_class, split)] += 1
                source_label_counter[downloaded_label] += 1

            if args.max_images and total_images >= args.max_images:
                break
            if folder_index % 500 == 0:
                print(f"Processed folders: {folder_index}/{len(folders)}")

    write_csv(
        output_dir / "class_distribution.csv",
        [
            {
                "class_id": class_to_id[class_name],
                "target_class": class_name,
                "image_files": class_counter[class_name],
                "train": class_split_counter[(class_name, "train")],
                "val": class_split_counter[(class_name, "val")],
                "test": class_split_counter[(class_name, "test")],
            }
            for class_name in classes
        ],
        ["class_id", "target_class", "image_files", "train", "val", "test"],
    )

    write_csv(
        output_dir / "source_label_distribution.csv",
        [
            {"downloaded_label": label, "image_files": count}
            for label, count in source_label_counter.most_common()
        ],
        ["downloaded_label", "image_files"],
    )

    metadata = {
        "dataset_name": "incidents_cls_v1",
        "images_root": str(images_root),
        "mapping": str(mapping_path),
        "manifest": str(manifest_path),
        "classes": classes,
        "class_to_id": class_to_id,
        "total_images_seen": total_images,
        "included_images": included_images,
        "dropped_images": dropped_images,
        "unmapped_images": unmapped_images,
        "splits": dict(split_counter),
        "train_ratio": args.train_ratio,
        "val_ratio": args.val_ratio,
        "test_ratio": round(1.0 - args.train_ratio - args.val_ratio, 6),
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    (output_dir / "classes.txt").write_text("\n".join(classes) + "\n", encoding="utf-8")

    print(f"Manifest: {manifest_path}")
    print(f"Total images seen: {total_images}")
    print(f"Included images: {included_images}")
    print(f"Dropped images: {dropped_images}")
    print(f"Unmapped images: {unmapped_images}")
    print(f"Splits: {dict(split_counter)}")
    print(f"Classes: {len(classes)}")


if __name__ == "__main__":
    main()
