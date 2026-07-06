"""
Inventario practico de imagenes descargadas de IncidentsDataset.

Analiza la carpeta extraida, normalmente IncidentsDataset/data2/datos_extraidos,
contando cuantas imagenes hay por carpeta y agregando por etiqueta inferida del
nombre de carpeta. No lee los JSON teoricos ni modifica el dataset fuente.
"""
import argparse
import csv
import json
import os
from collections import Counter
from pathlib import Path


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
RELATION_MARKERS = ("_in_", "_on_", "_with_")
CANONICAL_ALIASES = {
    "airplane crash": "airplane accident",
    "airplane collision": "airplane accident",
    "airplane disaster": "airplane accident",
    "airplane explosion": "airplane accident",
    "airplane incident": "airplane accident",
    "flood": "flooded",
    "river flood": "flooded",
    "coastal flood": "flooded",
    "fire": "on fire",
    "wild fire": "wildfire",
    "firestorm": "wildfire",
    "heavy rain": "heavy rainfall",
    "dust storm": "dust sand storm",
    "sand storm": "dust sand storm",
    "haboob": "dust sand storm",
    "snow avalanche": "snowslide avalanche",
    "snowslide": "snowslide avalanche",
    "avalanche": "snowslide avalanche",
    "mudflow": "mudslide mudflow",
    "mudslide": "mudslide mudflow",
    "rockslide": "rockslide rockfall",
    "rockfall": "rockslide rockfall",
    "cyclone": "tropical cyclone",
    "typhoon": "tropical cyclone",
    "hurricaine": "tropical cyclone",
    "hurricane": "tropical cyclone",
    "ship accident": "ship boat accident",
    "ship collision": "ship boat accident",
    "ship crash": "ship boat accident",
    "ship disaster": "ship boat accident",
    "ship explosion": "ship boat accident",
    "ship incident": "ship boat accident",
    "ship wreck": "ship boat accident",
    "boat accident": "ship boat accident",
    "boat collision": "ship boat accident",
    "boat crash": "ship boat accident",
    "boat disaster": "ship boat accident",
    "boat explosion": "ship boat accident",
    "boat incident": "ship boat accident",
    "boat wreck": "ship boat accident",
    "plane accident": "airplane accident",
    "plane collision": "airplane accident",
    "plane crash": "airplane accident",
    "plane disaster": "airplane accident",
    "plane explosion": "airplane accident",
    "plane incident": "airplane accident",
    "track accident": "train accident",
    "track collision": "train accident",
    "track crash": "train accident",
    "track disaster": "train accident",
    "track explosion": "train accident",
    "track incident": "train accident",
    "train collision": "train accident",
    "train crash": "train accident",
    "train disaster": "train accident",
    "train explosion": "train accident",
    "train incident": "train accident",
}

for vehicle in ("bicycle", "bus", "car", "motorcycle", "truck", "van"):
    for event in ("collision", "crash", "disaster", "explosion", "incident", "wreck"):
        CANONICAL_ALIASES[f"{vehicle} {event}"] = f"{vehicle} accident"


def resolve_path(path_value):
    path = Path(path_value)
    if not path.is_absolute():
        path = Path.cwd() / path
    return path.resolve()


def load_category_file(path):
    if not path.exists():
        return []
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def normalize_token(value):
    return value.strip().lower().replace(" ", "_")


def denormalize_token(value):
    return value.strip("_").replace("_", " ")


def count_images_fast(folder):
    image_files = 0
    total_files = 0
    bytes_total = 0
    extensions = Counter()
    stack = [str(folder)]

    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as entries:
                for entry in entries:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(entry.path)
                            continue
                        if not entry.is_file(follow_symlinks=False):
                            continue

                        total_files += 1
                        suffix = Path(entry.name).suffix.lower()
                        if suffix in IMAGE_EXTENSIONS:
                            image_files += 1
                            extensions[suffix] += 1
                            bytes_total += entry.stat(follow_symlinks=False).st_size
                    except OSError:
                        continue
        except OSError:
            continue

    return {
        "image_files": image_files,
        "total_files": total_files,
        "bytes": bytes_total,
        "extensions": dict(sorted(extensions.items())),
    }


def infer_downloaded_label(folder_name, canonical_incidents):
    name = normalize_token(folder_name)

    if "_in_" in name:
        label_part, context_part = name.split("_in_", 1)
        rule = "incident_in_context"
    elif name.endswith("_on_fire"):
        label_part = "on_fire"
        context_part = name[: -len("_on_fire")]
        rule = "context_on_fire"
    elif name.endswith("_with_smoke"):
        label_part = "with_smoke"
        context_part = name[: -len("_with_smoke")]
        rule = "context_with_smoke"
    else:
        label_part = name
        context_part = ""
        rule = "folder_as_label"

        for marker in RELATION_MARKERS:
            if marker in name:
                before, after = name.split(marker, 1)
                label_part = before
                context_part = after
                rule = f"split_{marker.strip('_')}"
                break

    downloaded_label = denormalize_token(label_part)
    context = denormalize_token(context_part) if context_part else ""

    canonical = ""
    if downloaded_label in canonical_incidents:
        canonical = downloaded_label
    else:
        canonical = CANONICAL_ALIASES.get(downloaded_label, "")

    return {
        "downloaded_label": downloaded_label,
        "canonical_incident": canonical,
        "context": context,
        "parse_rule": rule,
    }


def write_csv(path, rows, fieldnames):
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Cuenta imagenes descargadas por etiqueta/carpeta.")
    parser.add_argument(
        "--images-root",
        default="../IncidentsDataset/data2/datos_extraidos",
        help="Carpeta con imagenes extraidas por clase",
    )
    parser.add_argument(
        "--categories-root",
        default="../IncidentsDataset/categories",
        help="Carpeta con incidents.txt y places.txt",
    )
    parser.add_argument(
        "--output-dir",
        default="dataset_analysis/reports/downloaded",
        help="Carpeta donde escribir informes",
    )
    parser.add_argument("--max-folders", type=int, default=0, help="Limita carpetas para pruebas rapidas")
    args = parser.parse_args()

    images_root = resolve_path(args.images_root)
    categories_root = resolve_path(args.categories_root)
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    canonical_incidents = set(load_category_file(categories_root / "incidents.txt"))

    folders = sorted([path for path in images_root.iterdir() if path.is_dir()]) if images_root.exists() else []
    if args.max_folders:
        folders = folders[: args.max_folders]

    folder_rows = []
    label_counter = Counter()
    canonical_counter = Counter()
    context_counter = Counter()
    extension_counter = Counter()
    unclassified_rows = []

    for index, folder in enumerate(folders, start=1):
        parsed = infer_downloaded_label(folder.name, canonical_incidents)
        counts = count_images_fast(folder)

        row = {
            "folder": folder.name,
            "downloaded_label": parsed["downloaded_label"],
            "canonical_incident": parsed["canonical_incident"],
            "context": parsed["context"],
            "parse_rule": parsed["parse_rule"],
            "image_files": counts["image_files"],
            "total_files": counts["total_files"],
            "bytes": counts["bytes"],
        }
        folder_rows.append(row)

        label_counter[parsed["downloaded_label"]] += counts["image_files"]
        if parsed["canonical_incident"]:
            canonical_counter[parsed["canonical_incident"]] += counts["image_files"]
        else:
            unclassified_rows.append(row)
        if parsed["context"]:
            context_counter[parsed["context"]] += counts["image_files"]
        extension_counter.update(counts["extensions"])

        if index % 500 == 0:
            print(f"Processed folders: {index}/{len(folders)}")

    label_rows = [
        {"downloaded_label": label, "image_files": count}
        for label, count in label_counter.most_common()
    ]
    canonical_rows = [
        {"canonical_incident": label, "image_files": count}
        for label, count in canonical_counter.most_common()
    ]
    context_rows = [
        {"context": context, "image_files": count}
        for context, count in context_counter.most_common()
    ]

    summary = {
        "images_root": str(images_root),
        "folders_analyzed": len(folder_rows),
        "total_image_files": sum(row["image_files"] for row in folder_rows),
        "total_files": sum(row["total_files"] for row in folder_rows),
        "total_gb": round(sum(row["bytes"] for row in folder_rows) / (1024**3), 3),
        "downloaded_labels_seen": len(label_counter),
        "canonical_incidents_seen": len(canonical_counter),
        "unclassified_folders": len(unclassified_rows),
        "extensions": dict(sorted(extension_counter.items())),
        "top_downloaded_labels": label_counter.most_common(25),
        "top_canonical_incidents": canonical_counter.most_common(25),
        "top_contexts": context_counter.most_common(25),
        "max_folders": args.max_folders,
    }

    write_csv(
        output_dir / "downloaded_folder_inventory.csv",
        folder_rows,
        [
            "folder",
            "downloaded_label",
            "canonical_incident",
            "context",
            "parse_rule",
            "image_files",
            "total_files",
            "bytes",
        ],
    )
    write_csv(output_dir / "downloaded_label_distribution.csv", label_rows, ["downloaded_label", "image_files"])
    write_csv(output_dir / "canonical_incident_distribution.csv", canonical_rows, ["canonical_incident", "image_files"])
    write_csv(output_dir / "context_distribution.csv", context_rows, ["context", "image_files"])
    write_csv(
        output_dir / "unclassified_folders.csv",
        unclassified_rows,
        [
            "folder",
            "downloaded_label",
            "canonical_incident",
            "context",
            "parse_rule",
            "image_files",
            "total_files",
            "bytes",
        ],
    )
    (output_dir / "downloaded_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"Reports written to: {output_dir}")
    print(f"Folders analyzed: {summary['folders_analyzed']}")
    print(f"Downloaded image files: {summary['total_image_files']}")
    print(f"Downloaded labels seen: {summary['downloaded_labels_seen']}")
    print(f"Canonical incidents seen: {summary['canonical_incidents_seen']}")
    print(f"Unclassified folders: {summary['unclassified_folders']}")


if __name__ == "__main__":
    main()
