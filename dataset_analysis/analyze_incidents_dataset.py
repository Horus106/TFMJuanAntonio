"""
Analisis inicial del IncidentsDataset desde experimento1.

Este script no modifica el dataset fuente. Lee los JSON originales y, si existe,
la carpeta de imagenes descargadas para producir informes reproducibles dentro de
dataset_analysis/reports.
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_JSON_FILES = (
    "eccv_train.json",
    "eccv_val.json",
    "multi_label_train.json",
    "multi_label_val.json",
)


def iter_json_object_items(path, chunk_size=1024 * 1024):
    """Itera pares clave/valor de un JSON objeto sin cargar todo el archivo."""
    decoder = json.JSONDecoder()
    with path.open("r", encoding="utf-8") as fh:
        buffer = ""
        pos = 0
        eof = False

        def fill():
            nonlocal buffer, eof
            chunk = fh.read(chunk_size)
            if chunk:
                buffer += chunk
            else:
                eof = True

        def compact():
            nonlocal buffer, pos
            if pos > chunk_size:
                buffer = buffer[pos:]
                pos = 0

        def ensure_data():
            while pos >= len(buffer) and not eof:
                fill()

        def skip_ws():
            nonlocal pos
            while True:
                ensure_data()
                while pos < len(buffer) and buffer[pos].isspace():
                    pos += 1
                if pos < len(buffer) or eof:
                    return

        def read_char(expected=None):
            nonlocal pos
            skip_ws()
            if pos >= len(buffer):
                raise ValueError(f"Unexpected end of JSON while reading {path}")
            char = buffer[pos]
            if expected is not None and char != expected:
                raise ValueError(f"Expected {expected!r}, found {char!r} in {path}")
            pos += 1
            compact()
            return char

        def decode_next():
            nonlocal pos
            while True:
                skip_ws()
                try:
                    value, end = decoder.raw_decode(buffer, pos)
                    pos = end
                    compact()
                    return value
                except json.JSONDecodeError:
                    if eof:
                        raise
                    fill()

        fill()
        read_char("{")

        while True:
            skip_ws()
            ensure_data()
            if pos < len(buffer) and buffer[pos] == "}":
                pos += 1
                return

            key = decode_next()
            read_char(":")
            value = decode_next()
            yield key, value

            skip_ws()
            ensure_data()
            if pos < len(buffer) and buffer[pos] == ",":
                pos += 1
                compact()
                continue
            if pos < len(buffer) and buffer[pos] == "}":
                pos += 1
                return


def resolve_path(path_value):
    path = Path(path_value)
    if not path.is_absolute():
        path = Path.cwd() / path
    return path.resolve()


def load_category_file(path):
    if not path.exists():
        return []
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def update_label_counts(label_dict, total_counter, positive_counter):
    for label, value in label_dict.items():
        total_counter[label] += 1
        if value == 1 or value is True:
            positive_counter[label] += 1


def analyze_json_file(path, max_items=0):
    result = {
        "file": str(path),
        "exists": path.exists(),
        "items": 0,
        "items_with_incidents": 0,
        "items_with_places": 0,
        "missing_url": 0,
        "incident_labels_total": Counter(),
        "incident_labels_positive": Counter(),
        "place_labels_total": Counter(),
        "place_labels_positive": Counter(),
    }

    if not path.exists():
        return result

    for index, (_, item) in enumerate(iter_json_object_items(path)):
        if max_items and index >= max_items:
            break

        incidents = item.get("incidents", {}) or {}
        places = item.get("places", {}) or {}

        result["items"] += 1
        result["items_with_incidents"] += int(bool(incidents))
        result["items_with_places"] += int(bool(places))
        result["missing_url"] += int(not item.get("url"))

        update_label_counts(incidents, result["incident_labels_total"], result["incident_labels_positive"])
        update_label_counts(places, result["place_labels_total"], result["place_labels_positive"])

    result["sampled"] = bool(max_items and result["items"] == max_items)
    return result


def count_images(folder):
    counts = Counter()
    total_files = 0
    image_files = 0

    if not folder.exists():
        return {
            "exists": False,
            "total_files": 0,
            "image_files": 0,
            "extensions": {},
        }

    for path in folder.rglob("*"):
        if not path.is_file():
            continue
        total_files += 1
        suffix = path.suffix.lower()
        if suffix in IMAGE_EXTENSIONS:
            image_files += 1
            counts[suffix] += 1

    return {
        "exists": True,
        "total_files": total_files,
        "image_files": image_files,
        "extensions": dict(sorted(counts.items())),
    }


def inventory_downloaded_folders(images_root):
    rows = []
    if not images_root.exists():
        return rows

    for folder in sorted([p for p in images_root.iterdir() if p.is_dir()]):
        image_count = 0
        total_count = 0
        for path in folder.rglob("*"):
            if not path.is_file():
                continue
            total_count += 1
            image_count += int(path.suffix.lower() in IMAGE_EXTENSIONS)

        rows.append(
            {
                "folder": folder.name,
                "image_files": image_count,
                "total_files": total_count,
            }
        )

    return rows


def write_counter_csv(path, total_counter, positive_counter):
    labels = sorted(set(total_counter) | set(positive_counter))
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["label", "total_count", "positive_count"])
        writer.writeheader()
        for label in labels:
            writer.writerow(
                {
                    "label": label,
                    "total_count": total_counter.get(label, 0),
                    "positive_count": positive_counter.get(label, 0),
                }
            )


def write_rows_csv(path, rows, fieldnames):
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def make_json_safe(value):
    if isinstance(value, Counter):
        return dict(value)
    if isinstance(value, defaultdict):
        return dict(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def main():
    parser = argparse.ArgumentParser(description="Analiza IncidentsDataset y genera informes en experimento1.")
    parser.add_argument("--dataset-root", default="../IncidentsDataset", help="Ruta a la carpeta IncidentsDataset")
    parser.add_argument("--output-dir", default="dataset_analysis/reports", help="Carpeta de salida de informes")
    parser.add_argument("--max-items", type=int, default=0, help="Limita elementos por JSON para pruebas rapidas")
    parser.add_argument(
        "--downloaded-images-root",
        default=None,
        help="Ruta a imagenes descargadas; por defecto data2/datos_extraidos dentro del dataset",
    )
    parser.add_argument("--skip-images", action="store_true", help="No inventariar imagenes descargadas")
    args = parser.parse_args()

    dataset_root = resolve_path(args.dataset_root)
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    downloaded_images_root = (
        resolve_path(args.downloaded_images_root)
        if args.downloaded_images_root
        else dataset_root / "data2" / "datos_extraidos"
    )

    known_incidents = load_category_file(dataset_root / "categories" / "incidents.txt")
    known_places = load_category_file(dataset_root / "categories" / "places.txt")

    json_results = []
    incident_total = Counter()
    incident_positive = Counter()
    place_total = Counter()
    place_positive = Counter()

    for json_name in DEFAULT_JSON_FILES:
        result = analyze_json_file(dataset_root / "data" / json_name, max_items=args.max_items)
        json_results.append(result)
        incident_total.update(result["incident_labels_total"])
        incident_positive.update(result["incident_labels_positive"])
        place_total.update(result["place_labels_total"])
        place_positive.update(result["place_labels_positive"])

    if args.skip_images:
        downloaded_images = {
            "exists": downloaded_images_root.exists(),
            "total_files": 0,
            "image_files": 0,
            "extensions": {},
            "skipped": True,
        }
        folder_rows = []
    else:
        downloaded_images = count_images(downloaded_images_root)
        folder_rows = inventory_downloaded_folders(downloaded_images_root)

    summary = {
        "dataset_root": str(dataset_root),
        "downloaded_images_root": str(downloaded_images_root),
        "max_items_per_json": args.max_items,
        "known_incident_classes": len(known_incidents),
        "known_place_classes": len(known_places),
        "json_files": json_results,
        "totals": {
            "items": sum(item["items"] for item in json_results),
            "items_with_incidents": sum(item["items_with_incidents"] for item in json_results),
            "items_with_places": sum(item["items_with_places"] for item in json_results),
            "missing_url": sum(item["missing_url"] for item in json_results),
            "incident_labels_seen": len(incident_total),
            "place_labels_seen": len(place_total),
        },
        "downloaded_images": downloaded_images,
        "downloaded_folder_count": len(folder_rows),
        "top_incidents_positive": incident_positive.most_common(25),
        "top_places_positive": place_positive.most_common(25),
    }

    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=make_json_safe),
        encoding="utf-8",
    )
    write_counter_csv(output_dir / "incident_distribution.csv", incident_total, incident_positive)
    write_counter_csv(output_dir / "place_distribution.csv", place_total, place_positive)
    write_rows_csv(output_dir / "folder_inventory.csv", folder_rows, ["folder", "image_files", "total_files"])

    print(f"Reports written to: {output_dir}")
    print(f"JSON items analyzed: {summary['totals']['items']}")
    print(f"Downloaded image files: {downloaded_images['image_files']}")
    print(f"Downloaded folders: {len(folder_rows)}")


if __name__ == "__main__":
    main()
