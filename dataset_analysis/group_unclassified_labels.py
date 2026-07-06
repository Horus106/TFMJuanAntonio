"""
Agrupa etiquetas no clasificadas por matching mecanico.

Entrada esperada:
    dataset_analysis/reports/downloaded/unclassified_folders.csv

Salidas:
    dataset_analysis/reports/downloaded/grouped_unclassified_exact.csv
    dataset_analysis/reports/downloaded/grouped_unclassified_first_word.csv

La agrupacion exacta usa downloaded_label tal cual. La agrupacion por primera
palabra toma el primer token antes del primer espacio, util para casos como:
    collapsed bridge
    collapsed building facade
    blocked street
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path


def resolve_path(path_value):
    path = Path(path_value)
    if not path.is_absolute():
        path = Path.cwd() / path
    return path.resolve()


def to_int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


MULTI_WORD_PREFIXES = (
    "under construction",
)


def first_word(value):
    value = value.strip()
    if not value:
        return ""
    normalized = " ".join(value.split())
    for prefix in MULTI_WORD_PREFIXES:
        if normalized == prefix or normalized.startswith(prefix + " "):
            return prefix
    return value.split()[0]


def add_row(group, row):
    group["folders"] += 1
    group["image_files"] += to_int(row.get("image_files"))
    group["total_files"] += to_int(row.get("total_files"))
    group["bytes"] += to_int(row.get("bytes"))

    label = row.get("downloaded_label", "")
    folder = row.get("folder", "")
    context = row.get("context", "")

    if label:
        group["downloaded_labels"].add(label)
    if folder:
        group["example_folders"].append(folder)
    if context:
        group["contexts"].add(context)


def build_group_rows(groups, key_name):
    rows = []
    for key, data in groups.items():
        examples = data["example_folders"][:8]
        labels = sorted(data["downloaded_labels"])
        contexts = sorted(data["contexts"])
        rows.append(
            {
                key_name: key,
                "folders": data["folders"],
                "image_files": data["image_files"],
                "total_files": data["total_files"],
                "gb": round(data["bytes"] / (1024**3), 3),
                "unique_downloaded_labels": len(labels),
                "downloaded_labels": " | ".join(labels[:30]),
                "unique_contexts": len(contexts),
                "contexts": " | ".join(contexts[:30]),
                "example_folders": " | ".join(examples),
            }
        )

    return sorted(rows, key=lambda item: (-item["image_files"], item[key_name]))


def write_csv(path, rows, fieldnames):
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Agrupa unclassified_folders por etiqueta exacta y primera palabra.")
    parser.add_argument(
        "--input",
        default="dataset_analysis/reports/downloaded/unclassified_folders.csv",
        help="CSV de carpetas no clasificadas",
    )
    parser.add_argument(
        "--output-dir",
        default="dataset_analysis/reports/downloaded",
        help="Carpeta de salida",
    )
    args = parser.parse_args()

    input_path = resolve_path(args.input)
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    exact_groups = defaultdict(
        lambda: {
            "folders": 0,
            "image_files": 0,
            "total_files": 0,
            "bytes": 0,
            "downloaded_labels": set(),
            "contexts": set(),
            "example_folders": [],
        }
    )
    first_word_groups = defaultdict(
        lambda: {
            "folders": 0,
            "image_files": 0,
            "total_files": 0,
            "bytes": 0,
            "downloaded_labels": set(),
            "contexts": set(),
            "example_folders": [],
        }
    )

    with input_path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            label = row.get("downloaded_label", "").strip()
            if not label:
                continue
            add_row(exact_groups[label], row)
            add_row(first_word_groups[first_word(label)], row)

    exact_rows = build_group_rows(exact_groups, "downloaded_label")
    first_word_rows = build_group_rows(first_word_groups, "first_word_group")

    common_fields = [
        "folders",
        "image_files",
        "total_files",
        "gb",
        "unique_downloaded_labels",
        "downloaded_labels",
        "unique_contexts",
        "contexts",
        "example_folders",
    ]
    write_csv(output_dir / "grouped_unclassified_exact.csv", exact_rows, ["downloaded_label"] + common_fields)
    write_csv(output_dir / "grouped_unclassified_first_word.csv", first_word_rows, ["first_word_group"] + common_fields)

    print(f"Input: {input_path}")
    print(f"Exact groups: {len(exact_rows)}")
    print(f"First-word groups: {len(first_word_rows)}")
    print(f"Reports written to: {output_dir}")


if __name__ == "__main__":
    main()
