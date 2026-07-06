"""
Crea label_mapping_v2.csv aplicando las propuestas de revision aceptadas.

Entrada:
    dataset_analysis/label_mapping/label_mapping_v1.csv
    dataset_analysis/label_mapping/label_mapping_review_labels_v1.csv

Salida:
    dataset_analysis/label_mapping/label_mapping_v2.csv
    dataset_analysis/label_mapping/label_mapping_v2_summary.md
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


def read_csv(path):
    with path.open("r", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def write_csv(path, rows, fieldnames):
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_review_decisions(path):
    decisions = {}
    for row in read_csv(path):
        decisions[row["downloaded_label"]] = row
    return decisions


def apply_decision(row, decision):
    proposed_action = decision["proposed_action"]
    proposed_target = decision["proposed_target_class"]

    updated = dict(row)
    updated["previous_action"] = row["action"]
    updated["previous_target_class"] = row["target_class"]

    if proposed_action == "drop_first_baseline":
        updated["action"] = "drop"
        updated["target_class"] = ""
        updated["rule"] = "review_drop_first_baseline"
        updated["notes"] = decision["rationale"]
    elif proposed_action == "keep_new":
        updated["action"] = "keep_new"
        updated["target_class"] = proposed_target
        updated["rule"] = "review_keep_new"
        updated["notes"] = decision["rationale"]
    elif proposed_action == "map":
        updated["action"] = "map"
        updated["target_class"] = proposed_target
        updated["rule"] = "review_map"
        updated["notes"] = decision["rationale"]
    else:
        updated["action"] = "review"
        updated["target_class"] = ""
        updated["rule"] = "review_unresolved"
        updated["notes"] = decision["rationale"]

    return updated


def write_summary(path, rows):
    action_labels = defaultdict(int)
    action_images = defaultdict(int)
    target_images = defaultdict(int)
    included_images = 0
    dropped_images = 0
    unresolved_images = 0

    for row in rows:
        action = row["action"]
        images = to_int(row["image_files"])
        action_labels[action] += 1
        action_images[action] += images

        if row["target_class"]:
            target_images[row["target_class"]] += images
            included_images += images
        elif action == "drop":
            dropped_images += images
        elif action == "review":
            unresolved_images += images

    with path.open("w", encoding="utf-8") as fh:
        fh.write("# Label Mapping v2 Summary\n\n")
        fh.write("## Global\n\n")
        fh.write(f"- Total labels: {len(rows)}\n")
        fh.write(f"- Included images: {included_images}\n")
        fh.write(f"- Dropped images: {dropped_images}\n")
        fh.write(f"- Unresolved review images: {unresolved_images}\n")
        fh.write(f"- Target classes: {len(target_images)}\n\n")

        fh.write("## Actions\n\n")
        fh.write("| action | labels | image_files |\n")
        fh.write("| --- | ---: | ---: |\n")
        for action in sorted(action_labels):
            fh.write(f"| {action} | {action_labels[action]} | {action_images[action]} |\n")

        fh.write("\n## Target Classes\n\n")
        fh.write("| target_class | image_files |\n")
        fh.write("| --- | ---: |\n")
        for target, count in sorted(target_images.items(), key=lambda item: (-item[1], item[0])):
            fh.write(f"| {target} | {count} |\n")


def main():
    parser = argparse.ArgumentParser(description="Aplica propuestas de revision y genera label_mapping_v2.csv.")
    parser.add_argument(
        "--mapping-v1",
        default="dataset_analysis/label_mapping/label_mapping_v1.csv",
        help="Archivo label_mapping_v1.csv",
    )
    parser.add_argument(
        "--review-decisions",
        default="dataset_analysis/label_mapping/label_mapping_review_labels_v1.csv",
        help="Archivo con decisiones propuestas para action=review",
    )
    parser.add_argument(
        "--output-dir",
        default="dataset_analysis/label_mapping",
        help="Carpeta de salida",
    )
    args = parser.parse_args()

    mapping_v1_path = resolve_path(args.mapping_v1)
    review_decisions_path = resolve_path(args.review_decisions)
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows_v1 = read_csv(mapping_v1_path)
    decisions = load_review_decisions(review_decisions_path)
    rows_v2 = []

    for row in rows_v1:
        if row["action"] == "review":
            decision = decisions.get(row["downloaded_label"])
            if decision is None:
                updated = dict(row)
                updated["previous_action"] = row["action"]
                updated["previous_target_class"] = row["target_class"]
                updated["rule"] = "review_missing_decision"
                updated["notes"] = "No se encontro decision de revision."
            else:
                updated = apply_decision(row, decision)
        else:
            updated = dict(row)
            updated["previous_action"] = row["action"]
            updated["previous_target_class"] = row["target_class"]
        rows_v2.append(updated)

    rows_v2.sort(key=lambda item: (-to_int(item["image_files"]), item["downloaded_label"]))

    fieldnames = [
        "downloaded_label",
        "image_files",
        "action",
        "target_class",
        "rule",
        "notes",
        "previous_action",
        "previous_target_class",
    ]
    write_csv(output_dir / "label_mapping_v2.csv", rows_v2, fieldnames)
    write_summary(output_dir / "label_mapping_v2_summary.md", rows_v2)

    print(f"Labels processed: {len(rows_v2)}")
    print(f"Output: {output_dir / 'label_mapping_v2.csv'}")
    print(f"Summary: {output_dir / 'label_mapping_v2_summary.md'}")


if __name__ == "__main__":
    main()
