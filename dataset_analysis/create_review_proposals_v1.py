"""
Genera propuestas de decision para las filas action=review del label mapping v1.

No modifica label_mapping_v1.csv. Produce archivos auxiliares para revisar y
convertir posteriormente en un label_mapping_v2.csv definitivo.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path


PROPOSALS = {
    "possible_snow_or_ice_related": {
        "proposed_action": "keep_new",
        "proposed_target_class": "frozen",
        "rationale": "Agrupar estados frozen * como fenomeno visual propio, sin forzarlo a ice storm o snow covered.",
    },
    "possible_snow_covered_or_ice_storm": {
        "proposed_action": "keep_new",
        "proposed_target_class": "snow storm",
        "rationale": "Mantener snow storm como clase meteorologica propia para no mezclarla con ice storm.",
    },
    "possible_weather_class": {
        "proposed_action": "keep_new",
        "proposed_target_class": "winter storm",
        "rationale": "Agrupar blizzard y winter storm como fenomenos de tormenta invernal.",
    },
    "possible_damage_or_drop": {
        "proposed_action": "drop_first_baseline",
        "proposed_target_class": "",
        "rationale": "Demolition puede ser una accion controlada y no necesariamente un incidente; dejar fuera del primer baseline.",
    },
}

LABEL_OVERRIDES = {
    "blizzard": {
        "proposed_action": "map",
        "proposed_target_class": "winter storm",
        "rationale": "Blizzard se agrupa con winter storm por proximidad semantica.",
    },
    "winter storm": {
        "proposed_action": "keep_new",
        "proposed_target_class": "winter storm",
        "rationale": "Clase nueva propuesta para tormentas invernales.",
    },
}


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


def read_rows(path):
    with path.open("r", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def write_csv(path, rows, fieldnames):
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def proposal_for(row):
    label = row["downloaded_label"]
    if label in LABEL_OVERRIDES:
        return LABEL_OVERRIDES[label]
    return PROPOSALS.get(
        row["rule"],
        {
            "proposed_action": "manual_review",
            "proposed_target_class": "",
            "rationale": "No existe propuesta automatica para esta regla.",
        },
    )


def build_group_rows(review_rows):
    groups = defaultdict(
        lambda: {
            "labels": 0,
            "image_files": 0,
            "downloaded_labels": [],
            "proposed_actions": set(),
            "proposed_target_classes": set(),
            "rationales": set(),
        }
    )

    for row in review_rows:
        proposal = proposal_for(row)
        group = groups[row["rule"]]
        group["labels"] += 1
        group["image_files"] += to_int(row["image_files"])
        group["downloaded_labels"].append(row["downloaded_label"])
        group["proposed_actions"].add(proposal["proposed_action"])
        if proposal["proposed_target_class"]:
            group["proposed_target_classes"].add(proposal["proposed_target_class"])
        group["rationales"].add(proposal["rationale"])

    output = []
    for rule, data in groups.items():
        output.append(
            {
                "rule": rule,
                "labels": data["labels"],
                "image_files": data["image_files"],
                "proposed_actions": " | ".join(sorted(data["proposed_actions"])),
                "proposed_target_classes": " | ".join(sorted(data["proposed_target_classes"])),
                "downloaded_labels": " | ".join(data["downloaded_labels"][:40]),
                "rationale": " | ".join(sorted(data["rationales"])),
            }
        )

    return sorted(output, key=lambda item: (-item["image_files"], item["rule"]))


def build_label_rows(review_rows):
    output = []
    for row in review_rows:
        proposal = proposal_for(row)
        output.append(
            {
                "downloaded_label": row["downloaded_label"],
                "image_files": row["image_files"],
                "current_action": row["action"],
                "current_rule": row["rule"],
                "proposed_action": proposal["proposed_action"],
                "proposed_target_class": proposal["proposed_target_class"],
                "rationale": proposal["rationale"],
            }
        )

    return sorted(output, key=lambda item: (-to_int(item["image_files"]), item["downloaded_label"]))


def write_summary(path, group_rows, label_rows):
    total_images = sum(to_int(row["image_files"]) for row in label_rows)
    total_labels = len(label_rows)

    action_images = defaultdict(int)
    action_labels = defaultdict(int)
    for row in label_rows:
        action = row["proposed_action"]
        action_labels[action] += 1
        action_images[action] += to_int(row["image_files"])

    with path.open("w", encoding="utf-8") as fh:
        fh.write("# Review Proposals v1\n\n")
        fh.write(f"Review labels: {total_labels}\n\n")
        fh.write(f"Review images: {total_images}\n\n")
        fh.write("## Proposed Actions\n\n")
        fh.write("| proposed_action | labels | image_files |\n")
        fh.write("| --- | ---: | ---: |\n")
        for action in sorted(action_labels):
            fh.write(f"| {action} | {action_labels[action]} | {action_images[action]} |\n")

        fh.write("\n## Groups\n\n")
        fh.write("| rule | labels | image_files | proposed_target_classes |\n")
        fh.write("| --- | ---: | ---: | --- |\n")
        for row in group_rows:
            fh.write(
                f"| {row['rule']} | {row['labels']} | {row['image_files']} | {row['proposed_target_classes']} |\n"
            )


def main():
    parser = argparse.ArgumentParser(description="Propone decisiones para action=review en label_mapping_v1.csv.")
    parser.add_argument(
        "--mapping",
        default="dataset_analysis/label_mapping/label_mapping_v1.csv",
        help="Archivo label_mapping_v1.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="dataset_analysis/label_mapping",
        help="Carpeta de salida",
    )
    args = parser.parse_args()

    mapping_path = resolve_path(args.mapping)
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = read_rows(mapping_path)
    review_rows = [row for row in rows if row["action"] == "review"]
    group_rows = build_group_rows(review_rows)
    label_rows = build_label_rows(review_rows)

    write_csv(
        output_dir / "label_mapping_review_groups_v1.csv",
        group_rows,
        [
            "rule",
            "labels",
            "image_files",
            "proposed_actions",
            "proposed_target_classes",
            "downloaded_labels",
            "rationale",
        ],
    )
    write_csv(
        output_dir / "label_mapping_review_labels_v1.csv",
        label_rows,
        [
            "downloaded_label",
            "image_files",
            "current_action",
            "current_rule",
            "proposed_action",
            "proposed_target_class",
            "rationale",
        ],
    )
    write_summary(output_dir / "label_mapping_review_proposals_v1_summary.md", group_rows, label_rows)

    print(f"Review labels: {len(label_rows)}")
    print(f"Review groups: {len(group_rows)}")
    print(f"Output dir: {output_dir}")


if __name__ == "__main__":
    main()
