"""
Genera una primera tabla de normalizacion de etiquetas descargadas.

El objetivo es producir un CSV revisable, no cerrar automaticamente todas las
decisiones semanticas. Las reglas conservadoras se marcan como keep/map y los
casos dudosos se dejan como review.
"""
import argparse
import csv
from pathlib import Path


ALIAS_MAP = {
    "airplane crash": "airplane accident",
    "airplane collision": "airplane accident",
    "airplane disaster": "airplane accident",
    "airplane explosion": "airplane accident",
    "airplane incident": "airplane accident",
    "airplane wreck": "airplane accident",
    "plane accident": "airplane accident",
    "plane collision": "airplane accident",
    "plane crash": "airplane accident",
    "plane disaster": "airplane accident",
    "plane explosion": "airplane accident",
    "plane incident": "airplane accident",
    "plane wreck": "airplane accident",
    "flood": "flooded",
    "river flood": "flooded",
    "coastal flood": "flooded",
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
    "maritime accident": "ship boat accident",
    "maritime collision": "ship boat accident",
    "maritime crash": "ship boat accident",
    "maritime disaster": "ship boat accident",
    "maritime explosion": "ship boat accident",
    "maritime incident": "ship boat accident",
    "maritime wreck": "ship boat accident",
    "track accident": "train accident",
    "track collision": "train accident",
    "track crash": "train accident",
    "track disaster": "train accident",
    "track explosion": "train accident",
    "track incident": "train accident",
    "track wreck": "train accident",
    "train collision": "train accident",
    "train crash": "train accident",
    "train disaster": "train accident",
    "train explosion": "train accident",
    "train incident": "train accident",
    "train wreck": "train accident",
    "dirty": "dirty contamined",
    "contaminated": "dirty contamined",
}

for vehicle in ("bicycle", "bus", "car", "motorcycle", "truck", "van"):
    for event in ("collision", "crash", "disaster", "explosion", "incident", "wreck"):
        ALIAS_MAP[f"{vehicle} {event}"] = f"{vehicle} accident"


PREFIX_MAP = {
    "blocked": "blocked",
    "burned": "burned",
    "collapsed": "collapsed",
    "damaged": "damaged",
    "destroyed": "damaged",
    "dirty": "dirty contamined",
    "contaminated": "dirty contamined",
    "flooded": "flooded",
    "under construction": "under construction",
}

REVIEW_PREFIXES = {
    "blizzard": "possible_weather_class",
    "demolition": "possible_damage_or_drop",
    "frozen": "possible_snow_or_ice_related",
    "snow": "possible_snow_covered_or_ice_storm",
    "winter": "possible_weather_class",
}

MULTI_WORD_PREFIXES = ("under construction",)


def resolve_path(path_value):
    path = Path(path_value)
    if not path.is_absolute():
        path = Path.cwd() / path
    return path.resolve()


def load_incidents(path):
    return {line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def read_downloaded_distribution(path):
    rows = []
    with path.open("r", newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            rows.append(
                {
                    "downloaded_label": row["downloaded_label"],
                    "image_files": int(row["image_files"]),
                }
            )
    return rows


def prefix_for(label):
    normalized = " ".join(label.strip().split())
    for prefix in MULTI_WORD_PREFIXES:
        if normalized == prefix or normalized.startswith(prefix + " "):
            return prefix
    return normalized.split()[0] if normalized else ""


def decide_mapping(label, known_incidents):
    if label in known_incidents:
        return "keep", label, "exact_canonical", "Etiqueta presente en incidents.txt."

    if label in ALIAS_MAP:
        return "map", ALIAS_MAP[label], "explicit_alias", "Alias conservador definido manualmente."

    prefix = prefix_for(label)
    if prefix in PREFIX_MAP:
        return "map", PREFIX_MAP[prefix], "prefix_map", f"Agrupacion por prefijo '{prefix}'."

    if prefix in REVIEW_PREFIXES:
        return "review", "", REVIEW_PREFIXES[prefix], f"Revisar grupo semantico '{prefix}'."

    return "review", "", "unmapped", "Sin regla automatica fiable."


def write_csv(path, rows):
    fieldnames = [
        "downloaded_label",
        "image_files",
        "action",
        "target_class",
        "rule",
        "notes",
    ]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_summary(path, rows):
    action_counts = {}
    action_images = {}
    target_counts = {}
    for row in rows:
        action = row["action"]
        images = int(row["image_files"])
        action_counts[action] = action_counts.get(action, 0) + 1
        action_images[action] = action_images.get(action, 0) + images
        if row["target_class"]:
            target_counts[row["target_class"]] = target_counts.get(row["target_class"], 0) + images

    with path.open("w", encoding="utf-8") as fh:
        fh.write("# Label Mapping v1 Summary\n\n")
        fh.write("## Actions\n\n")
        fh.write("| action | labels | image_files |\n")
        fh.write("| --- | ---: | ---: |\n")
        for action in sorted(action_counts):
            fh.write(f"| {action} | {action_counts[action]} | {action_images[action]} |\n")

        fh.write("\n## Top Target Classes\n\n")
        fh.write("| target_class | image_files |\n")
        fh.write("| --- | ---: |\n")
        for label, count in sorted(target_counts.items(), key=lambda item: (-item[1], item[0]))[:50]:
            fh.write(f"| {label} | {count} |\n")


def main():
    parser = argparse.ArgumentParser(description="Crea label_mapping_v1.csv a partir de etiquetas descargadas.")
    parser.add_argument(
        "--downloaded-labels",
        default="dataset_analysis/reports/downloaded/downloaded_label_distribution.csv",
        help="CSV con etiquetas descargadas e imagenes",
    )
    parser.add_argument(
        "--incidents",
        default="../IncidentsDataset/categories/incidents.txt",
        help="Lista canonica incidents.txt",
    )
    parser.add_argument(
        "--output-dir",
        default="dataset_analysis/label_mapping",
        help="Carpeta de salida",
    )
    args = parser.parse_args()

    downloaded_labels_path = resolve_path(args.downloaded_labels)
    incidents_path = resolve_path(args.incidents)
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    known_incidents = load_incidents(incidents_path)
    source_rows = read_downloaded_distribution(downloaded_labels_path)

    mapping_rows = []
    for row in source_rows:
        label = row["downloaded_label"]
        action, target, rule, notes = decide_mapping(label, known_incidents)
        mapping_rows.append(
            {
                "downloaded_label": label,
                "image_files": row["image_files"],
                "action": action,
                "target_class": target,
                "rule": rule,
                "notes": notes,
            }
        )

    mapping_rows.sort(key=lambda item: (-int(item["image_files"]), item["downloaded_label"]))

    write_csv(output_dir / "label_mapping_v1.csv", mapping_rows)
    write_summary(output_dir / "label_mapping_v1_summary.md", mapping_rows)

    print(f"Labels processed: {len(mapping_rows)}")
    print(f"Output: {output_dir / 'label_mapping_v1.csv'}")
    print(f"Summary: {output_dir / 'label_mapping_v1_summary.md'}")


if __name__ == "__main__":
    main()
