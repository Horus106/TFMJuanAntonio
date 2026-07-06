"""
Resume el estado de un CSV de etiquetado manual completo.
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = "dataset_analysis/reports/full_manual_labeling_720_clean_corrected_v2/manual_labels.csv"


def resolve_path(path_value):
    path = Path(path_value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def read_csv(path):
    with path.open("r", newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def print_counter(title, counter):
    print(title)
    for key, value in counter.most_common():
        print(f"  {key}: {value}")


def main():
    parser = argparse.ArgumentParser(description="Resume una cola de etiquetado manual.")
    parser.add_argument("--csv", default=DEFAULT_CSV)
    parser.add_argument("--batch-tag", default="")
    parser.add_argument("--json-output", default="")
    args = parser.parse_args()

    csv_path = resolve_path(args.csv)
    rows = read_csv(csv_path)
    if args.batch_tag:
        rows = [row for row in rows if row.get("batch_tag") == args.batch_tag]

    reviewed = [row for row in rows if (row.get("manual_label") or "").strip()]
    pending = [row for row in rows if not (row.get("manual_label") or "").strip()]

    payload = {
        "csv": str(csv_path),
        "batch_tag": args.batch_tag or "<all>",
        "rows": len(rows),
        "reviewed": len(reviewed),
        "pending": len(pending),
        "manual_label_distribution": dict(Counter((row.get("manual_label") or "<pending>") for row in rows)),
        "previous_class_distribution": dict(Counter(row.get("previous_target_class", "") for row in rows)),
        "split_distribution": dict(Counter(row.get("split", "") for row in rows)),
    }

    by_previous = defaultdict(Counter)
    for row in rows:
        by_previous[row.get("previous_target_class", "")][row.get("manual_label") or "<pending>"] += 1
    payload["manual_by_previous_class"] = {
        class_name: dict(counter) for class_name, counter in sorted(by_previous.items())
    }

    print(f"CSV: {csv_path}")
    print(f"Batch: {payload['batch_tag']}")
    print(f"Rows: {payload['rows']}")
    print(f"Reviewed: {payload['reviewed']}")
    print(f"Pending: {payload['pending']}")
    print_counter("Manual labels:", Counter(payload["manual_label_distribution"]))
    print_counter("Previous classes:", Counter(payload["previous_class_distribution"]))
    print_counter("Splits:", Counter(payload["split_distribution"]))
    print("Manual labels by previous class:")
    for class_name, counter in payload["manual_by_previous_class"].items():
        print(f"  {class_name}: {counter}")

    if args.json_output:
        output_path = resolve_path(args.json_output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"JSON: {output_path}")


if __name__ == "__main__":
    main()
