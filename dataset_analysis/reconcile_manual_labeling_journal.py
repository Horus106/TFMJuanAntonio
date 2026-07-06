"""
Sincroniza manual_labels.csv con manual_labels.journal.csv.

El journal es la fuente incremental de decisiones. Esta herramienta aplica los
eventos en orden, genera un backup del CSV pesado y opcionalmente compacta el
journal a una sola entrada efectiva por imagen.
"""
import argparse
import csv
import shutil
from collections import Counter
from datetime import datetime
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
        reader = csv.DictReader(fh)
        return list(reader), list(reader.fieldnames or [])


def write_csv(path, rows, fieldnames):
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    tmp_path.replace(path)


def backup(path, suffix):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    target = path.with_name(f"{path.stem}.{suffix}_{stamp}{path.suffix}")
    shutil.copy2(path, target)
    return target


def apply_journal(rows, journal_rows):
    by_index = {str(row.get("queue_index", "")): row for row in rows}
    latest = {}
    applied = 0
    for entry in journal_rows:
        queue_index = str(entry.get("queue_index", ""))
        row = by_index.get(queue_index)
        if not row:
            continue
        action = entry.get("journal_action") or "label"
        if action == "undo":
            row["manual_label"] = ""
            row["manual_notes"] = entry.get("manual_notes", "")
            row["manual_reviewed_at"] = entry.get("manual_reviewed_at", "")
            row["manual_source"] = "journal_undo"
        else:
            row["manual_label"] = entry.get("manual_label", "")
            row["manual_notes"] = entry.get("manual_notes", "")
            row["manual_reviewed_at"] = entry.get("manual_reviewed_at", "")
            row["manual_source"] = entry.get("manual_source", "journal")
        latest[queue_index] = dict(entry)
        applied += 1
    return applied, latest


def compact_journal(journal_path, latest):
    fields = [
        "journal_action",
        "queue_index",
        "relative_path",
        "batch_tag",
        "split",
        "manual_label",
        "manual_notes",
        "manual_reviewed_at",
        "manual_source",
    ]
    compact_rows = []
    for queue_index, row in sorted(latest.items(), key=lambda item: int(item[0]) if item[0].isdigit() else item[0]):
        compact = {field: row.get(field, "") for field in fields}
        if not compact["journal_action"]:
            compact["journal_action"] = "label"
        compact_rows.append(compact)
    backup_path = backup(journal_path, "backup_before_compact")
    write_csv(journal_path, compact_rows, fields)
    return backup_path, len(compact_rows)


def main():
    parser = argparse.ArgumentParser(description="Sincroniza manual_labels.csv con su journal.")
    parser.add_argument("--csv", default=DEFAULT_CSV)
    parser.add_argument("--journal", default="")
    parser.add_argument("--compact-journal", action="store_true")
    parser.add_argument("--no-backup", action="store_true")
    args = parser.parse_args()

    csv_path = resolve_path(args.csv)
    journal_path = resolve_path(args.journal) if args.journal else csv_path.with_name(f"{csv_path.stem}.journal.csv")
    rows, fieldnames = read_csv(csv_path)
    journal_rows, _ = read_csv(journal_path) if journal_path.exists() else ([], [])

    for field in ["manual_label", "manual_notes", "manual_reviewed_at", "manual_source"]:
        if field not in fieldnames:
            fieldnames.append(field)
            for row in rows:
                row[field] = ""

    before = Counter((row.get("manual_label") or "<pending>").strip() or "<pending>" for row in rows)
    applied, latest = apply_journal(rows, journal_rows)
    after = Counter((row.get("manual_label") or "<pending>").strip() or "<pending>" for row in rows)

    csv_backup = None
    if not args.no_backup:
        csv_backup = backup(csv_path, "backup_before_reconcile")
    write_csv(csv_path, rows, fieldnames)

    compact_info = None
    if args.compact_journal and journal_path.exists():
        compact_info = compact_journal(journal_path, latest)

    print(f"CSV: {csv_path}")
    print(f"Journal: {journal_path}")
    if csv_backup:
        print(f"CSV backup: {csv_backup}")
    print(f"CSV rows: {len(rows)}")
    print(f"Journal rows read: {len(journal_rows)}")
    print(f"Journal rows applied: {applied}")
    print(f"Unique journal queue_index: {len(latest)}")
    print(f"Before: {dict(before)}")
    print(f"After: {dict(after)}")
    print(f"Reviewed after: {sum(v for k, v in after.items() if k != '<pending>')}")
    print(f"Pending after: {after.get('<pending>', 0)}")
    if compact_info:
        journal_backup, compact_rows = compact_info
        print(f"Journal backup: {journal_backup}")
        print(f"Journal compacted rows: {compact_rows}")


if __name__ == "__main__":
    main()
