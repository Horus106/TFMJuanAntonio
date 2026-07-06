"""
Deduplica un review_candidates.csv por relative_path.

Cuando una misma imagen aparece por varios criterios de auditoria, conserva una
sola fila. Si alguna aparicion ya fue revisada, se prefiere esa fila. Los
motivos originales se guardan en columnas auxiliares para no perder contexto.
"""
import argparse
import csv
import shutil
from collections import defaultdict
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = "dataset_analysis/reports/quality_audit_720_clean_corrected_v1_all_splits/review_candidates.csv"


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


def backup_csv(path):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = path.with_name(f"{path.stem}.backup_dedupe_{stamp}{path.suffix}")
    shutil.copy2(path, backup_path)
    return backup_path


def reviewed(row):
    return bool((row.get("review_decision") or "").strip())


def score_value(row):
    try:
        return float(row.get("score", "0"))
    except ValueError:
        return 0.0


def choose_representative(group):
    reviewed_rows = [row for row in group if reviewed(row)]
    candidates = reviewed_rows if reviewed_rows else group
    priority = {
        "suspicious_source_label": 6,
        "wrong_high_confidence": 5,
        "confusion_collapse_to_fire": 4,
        "confusion_collapse_to_flood": 4,
        "confusion_fire_to_collapse": 4,
        "confusion_fire_to_flood": 4,
        "confusion_flood_to_collapse": 4,
        "confusion_flood_to_fire": 4,
        "low_confidence": 3,
        "low_margin": 2,
        "correct_high_confidence_reference": 1,
    }
    return sorted(
        candidates,
        key=lambda row: (priority.get(row.get("issue", ""), 0), score_value(row)),
        reverse=True,
    )[0]


def dedupe(rows):
    groups = defaultdict(list)
    passthrough = []
    for row in rows:
        key = (row.get("relative_path") or "").strip()
        if key:
            groups[key].append(row)
        else:
            passthrough.append(row)

    deduped = []
    conflicts = []
    for key, group in groups.items():
        decisions = {
            (row.get("review_decision") or "").strip()
            for row in group
            if (row.get("review_decision") or "").strip()
        }
        if len(decisions) > 1:
            conflicts.append(key)
        representative = dict(choose_representative(group))
        representative["candidate_duplicate_count"] = str(len(group))
        representative["candidate_issues"] = "|".join(sorted({row.get("issue", "") for row in group}))
        representative["candidate_scores"] = "|".join(str(row.get("score", "")) for row in group)
        representative["candidate_review_decisions"] = "|".join(sorted(decisions))
        deduped.append(representative)

    deduped.extend(passthrough)
    deduped.sort(key=lambda row: (row.get("issue", ""), row.get("eval_split", ""), row.get("true_class", ""), -score_value(row)))
    return deduped, conflicts


def main():
    parser = argparse.ArgumentParser(description="Deduplica review_candidates.csv por relative_path.")
    parser.add_argument("--csv", default=DEFAULT_CSV)
    parser.add_argument("--output", default="", help="Si se omite, sobrescribe el CSV de entrada.")
    parser.add_argument("--no-backup", action="store_true")
    args = parser.parse_args()

    input_path = resolve_path(args.csv)
    output_path = resolve_path(args.output) if args.output else input_path
    rows, fieldnames = read_csv(input_path)

    for field in [
        "candidate_duplicate_count",
        "candidate_issues",
        "candidate_scores",
        "candidate_review_decisions",
    ]:
        if field not in fieldnames:
            fieldnames.append(field)

    deduped, conflicts = dedupe(rows)
    if conflicts:
        raise SystemExit(f"No se puede deduplicar automaticamente: {len(conflicts)} conflictos de decision no vacios.")

    backup_path = None
    if output_path == input_path and not args.no_backup:
        backup_path = backup_csv(input_path)
    write_csv(output_path, deduped, fieldnames)

    print(f"Input: {input_path}")
    print(f"Output: {output_path}")
    if backup_path:
        print(f"Backup: {backup_path}")
    print(f"Rows before: {len(rows)}")
    print(f"Rows after: {len(deduped)}")
    print(f"Removed duplicate rows: {len(rows) - len(deduped)}")
    print(f"Reviewed after: {sum(1 for row in deduped if reviewed(row))}")
    print(f"Pending after: {sum(1 for row in deduped if not reviewed(row))}")


if __name__ == "__main__":
    main()
