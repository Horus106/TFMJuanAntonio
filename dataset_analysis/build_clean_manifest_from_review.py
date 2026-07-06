"""
Construye un manifest limpio a partir de la revision manual.

No copia imagenes: el nuevo manifest sigue apuntando a la cache 720 existente y
excluye las imagenes marcadas como problematicas.
"""
import argparse
import csv
import json
from collections import Counter
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = "datasets/incidents_cls_v1_priority_fire_collapse_flood_balanced_90k_cache_720/manifest.csv"
DEFAULT_CLASSES = "datasets/incidents_cls_v1_priority_fire_collapse_flood_balanced_90k_cache_720/classes.txt"
DEFAULT_REVIEW = "dataset_analysis/reports/quality_audit_720_all_splits/review_candidates_consolidated.csv"
DEFAULT_OUTPUT = "datasets/incidents_cls_v1_priority_fire_collapse_flood_balanced_90k_cache_720_clean_corrected_v1"
DEFAULT_EXCLUDE = ["out_of_scope", "duplicate", "bad_image"]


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
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def counts(rows, key):
    return dict(Counter(row.get(key, "") for row in rows))


def read_classes(path):
    classes = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {name: str(index) for index, name in enumerate(classes)}


def review_decision(row):
    return (
        row.get("final_review_decision")
        or row.get("review_decision")
        or ""
    ).strip()


def review_resolution_source(row):
    return (
        row.get("resolution_source")
        or row.get("issue")
        or "review_candidates"
    )


def review_issues(row):
    return (
        row.get("issues")
        or row.get("candidate_issues")
        or row.get("issue")
        or ""
    )


def review_original_decisions(row):
    return (
        row.get("original_decisions")
        or row.get("candidate_review_decisions")
        or row.get("review_decision")
        or ""
    )


def main():
    parser = argparse.ArgumentParser(description="Construye un manifest limpio desde un CSV de revision.")
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST)
    parser.add_argument("--classes", default=DEFAULT_CLASSES)
    parser.add_argument("--review", default=DEFAULT_REVIEW)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT)
    parser.add_argument("--exclude-decisions", nargs="+", default=DEFAULT_EXCLUDE)
    args = parser.parse_args()

    manifest_path = resolve_path(args.manifest)
    classes_path = resolve_path(args.classes)
    review_path = resolve_path(args.review)
    output_dir = resolve_path(args.output_dir)
    exclude_decisions = set(args.exclude_decisions)
    class_to_id = read_classes(classes_path)

    manifest_rows, manifest_fields = read_csv(manifest_path)
    review_rows, _ = read_csv(review_path)
    manifest_relative_paths = {row.get("relative_path", "") for row in manifest_rows}
    review_by_relative = {
        row.get("relative_path", ""): row
        for row in review_rows
        if row.get("relative_path", "")
    }

    kept_rows = []
    removed_rows = []
    reviewed_kept = 0
    for row in manifest_rows:
        relative_path = row.get("relative_path", "")
        review = review_by_relative.get(relative_path)
        decision = review_decision(review or {})
        if review and decision in exclude_decisions:
            removed = dict(row)
            removed["final_review_decision"] = decision
            removed["resolution_source"] = review_resolution_source(review)
            removed["review_issues"] = review_issues(review)
            removed["original_decisions"] = review_original_decisions(review)
            removed_rows.append(removed)
            continue
        clean = dict(row)
        clean["final_review_decision"] = decision
        clean["resolution_source"] = review_resolution_source(review) if review else "not_reviewed_candidate"
        clean["original_target_class"] = row.get("original_target_class") or row.get("target_class", "")
        clean["original_class_id"] = row.get("original_class_id") or row.get("class_id", "")
        clean["label_correction"] = ""
        if review and decision == "wrong_label":
            corrected_class = review.get("pred_class", "").strip()
            if corrected_class in class_to_id:
                clean["target_class"] = corrected_class
                clean["class_id"] = class_to_id[corrected_class]
                previous_correction = row.get("label_correction", "").strip()
                clean["label_correction"] = (
                    f"{previous_correction}|true_to_pred_class"
                    if previous_correction
                    else "true_to_pred_class"
                )
        if review:
            reviewed_kept += 1
        kept_rows.append(clean)

    manifest_out_fields = list(manifest_fields)
    for field in [
        "final_review_decision",
        "resolution_source",
        "original_target_class",
        "original_class_id",
        "label_correction",
    ]:
        if field not in manifest_out_fields:
            manifest_out_fields.append(field)

    removed_fields = list(manifest_fields)
    for field in ["final_review_decision", "resolution_source", "review_issues", "original_decisions"]:
        if field not in removed_fields:
            removed_fields.append(field)

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "manifest.csv", kept_rows, manifest_out_fields)
    write_csv(output_dir / "removed_by_review.csv", removed_rows, removed_fields)
    classes_text = classes_path.read_text(encoding="utf-8")
    (output_dir / "classes.txt").write_text(classes_text, encoding="utf-8")

    class_distribution = [
        {"target_class": key, "count": value}
        for key, value in sorted(Counter(row.get("target_class", "") for row in kept_rows).items())
    ]
    write_csv(output_dir / "class_distribution.csv", class_distribution, ["target_class", "count"])

    removed_distribution = [
        {"final_review_decision": key, "count": value}
        for key, value in sorted(Counter(row.get("final_review_decision", "") for row in removed_rows).items())
    ]
    write_csv(output_dir / "removed_decision_distribution.csv", removed_distribution, ["final_review_decision", "count"])

    metadata = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "input_manifest": str(manifest_path),
        "review_consolidated": str(review_path),
        "exclude_decisions": sorted(exclude_decisions),
        "input_rows": len(manifest_rows),
        "review_rows_unique": len(review_rows),
        "review_rows_matched_manifest": sum(1 for row in review_rows if row.get("relative_path", "") in manifest_relative_paths),
        "kept_rows": len(kept_rows),
        "removed_rows": len(removed_rows),
        "reviewed_kept_rows": reviewed_kept,
        "corrected_wrong_label_rows": sum(1 for row in kept_rows if row.get("label_correction") == "true_to_pred_class"),
        "class_distribution": counts(kept_rows, "target_class"),
        "split_distribution": counts(kept_rows, "split"),
        "removed_decision_distribution": counts(removed_rows, "final_review_decision"),
        "removed_class_distribution": counts(removed_rows, "target_class"),
        "removed_split_distribution": counts(removed_rows, "split"),
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Output: {output_dir}")
    print(f"Input rows: {len(manifest_rows)}")
    print(f"Kept rows: {len(kept_rows)}")
    print(f"Removed rows: {len(removed_rows)}")


if __name__ == "__main__":
    main()
