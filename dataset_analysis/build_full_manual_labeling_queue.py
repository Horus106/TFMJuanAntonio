"""
Construye una cola de etiquetado manual para todo un manifest.

La cola no modifica el dataset: crea un CSV con una fila por imagen y columnas
manuales vacias para que una interfaz de revision las rellene.
"""
import argparse
import csv
import json
import random
from collections import Counter
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = (
    "datasets/incidents_cls_v1_priority_fire_collapse_flood_balanced_90k_cache_720_clean_corrected_v2/"
    "manifest.csv"
)
DEFAULT_OUTPUT = "dataset_analysis/reports/full_manual_labeling_720_clean_corrected_v2/manual_labels.csv"
DEFAULT_PREFILL_REVIEWS = [
    "dataset_analysis/reports/quality_audit_720_all_splits/review_candidates_consolidated.csv",
    "dataset_analysis/reports/quality_audit_720_clean_corrected_v1_all_splits/review_candidates.csv",
]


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


def review_decision(row):
    return (row.get("final_review_decision") or row.get("review_decision") or "").strip()


def map_review_to_manual_label(review):
    decision = review_decision(review)
    if decision == "wrong_label":
        return (review.get("pred_class") or "").strip()
    if decision in {"out_of_scope", "duplicate", "bad_image"}:
        return "discard"
    if decision in {"keep", "ambiguous"}:
        return (review.get("true_class") or "").strip()
    return ""


def load_prefill_reviews(paths):
    reviews = {}
    for path_value in paths:
        path = resolve_path(path_value)
        if not path.exists():
            continue
        rows, _ = read_csv(path)
        for row in rows:
            relative_path = row.get("relative_path", "")
            label = map_review_to_manual_label(row)
            if relative_path and label in {"fire", "flood", "collapse", "discard"}:
                reviews[relative_path] = {
                    "manual_label": label,
                    "manual_notes": f"prefill_from={path.name}; decision={review_decision(row)}",
                    "manual_reviewed_at": row.get("final_reviewed_at") or row.get("reviewed_at") or "",
                    "manual_source": str(path),
                }
    return reviews


def assign_sequential_batches(queue, batch_size):
    pending_index = 0
    for row in queue:
        if row.get("manual_label"):
            row["batch_tag"] = "prefilled"
            row["batch_index"] = ""
            continue
        batch_number = pending_index // batch_size + 1
        row["batch_tag"] = f"batch_{batch_number:03d}"
        row["batch_index"] = pending_index
        pending_index += 1
    return pending_index


def assign_balanced_previous_class_batches(queue, per_class_batch_size):
    classes = ["collapse", "fire", "flood"]
    pending_by_class = {class_name: [] for class_name in classes}
    for row in queue:
        if row.get("manual_label"):
            row["batch_tag"] = "prefilled"
            row["batch_index"] = ""
            continue
        class_name = row.get("previous_target_class", "")
        pending_by_class.setdefault(class_name, []).append(row)

    pending_total = sum(len(rows) for rows in pending_by_class.values())
    batch_number = 1
    assigned_total = 0
    offsets = {class_name: 0 for class_name in pending_by_class}
    while assigned_total < pending_total:
        assigned_this_batch = 0
        for class_name in classes:
            start = offsets.get(class_name, 0)
            end = start + per_class_batch_size
            chunk = pending_by_class.get(class_name, [])[start:end]
            for index, row in enumerate(chunk):
                row["batch_tag"] = f"batch_{batch_number:03d}"
                row["batch_index"] = index
            offsets[class_name] = end
            assigned_this_batch += len(chunk)
        if assigned_this_batch == 0:
            for class_name, class_rows in pending_by_class.items():
                if class_name in classes:
                    continue
                start = offsets.get(class_name, 0)
                end = start + per_class_batch_size
                chunk = class_rows[start:end]
                for index, row in enumerate(chunk):
                    row["batch_tag"] = f"batch_{batch_number:03d}"
                    row["batch_index"] = index
                offsets[class_name] = end
                assigned_this_batch += len(chunk)
        assigned_total += assigned_this_batch
        batch_number += 1
    return pending_total


def main():
    parser = argparse.ArgumentParser(description="Crea cola CSV para etiquetado manual completo.")
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--shuffle", action="store_true", help="Mezcla las imagenes de forma reproducible.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=1000)
    parser.add_argument("--balanced-batches", action="store_true")
    parser.add_argument("--per-class-per-batch", type=int, default=5000)
    parser.add_argument("--prefill-review", nargs="*", default=DEFAULT_PREFILL_REVIEWS)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    manifest_path = resolve_path(args.manifest)
    output_path = resolve_path(args.output)
    if output_path.exists() and not args.overwrite:
        raise SystemExit(f"Ya existe {output_path}. Usa --overwrite si quieres regenerarlo.")

    rows, _ = read_csv(manifest_path)
    prefill_reviews = load_prefill_reviews(args.prefill_review)
    queue = []
    for index, row in enumerate(rows):
        relative_path = row.get("relative_path", "")
        prefill = prefill_reviews.get(relative_path, {})
        queue.append({
            "queue_index": index,
            "batch_tag": "",
            "batch_index": "",
            "image_path": row.get("image_path", ""),
            "source_image_path": row.get("source_image_path", ""),
            "relative_path": relative_path,
            "split": row.get("split", ""),
            "previous_class_id": row.get("class_id", ""),
            "previous_target_class": row.get("target_class", ""),
            "downloaded_label": row.get("downloaded_label", ""),
            "source_folder": row.get("source_folder", ""),
            "cache_relative_path": row.get("cache_relative_path", ""),
            "manual_label": prefill.get("manual_label", ""),
            "manual_notes": prefill.get("manual_notes", ""),
            "manual_reviewed_at": prefill.get("manual_reviewed_at", ""),
            "manual_source": prefill.get("manual_source", ""),
        })

    if args.shuffle:
        random.Random(args.seed).shuffle(queue)
        for index, row in enumerate(queue):
            row["queue_index"] = index

    if args.balanced_batches:
        pending_count = assign_balanced_previous_class_batches(queue, args.per_class_per_batch)
    else:
        pending_count = assign_sequential_batches(queue, args.batch_size)

    fieldnames = [
        "queue_index",
        "batch_tag",
        "batch_index",
        "image_path",
        "source_image_path",
        "relative_path",
        "split",
        "previous_class_id",
        "previous_target_class",
        "downloaded_label",
        "source_folder",
        "cache_relative_path",
        "manual_label",
        "manual_notes",
        "manual_reviewed_at",
        "manual_source",
    ]
    write_csv(output_path, queue, fieldnames)

    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "input_manifest": str(manifest_path),
        "output": str(output_path),
        "rows": len(queue),
        "shuffle": bool(args.shuffle),
        "seed": args.seed,
        "batch_size": args.batch_size,
        "balanced_batches": bool(args.balanced_batches),
        "per_class_per_batch": args.per_class_per_batch,
        "prefill_review_files": [str(resolve_path(path)) for path in args.prefill_review],
        "prefilled_rows": sum(1 for row in queue if row["batch_tag"] == "prefilled"),
        "pending_rows": pending_count,
        "batch_count": len({row["batch_tag"] for row in queue if row["batch_tag"].startswith("batch_")}),
        "split_distribution": dict(Counter(row["split"] for row in queue)),
        "previous_class_distribution": dict(Counter(row["previous_target_class"] for row in queue)),
        "manual_label_distribution": dict(Counter(row["manual_label"] or "<pending>" for row in queue)),
        "batch_distribution": dict(Counter(row["batch_tag"] for row in queue)),
        "manual_labels": ["fire", "flood", "collapse", "discard"],
    }
    (output_path.parent / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Output: {output_path}")
    print(f"Rows: {len(queue)}")
    print(f"Prefilled: {summary['prefilled_rows']}")
    print(f"Pending: {summary['pending_rows']}")
    print(f"Batches: {summary['batch_count']}")
    print(f"Summary: {output_path.parent / 'summary.json'}")


if __name__ == "__main__":
    main()
