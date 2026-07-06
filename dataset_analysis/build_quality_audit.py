"""
Genera una auditoria visual y tabular de calidad de dataset.

Entrada esperada: uno o varios CSV de predicciones generados por
train_classifier_baseline.py en modo eval-only. El script selecciona candidatos
probablemente problematicos y genera:
    - review_candidates.csv
    - summary.json
    - contact sheets por tipo de problema

No modifica el dataset original.
"""
import argparse
import csv
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


PROJECT_ROOT = Path(__file__).resolve().parents[1]


DEFAULT_PREDICTIONS = [
    "results/classification_priority_fire_collapse_flood_balanced90k_cache720_pretrained_lr1e4_ls01_epochs5_test_eval/test_predictions.csv"
]


CONFUSION_PAIRS = [
    ("collapse", "fire"),
    ("fire", "collapse"),
    ("flood", "collapse"),
    ("collapse", "flood"),
    ("fire", "flood"),
    ("flood", "fire"),
]


def resolve_path(path_value):
    path = Path(path_value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def read_predictions(paths):
    rows = []
    for path in paths:
        resolved = resolve_path(path)
        split_hint = resolved.name.replace("_predictions.csv", "")
        with resolved.open("r", newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                item = dict(row)
                item["prediction_file"] = str(resolved)
                item["eval_split"] = split_hint
                rows.append(item)
    return rows


def write_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def safe_name(value):
    return "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in value)


def source_label(row):
    relative = row.get("relative_path", "")
    return relative.split("/", 1)[0] if "/" in relative else relative


def margin(row):
    try:
        return float(row["top1_prob"]) - float(row["top2_prob"])
    except (KeyError, ValueError):
        return math.nan


def add_candidate(candidates, seen_keys, row, issue, score, note):
    key = (row["eval_split"], row["relative_path"], issue)
    if key in seen_keys:
        return
    seen_keys.add(key)

    item = {
        "issue": issue,
        "score": round(float(score), 6),
        "note": note,
        "eval_split": row.get("eval_split", ""),
        "relative_path": row.get("relative_path", ""),
        "source_label": source_label(row),
        "image_path": row.get("image_path", ""),
        "source_image_path": row.get("source_image_path", ""),
        "true_class": row.get("true_class", ""),
        "pred_class": row.get("pred_class", ""),
        "pred_confidence": row.get("pred_confidence", ""),
        "top1_class": row.get("top1_class", ""),
        "top1_prob": row.get("top1_prob", ""),
        "top2_class": row.get("top2_class", ""),
        "top2_prob": row.get("top2_prob", ""),
        "top3_class": row.get("top3_class", ""),
        "top3_prob": row.get("top3_prob", ""),
        "margin_top1_top2": round(margin(row), 6) if not math.isnan(margin(row)) else "",
        "review_decision": "",
        "review_notes": "",
    }
    candidates.append(item)


def select_ranked(rows, key_fn, limit, reverse=True):
    return sorted(rows, key=key_fn, reverse=reverse)[:limit]


def build_candidates(rows, args):
    candidates = []
    seen_keys = set()

    wrong = [row for row in rows if row["true_class"] != row["pred_class"]]
    correct = [row for row in rows if row["true_class"] == row["pred_class"]]

    for row in select_ranked(wrong, lambda r: float(r["pred_confidence"]), args.high_conf_errors):
        add_candidate(
            candidates,
            seen_keys,
            row,
            "wrong_high_confidence",
            float(row["pred_confidence"]),
            "El modelo discrepa de la etiqueta con confianza alta.",
        )

    low_conf = [row for row in rows if float(row["pred_confidence"]) <= args.low_conf_threshold]
    for row in select_ranked(low_conf, lambda r: float(r["pred_confidence"]), args.low_confidence, reverse=False):
        add_candidate(
            candidates,
            seen_keys,
            row,
            "low_confidence",
            1.0 - float(row["pred_confidence"]),
            "El modelo no encuentra una clase claramente dominante.",
        )

    low_margin = [row for row in rows if not math.isnan(margin(row)) and margin(row) <= args.low_margin_threshold]
    for row in select_ranked(low_margin, lambda r: margin(r), args.low_margin, reverse=False):
        add_candidate(
            candidates,
            seen_keys,
            row,
            "low_margin",
            1.0 - margin(row),
            "Las dos clases mas probables estan muy cerca.",
        )

    for true_class, pred_class in CONFUSION_PAIRS:
        pair_rows = [
            row for row in wrong if row["true_class"] == true_class and row["pred_class"] == pred_class
        ]
        for row in select_ranked(pair_rows, lambda r: float(r["pred_confidence"]), args.per_confusion):
            add_candidate(
                candidates,
                seen_keys,
                row,
                f"confusion_{true_class}_to_{pred_class}",
                float(row["pred_confidence"]),
                "Confusion principal del modelo; candidata para revisar etiqueta o ambiguedad.",
            )

    rng = random.Random(args.seed)
    grouped_source = defaultdict(list)
    for row in rows:
        grouped_source[(row["true_class"], source_label(row))].append(row)

    for (class_name, label), group_rows in grouped_source.items():
        if len(group_rows) < args.source_label_min_count:
            continue
        wrong_count = sum(row["true_class"] != row["pred_class"] for row in group_rows)
        wrong_rate = wrong_count / len(group_rows)
        if wrong_rate < args.source_label_min_wrong_rate:
            continue
        sorted_group = sorted(group_rows, key=lambda r: float(r["pred_confidence"]), reverse=True)
        for row in sorted_group[: args.per_suspicious_source_label]:
            add_candidate(
                candidates,
                seen_keys,
                row,
                "suspicious_source_label",
                wrong_rate,
                f"Source label con tasa de error alta: {label} ({wrong_rate:.3f}).",
            )

    # Muestra de aciertos de alta confianza para calibrar visualmente lo que si parece limpio.
    by_class_correct = defaultdict(list)
    for row in correct:
        by_class_correct[row["true_class"]].append(row)
    for class_name, class_rows in sorted(by_class_correct.items()):
        ranked = sorted(class_rows, key=lambda r: float(r["pred_confidence"]), reverse=True)
        for row in ranked[: args.correct_per_class]:
            add_candidate(
                candidates,
                seen_keys,
                row,
                "correct_high_confidence_reference",
                float(row["pred_confidence"]),
                "Referencia visual de ejemplo que el modelo considera claro.",
            )

    candidates.sort(key=lambda item: (item["issue"], item["eval_split"], item["true_class"], -item["score"]))
    return candidates


def load_image(path):
    try:
        with Image.open(path) as img:
            return img.convert("RGB")
    except Exception:
        return Image.new("RGB", (320, 240), (20, 20, 20))


def draw_wrapped_text(draw, xy, text, fill, font, max_chars):
    x, y = xy
    words = text.split()
    lines = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if len(candidate) > max_chars and current:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    for line in lines[:4]:
        draw.text((x, y), line, fill=fill, font=font)
        y += 14


def make_contact_sheet(rows, output_path, thumb_size, cols):
    if not rows:
        return
    font = ImageFont.load_default()
    rows_count = math.ceil(len(rows) / cols)
    cell_w = thumb_size
    cell_h = thumb_size + 82
    sheet = Image.new("RGB", (cols * cell_w, rows_count * cell_h), (245, 245, 245))
    draw = ImageDraw.Draw(sheet)

    for idx, row in enumerate(rows):
        col = idx % cols
        row_idx = idx // cols
        x = col * cell_w
        y = row_idx * cell_h
        image_path = row.get("source_image_path") or row.get("image_path")
        img = load_image(image_path)
        img = ImageOps.contain(img, (thumb_size, thumb_size))
        canvas = Image.new("RGB", (thumb_size, thumb_size), (30, 30, 30))
        canvas.paste(img, ((thumb_size - img.width) // 2, (thumb_size - img.height) // 2))
        sheet.paste(canvas, (x, y))

        label_y = y + thumb_size + 2
        title = f"{row['eval_split']} | true={row['true_class']} pred={row['pred_class']} ({row['pred_confidence']})"
        draw_wrapped_text(draw, (x + 4, label_y), title, (0, 0, 0), font, 42)
        draw_wrapped_text(draw, (x + 4, label_y + 30), row["relative_path"], (50, 50, 50), font, 42)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path, quality=90)


def create_contact_sheets(candidates, output_dir, args):
    grouped = defaultdict(list)
    for row in candidates:
        grouped[row["issue"]].append(row)

    contact_dir = output_dir / "contact_sheets"
    for issue, rows in sorted(grouped.items()):
        limited = rows[: args.contact_sheet_limit]
        make_contact_sheet(
            limited,
            contact_dir / f"{safe_name(issue)}.jpg",
            args.thumb_size,
            args.contact_cols,
        )


def summarize(rows, candidates):
    issue_counts = Counter(row["issue"] for row in candidates)
    split_counts = Counter(row["eval_split"] for row in candidates)
    true_counts = Counter(row["true_class"] for row in candidates)
    pred_counts = Counter(row["pred_class"] for row in candidates)
    source_counts = Counter(row["source_label"] for row in candidates)
    total_wrong = sum(row["true_class"] != row["pred_class"] for row in rows)
    return {
        "prediction_rows": len(rows),
        "prediction_wrong": total_wrong,
        "prediction_wrong_rate": round(total_wrong / len(rows), 6) if rows else 0.0,
        "candidates": len(candidates),
        "issue_counts": dict(issue_counts.most_common()),
        "candidate_split_counts": dict(split_counts.most_common()),
        "candidate_true_class_counts": dict(true_counts.most_common()),
        "candidate_pred_class_counts": dict(pred_counts.most_common()),
        "top_source_labels_in_candidates": dict(source_counts.most_common(30)),
        "review_labels": ["keep", "wrong_label", "ambiguous", "out_of_scope", "duplicate", "bad_image"],
    }


def main():
    parser = argparse.ArgumentParser(description="Genera candidatos de auditoria de calidad.")
    parser.add_argument("--predictions", nargs="+", default=DEFAULT_PREDICTIONS)
    parser.add_argument("--output-dir", default="dataset_analysis/reports/quality_audit_720")
    parser.add_argument("--high-conf-errors", type=int, default=150)
    parser.add_argument("--low-confidence", type=int, default=90)
    parser.add_argument("--low-conf-threshold", type=float, default=0.45)
    parser.add_argument("--low-margin", type=int, default=90)
    parser.add_argument("--low-margin-threshold", type=float, default=0.10)
    parser.add_argument("--per-confusion", type=int, default=40)
    parser.add_argument("--correct-per-class", type=int, default=20)
    parser.add_argument("--source-label-min-count", type=int, default=20)
    parser.add_argument("--source-label-min-wrong-rate", type=float, default=0.65)
    parser.add_argument("--per-suspicious-source-label", type=int, default=8)
    parser.add_argument("--contact-sheet-limit", type=int, default=60)
    parser.add_argument("--thumb-size", type=int, default=220)
    parser.add_argument("--contact-cols", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    output_dir = resolve_path(args.output_dir)
    rows = read_predictions(args.predictions)
    candidates = build_candidates(rows, args)

    fieldnames = [
        "issue",
        "score",
        "note",
        "eval_split",
        "relative_path",
        "source_label",
        "image_path",
        "source_image_path",
        "true_class",
        "pred_class",
        "pred_confidence",
        "top1_class",
        "top1_prob",
        "top2_class",
        "top2_prob",
        "top3_class",
        "top3_prob",
        "margin_top1_top2",
        "review_decision",
        "review_notes",
    ]
    write_csv(output_dir / "review_candidates.csv", candidates, fieldnames)
    write_json(output_dir / "summary.json", summarize(rows, candidates))
    create_contact_sheets(candidates, output_dir, args)

    print(f"Output dir: {output_dir}")
    print(f"Prediction rows: {len(rows)}")
    print(f"Candidates: {len(candidates)}")
    print("Issue counts:")
    for issue, count in Counter(row["issue"] for row in candidates).most_common():
        print(f"  {issue}: {count}")


if __name__ == "__main__":
    main()
