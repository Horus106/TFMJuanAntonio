"""
Predice etiquetas para las imagenes pendientes del etiquetado manual.

No modifica manual_labels.csv. Genera un CSV de propuestas con top-k,
confianza, margen y accion recomendada.
"""
import argparse
import csv
import json
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageFile

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from torch import nn


ImageFile.LOAD_TRUNCATED_IMAGES = True

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = "dataset_analysis/reports/full_manual_labeling_720_clean_corrected_v2/manual_labels.csv"
DEFAULT_CLASSES = "datasets/incidents_manual_batches01_02_720_hflip_v1/classes.txt"
DEFAULT_CHECKPOINT = "results/classification_manual_batches01_02_720_hflip_resnet18_pretrained_lr1e4_ls01_cw_epochs8/best.pt"
DEFAULT_OUTPUT = "dataset_analysis/reports/pending_predictions_manual_batches01_02_resnet18_v1"


class TeeStdout:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            if stream.closed:
                continue
            stream.write(text)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            if not stream.closed:
                stream.flush()


def resolve_path(path_value):
    path = Path(path_value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def read_rows(path):
    with path.open("r", newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def write_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def load_classes(path):
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_model(model_name, num_classes):
    if model_name == "resnet18":
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if model_name == "mobilenet_v3_small":
        model = models.mobilenet_v3_small(weights=None)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
        return model
    raise ValueError(f"Modelo no soportado: {model_name}")


class PendingDataset(Dataset):
    def __init__(self, rows, transform):
        self.rows = rows
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image_path = row.get("image_path", "")
        try:
            with Image.open(image_path) as img:
                image = img.convert("RGB")
        except Exception:
            image = Image.new("RGB", (224, 224), (0, 0, 0))
        return self.transform(image), index


def recommended_action(confidence, margin, high_threshold, medium_threshold, margin_threshold):
    if confidence >= high_threshold and margin >= margin_threshold:
        return "accept_candidate"
    if confidence >= medium_threshold:
        return "review_fast"
    return "review_priority"


def main():
    parser = argparse.ArgumentParser(description="Predice etiquetas para filas pendientes de manual_labels.csv.")
    parser.add_argument("--input-csv", default=DEFAULT_INPUT)
    parser.add_argument("--classes", default=DEFAULT_CLASSES)
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT)
    parser.add_argument("--model", default="resnet18", choices=["resnet18", "mobilenet_v3_small"])
    parser.add_argument("--img-size", type=int, default=720)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--log-interval", type=int, default=100)
    parser.add_argument("--high-threshold", type=float, default=0.90)
    parser.add_argument("--medium-threshold", type=float, default=0.70)
    parser.add_argument("--margin-threshold", type=float, default=0.20)
    parser.add_argument("--log-file", default="", help="Ruta opcional para duplicar stdout en fichero.")
    args = parser.parse_args()

    input_path = resolve_path(args.input_csv)
    classes_path = resolve_path(args.classes)
    checkpoint_path = resolve_path(args.checkpoint)
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    original_stdout = sys.stdout
    log_fh = None
    if args.log_file:
        log_path = resolve_path(args.log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_fh = log_path.open("w", encoding="utf-8")
        sys.stdout = TeeStdout(sys.stdout, log_fh)

    print(f"Input CSV: {input_path}", flush=True)
    print(f"Classes: {classes_path}", flush=True)
    print(f"Checkpoint: {checkpoint_path}", flush=True)
    print(f"Output dir: {output_dir}", flush=True)

    print("Reading input CSV...", flush=True)
    all_rows = read_rows(input_path)
    print("Filtering pending rows...", flush=True)
    rows = [row for row in all_rows if not (row.get("manual_label") or "").strip()]
    if args.max_images:
        rows = rows[: args.max_images]
    print("Loading classes file...", flush=True)
    classes = load_classes(classes_path)

    print(f"Total CSV rows: {len(all_rows)}", flush=True)
    print(f"Pending rows selected: {len(rows)}", flush=True)
    print(f"Classes loaded: {classes}", flush=True)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"Device: {device}", flush=True)

    print("Loading checkpoint...", flush=True)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    print("Building model...", flush=True)
    checkpoint_classes = checkpoint.get("classes", [])
    if checkpoint_classes and list(checkpoint_classes) != classes:
        raise ValueError(f"Clases del checkpoint no coinciden: {checkpoint_classes} != {classes}")

    model = build_model(args.model, len(classes)).to(device)
    print("Loading model state...", flush=True)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    print("Preparing dataloader...", flush=True)

    transform = transforms.Compose(
        [
            transforms.Resize((args.img_size, args.img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )
    loader = DataLoader(
        PendingDataset(rows, transform),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    predictions = []
    action_counter = Counter()
    pred_counter = Counter()
    start = time.time()
    seen = 0

    with torch.inference_mode():
        for batch_idx, (images, indices) in enumerate(loader, start=1):
            images = images.to(device, non_blocking=True)
            probs = torch.softmax(model(images), dim=1)
            top_probs, top_ids = torch.topk(probs, k=min(4, len(classes)), dim=1)
            for item_pos, row_index in enumerate(indices.tolist()):
                row = rows[row_index]
                top1_id = int(top_ids[item_pos, 0].item())
                top1_conf = float(top_probs[item_pos, 0].item())
                top2_id = int(top_ids[item_pos, 1].item()) if len(classes) > 1 else top1_id
                top2_conf = float(top_probs[item_pos, 1].item()) if len(classes) > 1 else 0.0
                margin = top1_conf - top2_conf
                action = recommended_action(
                    top1_conf,
                    margin,
                    args.high_threshold,
                    args.medium_threshold,
                    args.margin_threshold,
                )
                prediction = {
                    "queue_index": row.get("queue_index", ""),
                    "batch_tag": row.get("batch_tag", ""),
                    "batch_index": row.get("batch_index", ""),
                    "image_path": row.get("image_path", ""),
                    "source_image_path": row.get("source_image_path", ""),
                    "relative_path": row.get("relative_path", ""),
                    "split": row.get("split", ""),
                    "previous_class_id": row.get("previous_class_id", ""),
                    "previous_target_class": row.get("previous_target_class", ""),
                    "downloaded_label": row.get("downloaded_label", ""),
                    "pred_class": classes[top1_id],
                    "pred_class_id": str(top1_id),
                    "pred_confidence": f"{top1_conf:.6f}",
                    "top2_class": classes[top2_id],
                    "top2_class_id": str(top2_id),
                    "top2_confidence": f"{top2_conf:.6f}",
                    "margin": f"{margin:.6f}",
                    "recommended_action": action,
                }
                for rank in range(len(classes)):
                    cls_id = int(top_ids[item_pos, rank].item())
                    prediction[f"top{rank + 1}_class"] = classes[cls_id]
                    prediction[f"top{rank + 1}_confidence"] = f"{float(top_probs[item_pos, rank].item()):.6f}"
                predictions.append(prediction)
                action_counter[action] += 1
                pred_counter[classes[top1_id]] += 1
            seen += images.size(0)
            if args.log_interval and batch_idx % args.log_interval == 0:
                elapsed = max(time.time() - start, 1e-6)
                print(
                    f"batch={batch_idx} seen={seen}/{len(rows)} img_s={seen / elapsed:.2f} "
                    f"actions={dict(action_counter)}",
                    flush=True,
                )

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
        "pred_class",
        "pred_class_id",
        "pred_confidence",
        "top2_class",
        "top2_class_id",
        "top2_confidence",
        "margin",
        "recommended_action",
    ]
    for rank in range(len(classes)):
        fieldnames.extend([f"top{rank + 1}_class", f"top{rank + 1}_confidence"])
    write_csv(output_dir / "pending_predictions.csv", predictions, fieldnames)

    elapsed = time.time() - start
    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "input_csv": str(input_path),
        "classes": str(classes_path),
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "output_dir": str(output_dir),
        "model": args.model,
        "img_size": args.img_size,
        "batch_size": args.batch_size,
        "device": str(device),
        "total_csv_rows": len(all_rows),
        "pending_rows_selected": len(rows),
        "predictions_written": len(predictions),
        "seconds": round(elapsed, 3),
        "img_s": round(len(predictions) / max(elapsed, 1e-6), 3),
        "thresholds": {
            "high_threshold": args.high_threshold,
            "medium_threshold": args.medium_threshold,
            "margin_threshold": args.margin_threshold,
        },
        "pred_class_distribution": dict(pred_counter),
        "recommended_action_distribution": dict(action_counter),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Predictions written: {output_dir / 'pending_predictions.csv'}", flush=True)
    print(f"Summary: {output_dir / 'summary.json'}", flush=True)
    print(f"Action distribution: {dict(action_counter)}", flush=True)
    print(f"Prediction distribution: {dict(pred_counter)}", flush=True)
    print(f"Elapsed seconds: {elapsed:.3f} img_s={summary['img_s']}", flush=True)
    if log_fh:
        sys.stdout = original_stdout
        log_fh.close()


if __name__ == "__main__":
    main()
