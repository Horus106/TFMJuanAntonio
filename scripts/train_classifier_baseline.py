"""
Baseline de clasificacion para incidents_cls_v1.

Lee un manifest CSV con rutas absolutas y entrena un clasificador single-label.
Por defecto usa el subset balanceado para validar el pipeline antes de escalar
al dataset completo.
"""
import argparse
import csv
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PIL import Image, ImageFile, ImageOps

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


ImageFile.LOAD_TRUNCATED_IMAGES = True


def resolve_path(path_value):
    path = Path(path_value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_manifest(path, split):
    rows = []
    with path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            if row["split"] == split:
                rows.append(row)
    return rows


class ManifestDataset(Dataset):
    def __init__(self, rows, transform=None):
        self.rows = rows
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image_path = row["image_path"]
        label = int(row["class_id"])

        try:
            with Image.open(image_path) as img:
                image = img.convert("RGB")
        except Exception:
            image = Image.new("RGB", (224, 224), (0, 0, 0))

        if row.get("augmentation", "") == "horizontal_flip":
            image = ImageOps.mirror(image)

        if self.transform is not None:
            image = self.transform(image)

        return image, label, index


def build_transforms(img_size, random_horizontal_flip=True):
    train_steps = [transforms.Resize((img_size, img_size))]
    if random_horizontal_flip:
        train_steps.append(transforms.RandomHorizontalFlip(p=0.5))
    train_steps.extend(
        [
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )
    train_tf = transforms.Compose(train_steps)
    eval_tf = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )
    return train_tf, eval_tf


def build_model(model_name, num_classes, pretrained=False, dropout=0.0):
    if model_name == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        if dropout > 0:
            model.fc = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(model.fc.in_features, num_classes),
            )
        else:
            model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if model_name == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_small(weights=weights)
        in_features = model.classifier[-1].in_features
        if dropout > 0:
            model.classifier[-1] = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(in_features, num_classes),
            )
        else:
            model.classifier[-1] = nn.Linear(in_features, num_classes)
        return model
    raise ValueError(f"Modelo no soportado: {model_name}")


def freeze_backbone(model, model_name):
    for param in model.parameters():
        param.requires_grad = False

    if model_name == "resnet18":
        for param in model.fc.parameters():
            param.requires_grad = True
        return

    if model_name == "mobilenet_v3_small":
        for param in model.classifier.parameters():
            param.requires_grad = True
        return

    raise ValueError(f"Modelo no soportado para congelar backbone: {model_name}")


def count_parameters(model):
    total = sum(param.numel() for param in model.parameters())
    trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    return total, trainable


def run_epoch(
    model,
    loader,
    criterion,
    device,
    optimizer=None,
    max_batches=0,
    log_interval=0,
    phase="train",
    collect_predictions=False,
    rows=None,
    classes=None,
    checkpoint_interval_batches=0,
    checkpoint_callback=None,
):
    is_train = optimizer is not None
    model.train(is_train)

    start_time = time.time()
    total_loss = 0.0
    total_correct = 0
    total_seen = 0
    batches = 0
    top3_correct = 0
    top5_correct = 0
    all_true = []
    all_pred = []
    val_predictions = []

    for images, labels, indices in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.set_grad_enabled(is_train):
            outputs = model(images)
            loss = criterion(outputs, labels)

            if is_train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

        preds = outputs.argmax(dim=1)
        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (preds == labels).sum().item()
        total_seen += batch_size
        batches += 1

        if collect_predictions:
            max_k = min(5, outputs.size(1))
            probs = torch.softmax(outputs, dim=1)
            top_probs, top_indices = torch.topk(probs, k=max_k, dim=1)
            labels_cpu = labels.detach().cpu()
            preds_cpu = preds.detach().cpu()
            indices_cpu = indices.detach().cpu()
            top_indices_cpu = top_indices.detach().cpu()
            top_probs_cpu = top_probs.detach().cpu()

            top3_correct += (
                top_indices_cpu[:, : min(3, max_k)] == labels_cpu.unsqueeze(1)
            ).any(dim=1).sum().item()
            top5_correct += (top_indices_cpu == labels_cpu.unsqueeze(1)).any(dim=1).sum().item()
            all_true.extend(labels_cpu.tolist())
            all_pred.extend(preds_cpu.tolist())

            if rows is not None and classes is not None:
                for item_pos, manifest_index in enumerate(indices_cpu.tolist()):
                    row = rows[manifest_index]
                    pred_id = int(preds_cpu[item_pos].item())
                    true_id = int(labels_cpu[item_pos].item())
                    record = {
                        "manifest_index": manifest_index,
                        "image_path": row.get("image_path", ""),
                        "relative_path": row.get("relative_path", ""),
                        "source_image_path": row.get("source_image_path", ""),
                        "true_id": true_id,
                        "true_class": classes[true_id],
                        "pred_id": pred_id,
                        "pred_class": classes[pred_id],
                        "pred_confidence": round(float(probs[item_pos, pred_id].item()), 6),
                    }
                    for rank in range(max_k):
                        cls_id = int(top_indices_cpu[item_pos, rank].item())
                        record[f"top{rank + 1}_id"] = cls_id
                        record[f"top{rank + 1}_class"] = classes[cls_id]
                        record[f"top{rank + 1}_prob"] = round(
                            float(top_probs_cpu[item_pos, rank].item()), 6
                        )
                    val_predictions.append(record)

        if log_interval and batches % log_interval == 0:
            elapsed = max(time.time() - start_time, 1e-6)
            img_s = total_seen / elapsed
            print(
                f"{phase} batch={batches} seen={total_seen} "
                f"loss={total_loss / total_seen:.4f} acc={total_correct / total_seen:.4f} "
                f"img_s={img_s:.2f}",
                flush=True,
            )

        if (
            is_train
            and checkpoint_interval_batches
            and checkpoint_callback is not None
            and batches % checkpoint_interval_batches == 0
        ):
            checkpoint_callback(
                {
                    "phase": phase,
                    "batches": batches,
                    "seen": total_seen,
                    "loss": total_loss / total_seen,
                    "acc": total_correct / total_seen,
                    "seconds": round(time.time() - start_time, 3),
                }
            )

        if max_batches and batches >= max_batches:
            break

    if total_seen == 0:
        return {"loss": 0.0, "acc": 0.0, "seen": 0, "batches": batches}

    elapsed = max(time.time() - start_time, 1e-6)
    return {
        "loss": total_loss / total_seen,
        "acc": total_correct / total_seen,
        "top3_acc": top3_correct / total_seen if collect_predictions else None,
        "top5_acc": top5_correct / total_seen if collect_predictions else None,
        "seen": total_seen,
        "batches": batches,
        "seconds": round(elapsed, 3),
        "img_s": round(total_seen / elapsed, 3),
        "true_labels": all_true,
        "pred_labels": all_pred,
        "predictions": val_predictions,
    }


def save_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def save_csv(path, rows, fieldnames):
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_confusion_matrix(true_labels, pred_labels, num_classes):
    matrix = [[0 for _ in range(num_classes)] for _ in range(num_classes)]
    for true_id, pred_id in zip(true_labels, pred_labels):
        matrix[true_id][pred_id] += 1
    return matrix


def build_per_class_metrics(matrix, classes):
    rows = []
    for class_id, class_name in enumerate(classes):
        tp = matrix[class_id][class_id]
        support = sum(matrix[class_id])
        predicted = sum(row[class_id] for row in matrix)
        fp = predicted - tp
        fn = support - tp
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append(
            {
                "class_id": class_id,
                "class_name": class_name,
                "support": support,
                "predicted": predicted,
                "true_positive": tp,
                "false_positive": fp,
                "false_negative": fn,
                "precision": round(precision, 6),
                "recall": round(recall, 6),
                "f1": round(f1, 6),
            }
        )
    return rows


def build_confusion_pairs(matrix, classes, limit=50):
    pairs = []
    for true_id, row in enumerate(matrix):
        for pred_id, count in enumerate(row):
            if true_id == pred_id or count == 0:
                continue
            pairs.append(
                {
                    "true_id": true_id,
                    "true_class": classes[true_id],
                    "pred_id": pred_id,
                    "pred_class": classes[pred_id],
                    "count": count,
                }
            )
    pairs.sort(key=lambda item: item["count"], reverse=True)
    return pairs[:limit]


def save_evaluation_artifacts(output_dir, val_metrics, classes, split_name="val"):
    true_labels = val_metrics.get("true_labels", [])
    pred_labels = val_metrics.get("pred_labels", [])
    if not true_labels:
        return {}

    matrix = build_confusion_matrix(true_labels, pred_labels, len(classes))
    per_class_rows = build_per_class_metrics(matrix, classes)
    confusion_pairs = build_confusion_pairs(matrix, classes)

    confusion_rows = []
    for true_id, row in enumerate(matrix):
        item = {"true_id": true_id, "true_class": classes[true_id]}
        for pred_id, count in enumerate(row):
            item[f"pred_{pred_id}"] = count
        confusion_rows.append(item)

    save_csv(
        output_dir / "per_class_metrics.csv",
        per_class_rows,
        [
            "class_id",
            "class_name",
            "support",
            "predicted",
            "true_positive",
            "false_positive",
            "false_negative",
            "precision",
            "recall",
            "f1",
        ],
    )
    save_csv(
        output_dir / "confusion_matrix.csv",
        confusion_rows,
        ["true_id", "true_class"] + [f"pred_{idx}" for idx in range(len(classes))],
    )
    save_csv(
        output_dir / "confusion_top_pairs.csv",
        confusion_pairs,
        ["true_id", "true_class", "pred_id", "pred_class", "count"],
    )

    predictions = val_metrics.get("predictions", [])
    if predictions:
        fieldnames = list(predictions[0].keys())
        save_csv(output_dir / f"{split_name}_predictions.csv", predictions, fieldnames)

    macro_precision = sum(row["precision"] for row in per_class_rows) / len(per_class_rows)
    macro_recall = sum(row["recall"] for row in per_class_rows) / len(per_class_rows)
    macro_f1 = sum(row["f1"] for row in per_class_rows) / len(per_class_rows)
    return {
        "macro_precision": round(macro_precision, 6),
        "macro_recall": round(macro_recall, 6),
        "macro_f1": round(macro_f1, 6),
        "top_confusions": confusion_pairs[:10],
    }


def compact_metrics(metrics):
    return {
        key: value
        for key, value in metrics.items()
        if key not in {"true_labels", "pred_labels", "predictions"} and value is not None
    }


def build_class_weights(rows, num_classes, device):
    counts = Counter(int(row["class_id"]) for row in rows)
    total = sum(counts.values())
    weights = []
    for class_id in range(num_classes):
        count = counts.get(class_id, 0)
        weight = total / (num_classes * count) if count else 0.0
        weights.append(weight)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def main():
    parser = argparse.ArgumentParser(description="Entrena baseline de clasificacion desde manifest.")
    parser.add_argument("--manifest", default="datasets/incidents_cls_v1_balanced/manifest.csv")
    parser.add_argument("--classes", default="datasets/incidents_cls_v1_balanced/classes.txt")
    parser.add_argument("--output-dir", default="results/classification_baseline_v1")
    parser.add_argument("--model", default="mobilenet_v3_small", choices=["mobilenet_v3_small", "resnet18"])
    parser.add_argument("--pretrained", action="store_true", help="Usa pesos ImageNet de torchvision")
    parser.add_argument("--freeze-backbone", action="store_true", help="Entrena solo la cabeza del modelo")
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.0, help="Dropout en la cabeza clasificadora.")
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--class-weights", default="none", choices=["none", "balanced"])
    parser.add_argument("--no-random-horizontal-flip", action="store_true", help="Desactiva RandomHorizontalFlip; util cuando el manifest ya incluye flip determinista.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-val-batches", type=int, default=0)
    parser.add_argument("--log-interval", type=int, default=0, help="Imprime progreso cada N batches")
    parser.add_argument("--checkpoint-interval-batches", type=int, default=0, help="Guarda running.pt cada N batches de train")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--resume-checkpoint", default="", help="Checkpoint .pt desde el que continuar")
    parser.add_argument("--ignore-optimizer-state", action="store_true", help="No carga el optimizador al reanudar")
    parser.add_argument("--eval-only", action="store_true", help="Evalua un checkpoint sin entrenar")
    parser.add_argument("--eval-split", default="val", choices=["train", "val", "test"], help="Split usado para validacion/evaluacion")
    args = parser.parse_args()

    set_seed(args.seed)

    manifest_path = resolve_path(args.manifest)
    classes_path = resolve_path(args.classes)
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Manifest: {manifest_path}", flush=True)
    print(f"Classes: {classes_path}", flush=True)
    print(f"Output dir: {output_dir}", flush=True)
    print("Loading classes...", flush=True)
    classes = [line.strip() for line in classes_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    print(f"Loaded classes: {len(classes)}", flush=True)
    print("Loading train manifest rows...", flush=True)
    train_rows = load_manifest(manifest_path, "train")
    print(f"Loaded train rows: {len(train_rows)}", flush=True)
    print(f"Loading {args.eval_split} manifest rows...", flush=True)
    val_rows = load_manifest(manifest_path, args.eval_split)
    print(f"Loaded {args.eval_split} rows: {len(val_rows)}", flush=True)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"Device: {device}", flush=True)

    train_tf, val_tf = build_transforms(args.img_size, random_horizontal_flip=not args.no_random_horizontal_flip)
    train_ds = ManifestDataset(train_rows, transform=train_tf)
    val_ds = ManifestDataset(val_rows, transform=val_tf)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = build_model(
        args.model,
        num_classes=len(classes),
        pretrained=args.pretrained,
        dropout=args.dropout,
    ).to(device)
    if args.freeze_backbone:
        freeze_backbone(model, args.model)
    total_params, trainable_params = count_parameters(model)
    print(f"Parameters: total={total_params} trainable={trainable_params}", flush=True)
    class_weights = None
    if args.class_weights == "balanced":
        class_weights = build_class_weights(train_rows, len(classes), device)
        print(f"Class weights: {[round(float(item), 6) for item in class_weights.cpu()]}", flush=True)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(
        [param for param in model.parameters() if param.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    start_epoch = 1
    resume_path = resolve_path(args.resume_checkpoint) if args.resume_checkpoint else None
    if resume_path:
        checkpoint = torch.load(resume_path, map_location=device)
        model.load_state_dict(checkpoint["model_state"])
        if "optimizer_state" in checkpoint and not args.ignore_optimizer_state:
            optimizer.load_state_dict(checkpoint["optimizer_state"])
        start_epoch = int(checkpoint.get("epoch", 0)) + 1
        print(f"Resuming from {resume_path} at epoch {start_epoch}", flush=True)

    config = vars(args).copy()
    config.update(
        {
            "manifest": str(manifest_path),
            "classes": str(classes_path),
            "num_classes": len(classes),
            "train_images": len(train_rows),
            "eval_split": args.eval_split,
            "eval_images": len(val_rows),
            "device_resolved": str(device),
        }
    )
    save_json(output_dir / "config.json", config)

    if args.eval_only:
        if not resume_path:
            raise ValueError("--eval-only requiere --resume-checkpoint")
        val_metrics = run_epoch(
            model,
            val_loader,
            criterion,
            device,
            optimizer=None,
            max_batches=args.max_val_batches,
            log_interval=args.log_interval,
            phase="val",
            collect_predictions=True,
            rows=val_rows,
            classes=classes,
        )
        summary = {
            "checkpoint": str(resume_path),
            "checkpoint_epoch": int(checkpoint.get("epoch", 0)),
            "eval_split": args.eval_split,
            "val": compact_metrics(val_metrics),
            "evaluation": save_evaluation_artifacts(output_dir, val_metrics, classes, args.eval_split),
        }
        save_json(output_dir / "summary.json", summary)
        print(
            f"Evaluation finished. "
            f"val_acc={val_metrics['acc']:.4f} top3={val_metrics['top3_acc']:.4f} "
            f"top5={val_metrics['top5_acc']:.4f}"
        )
        print(f"Results: {output_dir}")
        return

    history_path = output_dir / "history.json"
    if history_path.exists() and resume_path:
        history = json.loads(history_path.read_text(encoding="utf-8"))
    else:
        history = []
    best_acc = max((item["val"]["acc"] for item in history), default=-1.0)
    start_time = time.time()
    last_val_metrics = None

    if start_epoch > args.epochs:
        print(f"No epochs to run: start_epoch={start_epoch}, requested epochs={args.epochs}")

    for epoch in range(start_epoch, args.epochs + 1):
        epoch_start = time.time()

        def save_running_checkpoint(batch_metrics):
            checkpoint = {
                "model_name": args.model,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "classes": classes,
                "epoch": epoch,
                "batch_metrics": batch_metrics,
                "val_acc": None,
                "config": config,
                "checkpoint_kind": "running",
            }
            torch.save(checkpoint, output_dir / "running.pt")

        train_metrics = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer=optimizer,
            max_batches=args.max_train_batches,
            log_interval=args.log_interval,
            phase="train",
            checkpoint_interval_batches=args.checkpoint_interval_batches,
            checkpoint_callback=save_running_checkpoint,
        )
        val_metrics = run_epoch(
            model,
            val_loader,
            criterion,
            device,
            optimizer=None,
            max_batches=args.max_val_batches,
            log_interval=args.log_interval,
            phase="val",
            collect_predictions=True,
            rows=val_rows,
            classes=classes,
        )
        last_val_metrics = val_metrics

        record = {
            "epoch": epoch,
            "train": compact_metrics(train_metrics),
            "val": compact_metrics(val_metrics),
            "seconds": round(time.time() - epoch_start, 3),
        }
        history.append(record)
        save_json(output_dir / "history.json", history)

        print(
            f"epoch={epoch} "
            f"train_loss={train_metrics['loss']:.4f} train_acc={train_metrics['acc']:.4f} "
            f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['acc']:.4f} "
            f"train_img_s={train_metrics['img_s']:.2f} val_img_s={val_metrics['img_s']:.2f} "
            f"seconds={record['seconds']}"
        )

        checkpoint = {
            "model_name": args.model,
            "model_state": model.state_dict(),
            "classes": classes,
            "epoch": epoch,
            "val_acc": val_metrics["acc"],
            "config": config,
            "optimizer_state": optimizer.state_dict(),
            "checkpoint_kind": "epoch",
        }
        torch.save(checkpoint, output_dir / "last.pt")

        if val_metrics["acc"] > best_acc:
            best_acc = val_metrics["acc"]
            torch.save(checkpoint, output_dir / "best.pt")

    summary = {
        "best_val_acc": best_acc,
        "epochs": args.epochs,
        "total_seconds": round(time.time() - start_time, 3),
        "last": history[-1] if history else None,
    }
    if last_val_metrics is not None:
        summary["evaluation"] = save_evaluation_artifacts(output_dir, last_val_metrics, classes)
    save_json(output_dir / "summary.json", summary)
    print(f"Training finished. Best val acc: {best_acc:.4f}")
    print(f"Results: {output_dir}")


if __name__ == "__main__":
    main()
