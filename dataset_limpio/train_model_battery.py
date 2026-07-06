"""
Bateria de entrenamiento para el dataset_limpio.

Entrena varios modelos puros e hibridos durante el mismo numero de epocas y
registra metricas por epoca en CSV por modelo y en un CSV global.

Salidas principales:
    outputs/model_battery_<timestamp>/
        combined_epoch_metrics.csv
        models/<model_name>/epoch_metrics.csv
        models/<model_name>/confusion_val_epoch_XXX.csv
        models/<model_name>/confusion_val_epoch_XXX.png
        models/<model_name>/best.pt
        models/<model_name>/last.pt
        models/<model_name>/test_metrics.csv
        models/<model_name>/test_predictions.csv
"""
import argparse
import csv
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageFile

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

try:
    import timm
except ImportError as exc:
    raise SystemExit("Falta timm. Instala dependencias con: pip install -r requirements.txt") from exc


ImageFile.LOAD_TRUNCATED_IMAGES = True

SCRIPT_DIR = Path(__file__).resolve().parent

DEFAULT_MODELS = [
    "resnet50",
    "efficientnet_b3",
    "convnext_tiny",
    "convnext_base",
    "mobilenetv3_large_100",
    "swin_tiny_patch4_window7_224",
    "vit_base_patch16_224",
    "maxvit_tiny_tf_224",
]

MODEL_FAMILIES = {
    "resnet50": "pure_cnn",
    "efficientnet_b3": "pure_cnn",
    "convnext_tiny": "pure_cnn_modern",
    "convnext_base": "pure_cnn_modern",
    "mobilenetv3_large_100": "pure_cnn_edge",
    "swin_tiny_patch4_window7_224": "hybrid_transformer",
    "vit_base_patch16_224": "pure_transformer",
    "maxvit_tiny_tf_224": "hybrid_conv_attention",
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def read_classes(root):
    manifest = root / "manifest_dataset_limpio.csv"
    labels = []
    with manifest.open("r", newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            label = row["target_class"]
            if label not in labels:
                labels.append(label)
    preferred = ["fire", "flood", "collapse", "discard"]
    return [label for label in preferred if label in labels] + [label for label in labels if label not in preferred]


def read_manifest(root, classes):
    manifest = root / "manifest_dataset_limpio.csv"
    class_to_id = {label: idx for idx, label in enumerate(classes)}
    rows = []
    with manifest.open("r", newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            path = Path(row["clean_image_path"])
            if not path.is_absolute():
                path = root / path
            label = row["target_class"]
            if label not in class_to_id or not path.exists():
                continue
            rows.append(
                {
                    "image_path": str(path),
                    "label": label,
                    "class_id": class_to_id[label],
                    "split": row.get("split", "train"),
                    "relative_path": row.get("relative_path", ""),
                    "downloaded_label": row.get("downloaded_label", ""),
                }
            )
    return rows


class CleanDataset(Dataset):
    def __init__(self, rows, transform):
        self.rows = rows
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        try:
            with Image.open(row["image_path"]) as img:
                image = img.convert("RGB")
        except Exception:
            image = Image.new("RGB", (224, 224), (0, 0, 0))
        return self.transform(image), int(row["class_id"]), index


def build_transforms(img_size):
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(img_size, scale=(0.75, 1.0), ratio=(0.85, 1.15)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    return train_tf, eval_tf


def build_model(model_name, num_classes, pretrained):
    return timm.create_model(model_name, pretrained=pretrained, num_classes=num_classes)


def class_weights(rows, num_classes, device):
    counts = Counter(row["class_id"] for row in rows)
    total = sum(counts.values())
    weights = []
    for idx in range(num_classes):
        count = counts.get(idx, 0)
        weights.append(total / (num_classes * count) if count else 0.0)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def confusion_matrix(y_true, y_pred, num_classes):
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for true_id, pred_id in zip(y_true, y_pred):
        matrix[int(true_id), int(pred_id)] += 1
    return matrix


def metrics_from_predictions(y_true, y_pred, num_classes):
    matrix = confusion_matrix(y_true, y_pred, num_classes)
    total = matrix.sum()
    acc = float(np.trace(matrix) / total) if total else 0.0
    per_class = []
    f1_values = []
    for idx in range(num_classes):
        tp = int(matrix[idx, idx])
        fp = int(matrix[:, idx].sum() - tp)
        fn = int(matrix[idx, :].sum() - tp)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class.append({"precision": precision, "recall": recall, "f1": f1, "support": int(matrix[idx, :].sum())})
        f1_values.append(f1)
    return {
        "acc": acc,
        "macro_f1": float(np.mean(f1_values)) if f1_values else 0.0,
        "per_class": per_class,
        "confusion": matrix,
    }


def save_confusion_csv(path, matrix, classes):
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["true\\pred"] + classes)
        for label, row in zip(classes, matrix.tolist()):
            writer.writerow([label] + row)


def save_confusion_png(path, matrix, classes, title):
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ImportError:
        return

    plt.figure(figsize=(7, 6))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes)
    plt.xlabel("Prediccion")
    plt.ylabel("Etiqueta real")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def append_csv(path, fieldnames, row):
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow(row)
        fh.flush()


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None, amp=False, desc=""):
    train = optimizer is not None
    model.train(train)
    total_loss = 0.0
    total_items = 0
    y_true = []
    y_pred = []

    iterator = tqdm(loader, desc=desc, leave=False)
    for images, labels, _indices in iterator:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        if train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(train):
            with torch.amp.autocast("cuda", enabled=amp and device.type == "cuda"):
                outputs = model(images)
                loss = criterion(outputs, labels)

            if train:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

        batch_size = labels.size(0)
        total_loss += float(loss.item()) * batch_size
        total_items += batch_size
        preds = outputs.argmax(dim=1)
        y_true.extend(labels.detach().cpu().tolist())
        y_pred.extend(preds.detach().cpu().tolist())

        if total_items:
            iterator.set_postfix(loss=total_loss / total_items)

    metrics = metrics_from_predictions(y_true, y_pred, num_classes=model.num_classes)
    metrics["loss"] = total_loss / max(1, total_items)
    return metrics, y_true, y_pred


def evaluate_with_predictions(model, loader, criterion, device, rows, classes, amp=False):
    metrics, y_true, y_pred = run_epoch(model, loader, criterion, device, amp=amp, desc="test")
    predictions = []
    for idx, (true_id, pred_id) in enumerate(zip(y_true, y_pred)):
        row = rows[idx]
        predictions.append(
            {
                "image_path": row["image_path"],
                "true_label": classes[int(true_id)],
                "pred_label": classes[int(pred_id)],
                "correct": int(true_id == pred_id),
                "relative_path": row.get("relative_path", ""),
                "downloaded_label": row.get("downloaded_label", ""),
            }
        )
    return metrics, predictions


def save_predictions(path, predictions):
    fieldnames = ["image_path", "true_label", "pred_label", "correct", "relative_path", "downloaded_label"]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(predictions)


def train_one_model(args, model_name, rows_by_split, classes, output_root, combined_csv, device):
    model_dir = output_root / "models" / model_name.replace("/", "_")
    model_dir.mkdir(parents=True, exist_ok=True)

    train_tf, eval_tf = build_transforms(args.img_size)
    train_ds = CleanDataset(rows_by_split["train"], train_tf)
    val_ds = CleanDataset(rows_by_split["val"], eval_tf)
    test_ds = CleanDataset(rows_by_split["test"], eval_tf)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )

    if model_name not in timm.list_models():
        print(f"[WARN] Modelo no disponible en timm: {model_name}", flush=True)
        return

    model = build_model(model_name, len(classes), pretrained=not args.no_pretrained).to(device)
    if args.compile and hasattr(torch, "compile"):
        model = torch.compile(model)

    weights = class_weights(rows_by_split["train"], len(classes), device) if args.class_weights else None
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")

    model.num_classes = len(classes)
    best_val_f1 = -1.0
    best_epoch = 0
    epoch_csv = model_dir / "epoch_metrics.csv"
    fieldnames = [
        "run_id",
        "model",
        "family",
        "epoch",
        "lr",
        "train_loss",
        "train_acc",
        "train_macro_f1",
        "val_loss",
        "val_acc",
        "val_macro_f1",
        "best_val_macro_f1",
        "epoch_seconds",
        "img_size",
        "batch_size",
    ]

    metadata = {
        "model": model_name,
        "family": MODEL_FAMILIES.get(model_name, "unknown"),
        "classes": classes,
        "args": vars(args),
        "train_images": len(rows_by_split["train"]),
        "val_images": len(rows_by_split["val"]),
        "test_images": len(rows_by_split["test"]),
    }
    (model_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    for epoch in range(1, args.epochs + 1):
        start = time.time()
        epoch_lr = optimizer.param_groups[0]["lr"]
        train_metrics, _train_true, _train_pred = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer=optimizer,
            scaler=scaler,
            amp=args.amp,
            desc=f"{model_name} train {epoch}/{args.epochs}",
        )
        val_metrics, _val_true, _val_pred = run_epoch(
            model,
            val_loader,
            criterion,
            device,
            amp=args.amp,
            desc=f"{model_name} val {epoch}/{args.epochs}",
        )
        scheduler.step()

        val_conf_csv = model_dir / f"confusion_val_epoch_{epoch:03d}.csv"
        val_conf_png = model_dir / f"confusion_val_epoch_{epoch:03d}.png"
        save_confusion_csv(val_conf_csv, val_metrics["confusion"], classes)
        save_confusion_png(val_conf_png, val_metrics["confusion"], classes, f"{model_name} val epoch {epoch}")

        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            torch.save(
                {
                    "model_name": model_name,
                    "model_state": model.state_dict(),
                    "classes": classes,
                    "epoch": epoch,
                    "val_macro_f1": best_val_f1,
                    "args": vars(args),
                },
                model_dir / "best.pt",
            )

        torch.save(
            {
                "model_name": model_name,
                "model_state": model.state_dict(),
                "classes": classes,
                "epoch": epoch,
                "val_macro_f1": val_metrics["macro_f1"],
                "args": vars(args),
            },
            model_dir / "last.pt",
        )

        row = {
            "run_id": args.run_id,
            "model": model_name,
            "family": MODEL_FAMILIES.get(model_name, "unknown"),
            "epoch": epoch,
            "lr": epoch_lr,
            "train_loss": f"{train_metrics['loss']:.6f}",
            "train_acc": f"{train_metrics['acc']:.6f}",
            "train_macro_f1": f"{train_metrics['macro_f1']:.6f}",
            "val_loss": f"{val_metrics['loss']:.6f}",
            "val_acc": f"{val_metrics['acc']:.6f}",
            "val_macro_f1": f"{val_metrics['macro_f1']:.6f}",
            "best_val_macro_f1": f"{best_val_f1:.6f}",
            "epoch_seconds": f"{time.time() - start:.2f}",
            "img_size": args.img_size,
            "batch_size": args.batch_size,
        }
        append_csv(epoch_csv, fieldnames, row)
        append_csv(combined_csv, fieldnames, row)
        print(
            f"[{model_name}] epoch {epoch}/{args.epochs} "
            f"train_acc={train_metrics['acc']:.4f} val_acc={val_metrics['acc']:.4f} "
            f"val_macro_f1={val_metrics['macro_f1']:.4f} best={best_val_f1:.4f}",
            flush=True,
        )

    best_checkpoint = torch.load(model_dir / "best.pt", map_location=device)
    model.load_state_dict(best_checkpoint["model_state"])
    test_metrics, test_predictions = evaluate_with_predictions(
        model, test_loader, criterion, device, rows_by_split["test"], classes, amp=args.amp
    )
    save_confusion_csv(model_dir / "confusion_test_best.csv", test_metrics["confusion"], classes)
    save_confusion_png(model_dir / "confusion_test_best.png", test_metrics["confusion"], classes, f"{model_name} test best")
    save_predictions(model_dir / "test_predictions.csv", test_predictions)

    test_fieldnames = [
        "run_id",
        "model",
        "family",
        "best_epoch",
        "test_loss",
        "test_acc",
        "test_macro_f1",
        "img_size",
        "batch_size",
    ]
    test_row = {
        "run_id": args.run_id,
        "model": model_name,
        "family": MODEL_FAMILIES.get(model_name, "unknown"),
        "best_epoch": best_epoch,
        "test_loss": f"{test_metrics['loss']:.6f}",
        "test_acc": f"{test_metrics['acc']:.6f}",
        "test_macro_f1": f"{test_metrics['macro_f1']:.6f}",
        "img_size": args.img_size,
        "batch_size": args.batch_size,
    }
    append_csv(model_dir / "test_metrics.csv", test_fieldnames, test_row)
    append_csv(output_root / "combined_test_metrics.csv", test_fieldnames, test_row)


def main():
    parser = argparse.ArgumentParser(description="Lanza bateria de modelos sobre dataset_limpio.")
    parser.add_argument("--data-root", default=".", help="Raiz de dataset_limpio.")
    parser.add_argument("--output-dir", default="outputs", help="Directorio base de resultados.")
    parser.add_argument("--models", default=",".join(DEFAULT_MODELS), help="Modelos timm separados por coma.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--class-weights", action="store_true", help="Usa pesos balanceados por clase.")
    parser.add_argument("--no-pretrained", action="store_true", help="No usa pesos ImageNet.")
    parser.add_argument("--amp", dest="amp", action="store_true", default=True, help="Activa mixed precision.")
    parser.add_argument("--no-amp", dest="amp", action="store_false", help="Desactiva mixed precision.")
    parser.add_argument("--compile", action="store_true", help="Activa torch.compile si esta disponible.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-id", default="", help="Identificador de ejecucion.")
    parser.add_argument(
        "--limit-per-split",
        type=int,
        default=0,
        help="Limita muestras por split para smoke tests; 0 usa todo el split.",
    )
    args = parser.parse_args()

    args.run_id = args.run_id or time.strftime("model_battery_%Y%m%d_%H%M%S")
    set_seed(args.seed)

    data_root = Path(args.data_root).resolve()
    output_root = (data_root / args.output_dir / args.run_id).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "models").mkdir(exist_ok=True)

    classes = read_classes(data_root)
    rows = read_manifest(data_root, classes)
    rows_by_split = {
        "train": [row for row in rows if row["split"] == "train"],
        "val": [row for row in rows if row["split"] == "val"],
        "test": [row for row in rows if row["split"] == "test"],
    }
    if args.limit_per_split > 0:
        rng = random.Random(args.seed)
        for split, split_rows in rows_by_split.items():
            shuffled = list(split_rows)
            rng.shuffle(shuffled)
            rows_by_split[split] = shuffled[: args.limit_per_split]
    if not all(rows_by_split.values()):
        raise RuntimeError("El manifest debe contener splits train, val y test.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    combined_csv = output_root / "combined_epoch_metrics.csv"
    models = [name.strip() for name in args.models.split(",") if name.strip()]

    summary = {
        "run_id": args.run_id,
        "data_root": str(data_root),
        "output_root": str(output_root),
        "classes": classes,
        "models": models,
        "device": str(device),
        "torch_version": torch.__version__,
        "timm_version": timm.__version__,
        "splits": {split: len(items) for split, items in rows_by_split.items()},
        "args": vars(args),
    }
    (output_root / "run_config.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2), flush=True)
    for model_name in models:
        train_one_model(args, model_name, rows_by_split, classes, output_root, combined_csv, device)

    print(f"Bateria terminada. Resultados en: {output_root}", flush=True)


if __name__ == "__main__":
    main()
