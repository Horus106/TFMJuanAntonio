"""
Estima coste de entrenamiento para los manifests de clasificacion.

No entrena modelos. Calcula batches por epoca, volumen de datos y tiempos
estimados bajo varios escenarios de throughput (imagenes/segundo).
"""
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path


DEFAULT_THROUGHPUTS = {
    "cpu_local_conservative": 8,
    "cpu_local_moderate": 20,
    "rtx2070_conservative": 180,
    "rtx2070_expected": 300,
    "rtx2070_optimistic": 450,
    "gpu_entry": 120,
    "gpu_mid": 300,
    "gpu_server": 700,
}


def resolve_path(path_value):
    path = Path(path_value)
    if not path.is_absolute():
        path = Path.cwd() / path
    return path.resolve()


def read_manifest_counts(path):
    split_counter = Counter()
    class_counter = Counter()
    class_split_counter = Counter()
    total = 0
    with path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            total += 1
            split = row["split"]
            target = row["target_class"]
            split_counter[split] += 1
            class_counter[target] += 1
            class_split_counter[(target, split)] += 1
    return {
        "total": total,
        "splits": dict(split_counter),
        "class_count": len(class_counter),
        "min_class_images": min(class_counter.values()) if class_counter else 0,
        "max_class_images": max(class_counter.values()) if class_counter else 0,
    }


def estimate_for_manifest(name, counts, batch_size, epochs, throughputs):
    train_images = counts["splits"].get("train", 0)
    val_images = counts["splits"].get("val", 0)
    test_images = counts["splits"].get("test", 0)
    train_batches = math.ceil(train_images / batch_size) if batch_size else 0
    val_batches = math.ceil(val_images / batch_size) if batch_size else 0
    test_batches = math.ceil(test_images / batch_size) if batch_size else 0
    images_per_epoch = train_images + val_images

    scenarios = {}
    for scenario, img_s in throughputs.items():
        seconds_per_epoch = images_per_epoch / img_s if img_s else 0
        total_seconds = seconds_per_epoch * epochs
        scenarios[scenario] = {
            "images_per_second": img_s,
            "seconds_per_epoch": round(seconds_per_epoch, 1),
            "minutes_per_epoch": round(seconds_per_epoch / 60, 2),
            "hours_total": round(total_seconds / 3600, 2),
        }

    return {
        "name": name,
        "total_images": counts["total"],
        "train_images": train_images,
        "val_images": val_images,
        "test_images": test_images,
        "class_count": counts["class_count"],
        "min_class_images": counts["min_class_images"],
        "max_class_images": counts["max_class_images"],
        "batch_size": batch_size,
        "epochs": epochs,
        "train_batches_per_epoch": train_batches,
        "val_batches_per_epoch": val_batches,
        "test_batches": test_batches,
        "scenarios": scenarios,
    }


def write_markdown(path, estimates):
    with path.open("w", encoding="utf-8") as fh:
        fh.write("# Training Cost Estimates\n\n")
        for estimate in estimates:
            fh.write(f"## {estimate['name']}\n\n")
            fh.write(f"- Total images: {estimate['total_images']}\n")
            fh.write(f"- Train images: {estimate['train_images']}\n")
            fh.write(f"- Val images: {estimate['val_images']}\n")
            fh.write(f"- Test images: {estimate['test_images']}\n")
            fh.write(f"- Classes: {estimate['class_count']}\n")
            fh.write(f"- Batch size: {estimate['batch_size']}\n")
            fh.write(f"- Epochs: {estimate['epochs']}\n")
            fh.write(f"- Train batches/epoch: {estimate['train_batches_per_epoch']}\n")
            fh.write(f"- Val batches/epoch: {estimate['val_batches_per_epoch']}\n\n")
            fh.write("| scenario | img/s | min/epoch | hours total |\n")
            fh.write("| --- | ---: | ---: | ---: |\n")
            for scenario, values in estimate["scenarios"].items():
                fh.write(
                    f"| {scenario} | {values['images_per_second']} | "
                    f"{values['minutes_per_epoch']} | {values['hours_total']} |\n"
                )
            fh.write("\n")


def main():
    parser = argparse.ArgumentParser(description="Estima coste de entrenamiento sin entrenar.")
    parser.add_argument(
        "--balanced-manifest",
        default="datasets/incidents_cls_v1_balanced/manifest.csv",
        help="Manifest balanceado",
    )
    parser.add_argument(
        "--full-manifest",
        default="datasets/incidents_cls_v1/manifest.csv",
        help="Manifest completo",
    )
    parser.add_argument("--output-dir", default="dataset_analysis/reports/training_estimates")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()

    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifests = [
        ("incidents_cls_v1_balanced", resolve_path(args.balanced_manifest)),
        ("incidents_cls_v1_full", resolve_path(args.full_manifest)),
    ]

    estimates = []
    for name, path in manifests:
        counts = read_manifest_counts(path)
        estimates.append(estimate_for_manifest(name, counts, args.batch_size, args.epochs, DEFAULT_THROUGHPUTS))

    (output_dir / "training_cost_estimates.json").write_text(
        json.dumps(estimates, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    write_markdown(output_dir / "training_cost_estimates.md", estimates)

    print(f"Estimates written to: {output_dir}")
    for estimate in estimates:
        print(
            f"{estimate['name']}: train={estimate['train_images']} "
            f"val={estimate['val_images']} classes={estimate['class_count']} "
            f"batches/epoch={estimate['train_batches_per_epoch']}"
        )


if __name__ == "__main__":
    main()
