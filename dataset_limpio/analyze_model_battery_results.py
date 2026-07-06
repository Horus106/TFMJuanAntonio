"""
Analiza una ejecucion de train_model_battery.py.

Genera CSVs y graficas comparativas para incluir en la memoria:

- ranking por test_macro_f1;
- curvas de validacion por epoca;
- barras de accuracy/macro-F1 en test;
- F1 por clase y modelo;
- matrices de confusion normalizadas en mosaico;
- tiempos de entrenamiento por modelo.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


CLASSES = ["fire", "flood", "collapse", "discard"]


def read_confusion_csv(path):
    df = pd.read_csv(path)
    labels = df.iloc[:, 0].tolist()
    matrix = df.iloc[:, 1:].to_numpy(dtype=np.int64)
    return labels, matrix


def per_class_metrics_from_confusion(matrix, labels):
    rows = []
    for idx, label in enumerate(labels):
        tp = int(matrix[idx, idx])
        fp = int(matrix[:, idx].sum() - tp)
        fn = int(matrix[idx, :].sum() - tp)
        support = int(matrix[idx, :].sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append(
            {
                "class": label,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": support,
            }
        )
    return rows


def save_table_csv(path, rows, fieldnames):
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def dataframe_to_markdown(df):
    columns = list(df.columns)
    lines = []
    lines.append("| " + " | ".join(columns) + " |")
    lines.append("| " + " | ".join(["---"] * len(columns)) + " |")
    for _, row in df.iterrows():
        values = []
        for col in columns:
            value = row[col]
            if isinstance(value, float):
                values.append(f"{value:.4f}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def plot_test_bars(test_df, output_dir):
    order = test_df.sort_values("test_macro_f1", ascending=False)["model"]
    df = test_df.melt(
        id_vars=["model"],
        value_vars=["test_acc", "test_macro_f1"],
        var_name="metric",
        value_name="value",
    )
    plt.figure(figsize=(11, 5.5))
    sns.barplot(data=df, x="model", y="value", hue="metric", order=order)
    plt.ylim(0, 1)
    plt.xticks(rotation=35, ha="right")
    plt.ylabel("valor")
    plt.xlabel("modelo")
    plt.title("Rendimiento en test por modelo")
    plt.tight_layout()
    plt.savefig(output_dir / "plot_test_acc_macro_f1.png", dpi=180)
    plt.close()


def plot_val_curves(epoch_df, output_dir):
    plt.figure(figsize=(11, 6))
    sns.lineplot(data=epoch_df, x="epoch", y="val_macro_f1", hue="model", marker="o")
    plt.ylim(0, 1)
    plt.ylabel("val macro-F1")
    plt.xlabel("epoca")
    plt.title("Evolucion de macro-F1 en validacion")
    plt.tight_layout()
    plt.savefig(output_dir / "plot_val_macro_f1_curves.png", dpi=180)
    plt.close()

    plt.figure(figsize=(11, 6))
    sns.lineplot(data=epoch_df, x="epoch", y="val_acc", hue="model", marker="o")
    plt.ylim(0, 1)
    plt.ylabel("val accuracy")
    plt.xlabel("epoca")
    plt.title("Evolucion de accuracy en validacion")
    plt.tight_layout()
    plt.savefig(output_dir / "plot_val_acc_curves.png", dpi=180)
    plt.close()


def plot_train_val_gap(epoch_df, output_dir):
    gap_df = epoch_df.copy()
    gap_df["acc_gap_train_minus_val"] = gap_df["train_acc"] - gap_df["val_acc"]
    plt.figure(figsize=(11, 6))
    sns.lineplot(data=gap_df, x="epoch", y="acc_gap_train_minus_val", hue="model", marker="o")
    plt.axhline(0, color="black", linewidth=0.8)
    plt.ylabel("train_acc - val_acc")
    plt.xlabel("epoca")
    plt.title("Brecha train-validacion por epoca")
    plt.tight_layout()
    plt.savefig(output_dir / "plot_train_val_accuracy_gap.png", dpi=180)
    plt.close()


def plot_time(epoch_df, output_dir):
    time_df = epoch_df.groupby("model", as_index=False)["epoch_seconds"].sum()
    time_df = time_df.sort_values("epoch_seconds", ascending=False)
    plt.figure(figsize=(10, 5))
    sns.barplot(data=time_df, x="model", y="epoch_seconds")
    plt.xticks(rotation=35, ha="right")
    plt.ylabel("segundos totales")
    plt.xlabel("modelo")
    plt.title("Tiempo total registrado por modelo")
    plt.tight_layout()
    plt.savefig(output_dir / "plot_training_time_by_model.png", dpi=180)
    plt.close()
    return time_df


def plot_per_class_f1(per_class_df, output_dir):
    heat = per_class_df.pivot(index="model", columns="class", values="f1")
    heat = heat.loc[per_class_df.groupby("model")["macro_f1"].first().sort_values(ascending=False).index]
    plt.figure(figsize=(8, 6))
    sns.heatmap(heat, annot=True, fmt=".3f", cmap="YlGnBu", vmin=0, vmax=1)
    plt.title("F1 por clase en test")
    plt.xlabel("clase")
    plt.ylabel("modelo")
    plt.tight_layout()
    plt.savefig(output_dir / "plot_test_per_class_f1_heatmap.png", dpi=180)
    plt.close()


def plot_confusion_grid(run_dir, test_df, output_dir):
    models = test_df.sort_values("test_macro_f1", ascending=False)["model"].tolist()
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()
    for ax, model in zip(axes, models):
        conf_path = run_dir / "models" / model / "confusion_test_best.csv"
        labels, matrix = read_confusion_csv(conf_path)
        row_sums = matrix.sum(axis=1, keepdims=True)
        norm = np.divide(matrix, row_sums, out=np.zeros_like(matrix, dtype=float), where=row_sums != 0)
        sns.heatmap(norm, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1, xticklabels=labels, yticklabels=labels, ax=ax)
        ax.set_title(model)
        ax.set_xlabel("pred")
        ax.set_ylabel("true")
    for ax in axes[len(models) :]:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(output_dir / "plot_confusion_test_grid_normalized.png", dpi=180)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Analiza resultados de bateria de modelos.")
    parser.add_argument("--run-dir", required=True, help="Directorio real de la ejecucion.")
    parser.add_argument("--output-dir", default="", help="Directorio de analisis; por defecto run-dir/analysis.")
    args = parser.parse_args()

    run_dir = Path(args.run_dir).resolve()
    output_dir = Path(args.output_dir).resolve() if args.output_dir else run_dir / "analysis"
    output_dir.mkdir(parents=True, exist_ok=True)

    epoch_df = pd.read_csv(run_dir / "combined_epoch_metrics.csv")
    test_df = pd.read_csv(run_dir / "combined_test_metrics.csv")

    numeric_cols = [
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
        "test_loss",
        "test_acc",
        "test_macro_f1",
        "best_epoch",
    ]
    for col in numeric_cols:
        if col in epoch_df.columns:
            epoch_df[col] = pd.to_numeric(epoch_df[col], errors="coerce")
        if col in test_df.columns:
            test_df[col] = pd.to_numeric(test_df[col], errors="coerce")

    ranking = test_df.sort_values(["test_macro_f1", "test_acc"], ascending=False).copy()
    ranking["rank_macro_f1"] = range(1, len(ranking) + 1)
    ranking.to_csv(output_dir / "ranking_test_metrics.csv", index=False)

    best_val = (
        epoch_df.sort_values(["model", "val_macro_f1"], ascending=[True, False])
        .groupby("model", as_index=False)
        .first()
        .sort_values("val_macro_f1", ascending=False)
    )
    best_val.to_csv(output_dir / "best_val_epoch_by_model.csv", index=False)

    per_class_rows = []
    for _, row in test_df.iterrows():
        model = row["model"]
        labels, matrix = read_confusion_csv(run_dir / "models" / model / "confusion_test_best.csv")
        metrics = per_class_metrics_from_confusion(matrix, labels)
        for metric in metrics:
            metric.update(
                {
                    "model": model,
                    "family": row.get("family", ""),
                    "test_acc": row["test_acc"],
                    "macro_f1": row["test_macro_f1"],
                }
            )
            per_class_rows.append(metric)
    per_class_df = pd.DataFrame(per_class_rows)
    per_class_df.to_csv(output_dir / "test_per_class_metrics.csv", index=False)

    time_df = plot_time(epoch_df, output_dir)
    time_df.to_csv(output_dir / "training_time_by_model.csv", index=False)
    plot_test_bars(test_df, output_dir)
    plot_val_curves(epoch_df, output_dir)
    plot_train_val_gap(epoch_df, output_dir)
    plot_per_class_f1(per_class_df, output_dir)
    plot_confusion_grid(run_dir, test_df, output_dir)

    summary = {
        "run_dir": str(run_dir),
        "output_dir": str(output_dir),
        "models": test_df["model"].tolist(),
        "best_by_test_macro_f1": ranking.iloc[0].to_dict(),
        "best_by_test_acc": test_df.sort_values("test_acc", ascending=False).iloc[0].to_dict(),
        "num_epoch_rows": int(len(epoch_df)),
        "num_test_rows": int(len(test_df)),
        "generated_files": sorted(path.name for path in output_dir.iterdir()),
    }
    (output_dir / "analysis_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md = [
        "# Analisis de bateria de modelos",
        "",
        f"Run: `{run_dir.name}`",
        "",
        "## Mejor modelo por test macro-F1",
        "",
        f"- Modelo: `{ranking.iloc[0]['model']}`",
        f"- Test accuracy: {ranking.iloc[0]['test_acc']:.4f}",
        f"- Test macro-F1: {ranking.iloc[0]['test_macro_f1']:.4f}",
        f"- Mejor epoca: {int(ranking.iloc[0]['best_epoch'])}",
        "",
        "## Ranking test",
        "",
        dataframe_to_markdown(
            ranking[["rank_macro_f1", "model", "family", "best_epoch", "test_acc", "test_macro_f1"]]
        ),
        "",
        "## Archivos generados",
        "",
    ]
    md.extend(f"- `{path.name}`" for path in sorted(output_dir.iterdir()))
    (output_dir / "ANALISIS_MODELOS.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print(f"Analisis generado en: {output_dir}", flush=True)
    print(f"Mejor modelo: {ranking.iloc[0]['model']} macro-F1={ranking.iloc[0]['test_macro_f1']:.4f}", flush=True)


if __name__ == "__main__":
    main()
