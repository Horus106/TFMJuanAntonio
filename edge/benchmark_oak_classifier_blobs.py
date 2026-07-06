"""
Benchmark de blobs clasificadores en OAK/MyriadX.

Mide latencia y throughput de una coleccion de blobs usando una entrada
sintetica determinista. La prueba usa XLinkIn -> NeuralNetwork -> XLinkOut para
aislar el rendimiento del modelo respecto a captura de camara, visualizacion y
lectura de imagenes.

Ejemplo:
    python edge/benchmark_oak_classifier_blobs.py --runs 30 --warmup 3
"""
import argparse
import csv
import json
import math
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import depthai as dai
import matplotlib.pyplot as plt
import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


DEFAULT_BLOB_GLOB = "models/classifier_oak/incidents_resnet18_oak_*_sh6.blob"
DEFAULT_OUTPUT_DIR = "results/oak_benchmark_resnet18_resolution_sweep"


def resolve_project_path(path_value):
    path = Path(path_value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def parse_blob_metadata(blob_path):
    match = re.search(r"_oak_(\d+)_sh(\d+)\.blob$", blob_path.name)
    if not match:
        return None, None
    return int(match.group(1)), int(match.group(2))


def build_pipeline(blob_path):
    pipeline = dai.Pipeline()

    xin = pipeline.createXLinkIn()
    xin.setStreamName("input")

    nn = pipeline.createNeuralNetwork()
    nn.setBlobPath(str(blob_path))
    nn.input.setBlocking(True)
    xin.out.link(nn.input)

    xout = pipeline.createXLinkOut()
    xout.setStreamName("nn")
    nn.out.link(xout.input)

    return pipeline


def make_input_frame(input_size, sequence_num, seed):
    rng = np.random.default_rng(seed)
    rgb = rng.integers(0, 256, size=(input_size, input_size, 3), dtype=np.uint8)
    planar = rgb.transpose(2, 0, 1).copy()

    frame = dai.ImgFrame()
    frame.setType(dai.ImgFrame.Type.RGB888p)
    frame.setWidth(input_size)
    frame.setHeight(input_size)
    frame.setSequenceNum(sequence_num)
    frame.setData(planar.flatten())
    return frame


def get_logits(packet):
    layer_names = packet.getAllLayerNames()
    if layer_names:
        values = packet.getLayerFp16(layer_names[0])
    else:
        values = packet.getFirstLayerFp16()
    return np.asarray(values, dtype=np.float32).reshape(-1)


def percentile(values, q):
    if not values:
        return math.nan
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def benchmark_blob(blob_path, input_size, runs, warmup, seed):
    pipeline = build_pipeline(blob_path)
    latencies_ms = []
    sample_logits = None

    with dai.Device(pipeline) as device:
        q_in = device.getInputQueue("input", maxSize=1, blocking=True)
        q_nn = device.getOutputQueue("nn", maxSize=1, blocking=True)

        for idx in range(warmup):
            q_in.send(make_input_frame(input_size, idx, seed + idx))
            packet = q_nn.get()
            sample_logits = get_logits(packet)

        measured_start = time.perf_counter()
        for idx in range(runs):
            frame = make_input_frame(input_size, warmup + idx, seed + warmup + idx)
            start = time.perf_counter()
            q_in.send(frame)
            packet = q_nn.get()
            end = time.perf_counter()
            sample_logits = get_logits(packet)
            latencies_ms.append((end - start) * 1000.0)
        measured_end = time.perf_counter()

    mean_latency = float(np.mean(latencies_ms)) if latencies_ms else math.nan
    fps = 1000.0 / mean_latency if mean_latency > 0 else math.nan
    pred_id = int(np.argmax(sample_logits)) if sample_logits is not None and sample_logits.size else -1

    return {
        "latencies_ms": latencies_ms,
        "total_measured_s": measured_end - measured_start,
        "mean_latency_ms": mean_latency,
        "median_latency_ms": percentile(latencies_ms, 50),
        "p95_latency_ms": percentile(latencies_ms, 95),
        "std_latency_ms": float(np.std(latencies_ms)) if latencies_ms else math.nan,
        "min_latency_ms": float(np.min(latencies_ms)) if latencies_ms else math.nan,
        "max_latency_ms": float(np.max(latencies_ms)) if latencies_ms else math.nan,
        "fps_serial": fps,
        "pred_id_synthetic": pred_id,
        "logits_synthetic": sample_logits.tolist() if sample_logits is not None else [],
    }


def write_csv(path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_summary(summary_rows, raw_rows, output_dir):
    ok_rows = [row for row in summary_rows if row["status"] == "ok"]
    if not ok_rows:
        return []

    by_shaves = {}
    for row in ok_rows:
        by_shaves.setdefault(int(row["shaves"]), []).append(row)
    for rows in by_shaves.values():
        rows.sort(key=lambda item: int(item["input_size"]))

    generated = []

    plt.figure(figsize=(8, 4.5))
    for shaves, rows in sorted(by_shaves.items()):
        sizes = [int(row["input_size"]) for row in rows]
        fps = [float(row["fps_serial"]) for row in rows]
        plt.plot(sizes, fps, marker="o", linewidth=2, label=f"{shaves} SHAVEs")
    plt.xlabel("Resolucion de entrada (px)")
    plt.ylabel("FPS serie")
    plt.title("Rendimiento OAK por resolucion de entrada")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    path = output_dir / "plot_oak_fps_by_input_size.png"
    plt.savefig(path, dpi=160)
    plt.close()
    generated.append(path)

    plt.figure(figsize=(8, 4.5))
    for shaves, rows in sorted(by_shaves.items()):
        sizes = [int(row["input_size"]) for row in rows]
        latency = [float(row["mean_latency_ms"]) for row in rows]
        p95 = [float(row["p95_latency_ms"]) for row in rows]
        plt.plot(sizes, latency, marker="o", linewidth=2, label=f"media {shaves} SHAVEs")
        plt.plot(sizes, p95, marker="s", linestyle="--", linewidth=1.6, label=f"p95 {shaves} SHAVEs")
    plt.xlabel("Resolucion de entrada (px)")
    plt.ylabel("Latencia (ms)")
    plt.title("Latencia OAK por resolucion de entrada")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    path = output_dir / "plot_oak_latency_by_input_size.png"
    plt.savefig(path, dpi=160)
    plt.close()
    generated.append(path)

    plt.figure(figsize=(8, 4.5))
    for shaves, rows in sorted(by_shaves.items()):
        pixels = [(int(row["input_size"]) * int(row["input_size"])) / 1_000_000.0 for row in rows]
        fps = [float(row["fps_serial"]) for row in rows]
        plt.plot(pixels, fps, marker="o", linewidth=2, label=f"{shaves} SHAVEs")
    plt.xlabel("Megapixeles de entrada")
    plt.ylabel("FPS serie")
    plt.title("FPS frente al tamano de entrada")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    path = output_dir / "plot_oak_fps_vs_pixels.png"
    plt.savefig(path, dpi=160)
    plt.close()
    generated.append(path)

    plt.figure(figsize=(8, 4.5))
    labels = [f"{row['input_size']}\n{row['shaves']}sh" for row in ok_rows]
    blob_mb = [float(row["blob_size_mb"]) for row in ok_rows]
    plt.bar(labels, blob_mb)
    plt.xlabel("Resolucion y SHAVEs")
    plt.ylabel("Tamano del blob (MB)")
    plt.title("Tamano de blobs compilados para OAK")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    path = output_dir / "plot_oak_blob_size_by_input_size.png"
    plt.savefig(path, dpi=160)
    plt.close()
    generated.append(path)

    raw_by_size = {}
    for row in raw_rows:
        summary = next(
            item
            for item in ok_rows
            if item["blob_name"] == row["blob_name"] and str(item["input_size"]) == str(row["input_size"])
        )
        label = f"{row['input_size']}\n{summary['shaves']}sh"
        raw_by_size.setdefault(label, []).append(float(row["latency_ms"]))
    box_labels = list(raw_by_size.keys())
    box_data = [raw_by_size[label] for label in box_labels]
    if box_data:
        plt.figure(figsize=(8, 4.5))
        plt.boxplot(box_data, labels=box_labels, showfliers=False)
        plt.xlabel("Resolucion de entrada (px)")
        plt.ylabel("Latencia por inferencia (ms)")
        plt.title("Distribucion de latencias OAK")
        plt.grid(True, axis="y", alpha=0.3)
        plt.tight_layout()
        path = output_dir / "plot_oak_latency_distribution.png"
        plt.savefig(path, dpi=160)
        plt.close()
        generated.append(path)

    return generated


def write_markdown_report(output_dir, summary_rows, plots, args):
    ok_rows = [row for row in summary_rows if row["status"] == "ok"]
    best_fps = max(ok_rows, key=lambda row: float(row["fps_serial"])) if ok_rows else None
    lines = [
        "# Benchmark OAK ResNet18 por resolucion",
        "",
        f"Fecha: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## Configuracion",
        "",
        f"- Blobs: `{args.blob_glob}`",
        f"- Warmup: {args.warmup}",
        f"- Inferencias medidas por blob: {args.runs}",
        f"- Entrada: imagen sintetica RGB determinista, enviada por XLinkIn.",
        f"- Pipeline: XLinkIn -> NeuralNetwork -> XLinkOut.",
        "",
        "## Resultados",
        "",
        "| Input | SHAVEs | Latencia media (ms) | P95 (ms) | FPS serie | Blob (MB) |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in ok_rows:
        lines.append(
            "| {input_size} | {shaves} | {mean_latency_ms:.2f} | {p95_latency_ms:.2f} | "
            "{fps_serial:.2f} | {blob_size_mb:.2f} |".format(
                input_size=row["input_size"],
                shaves=row["shaves"],
                mean_latency_ms=float(row["mean_latency_ms"]),
                p95_latency_ms=float(row["p95_latency_ms"]),
                fps_serial=float(row["fps_serial"]),
                blob_size_mb=float(row["blob_size_mb"]),
            )
        )

    if best_fps:
        lines.extend(
            [
                "",
                "## Lectura",
                "",
                "La resolucion con mayor rendimiento bruto fue "
                f"`{best_fps['input_size']}x{best_fps['input_size']}` con "
                f"{float(best_fps['fps_serial']):.2f} FPS serie.",
                "Estos valores miden el coste del blob de clasificacion aislado, "
                "no el pipeline completo de camara y visualizacion.",
            ]
        )

    if plots:
        lines.extend(["", "## Graficas", ""])
        for plot in plots:
            lines.append(f"- `{plot.name}`")

    output_path = output_dir / "ANALISIS_BENCHMARK_OAK.md"
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Benchmark de blobs clasificadores OAK.")
    parser.add_argument("--blob-glob", default=DEFAULT_BLOB_GLOB, help="Patron de blobs relativo al proyecto.")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, help="Directorio de salida.")
    parser.add_argument("--runs", type=int, default=30, help="Inferencias medidas por blob.")
    parser.add_argument("--warmup", type=int, default=3, help="Inferencias de calentamiento por blob.")
    parser.add_argument("--seed", type=int, default=1234, help="Semilla de imagen sintetica.")
    args = parser.parse_args()

    output_dir = resolve_project_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    blob_pattern = resolve_project_path(args.blob_glob)
    blobs = sorted(blob_pattern.parent.glob(blob_pattern.name), key=lambda p: parse_blob_metadata(p)[0] or 0)
    if not blobs:
        raise FileNotFoundError(f"No se encontraron blobs con patron: {blob_pattern}")

    config = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "blob_glob": args.blob_glob,
        "runs": args.runs,
        "warmup": args.warmup,
        "seed": args.seed,
        "blobs": [str(path.relative_to(PROJECT_ROOT)) for path in blobs],
    }
    (output_dir / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    summary_rows = []
    raw_rows = []

    for blob_path in blobs:
        input_size, shaves = parse_blob_metadata(blob_path)
        if input_size is None:
            print(f"[skip] No se pudo inferir resolucion de {blob_path.name}", flush=True)
            continue

        print(f"[benchmark] {blob_path.name} input={input_size} runs={args.runs}", flush=True)
        row_base = {
            "blob_name": blob_path.name,
            "blob_path": str(blob_path.relative_to(PROJECT_ROOT)),
            "input_size": input_size,
            "pixels": input_size * input_size,
            "megapixels": (input_size * input_size) / 1_000_000.0,
            "shaves": shaves,
            "blob_size_mb": blob_path.stat().st_size / (1024 * 1024),
            "runs": args.runs,
            "warmup": args.warmup,
        }

        try:
            result = benchmark_blob(blob_path, input_size, args.runs, args.warmup, args.seed)
            summary_rows.append(
                {
                    **row_base,
                    "status": "ok",
                    "error": "",
                    "mean_latency_ms": result["mean_latency_ms"],
                    "median_latency_ms": result["median_latency_ms"],
                    "p95_latency_ms": result["p95_latency_ms"],
                    "std_latency_ms": result["std_latency_ms"],
                    "min_latency_ms": result["min_latency_ms"],
                    "max_latency_ms": result["max_latency_ms"],
                    "fps_serial": result["fps_serial"],
                    "total_measured_s": result["total_measured_s"],
                    "pred_id_synthetic": result["pred_id_synthetic"],
                    "logits_synthetic": json.dumps(result["logits_synthetic"]),
                }
            )
            for idx, latency_ms in enumerate(result["latencies_ms"], start=1):
                raw_rows.append(
                    {
                        "blob_name": blob_path.name,
                        "input_size": input_size,
                        "run_index": idx,
                        "latency_ms": latency_ms,
                    }
                )
            print(
                f"[ok] {input_size}px mean={result['mean_latency_ms']:.2f} ms "
                f"fps={result['fps_serial']:.2f}",
                flush=True,
            )
        except Exception as exc:
            summary_rows.append(
                {
                    **row_base,
                    "status": "error",
                    "error": repr(exc),
                    "mean_latency_ms": "",
                    "median_latency_ms": "",
                    "p95_latency_ms": "",
                    "std_latency_ms": "",
                    "min_latency_ms": "",
                    "max_latency_ms": "",
                    "fps_serial": "",
                    "total_measured_s": "",
                    "pred_id_synthetic": "",
                    "logits_synthetic": "",
                }
            )
            print(f"[error] {blob_path.name}: {exc!r}", flush=True)

    summary_fields = [
        "blob_name",
        "blob_path",
        "input_size",
        "pixels",
        "megapixels",
        "shaves",
        "blob_size_mb",
        "runs",
        "warmup",
        "status",
        "error",
        "mean_latency_ms",
        "median_latency_ms",
        "p95_latency_ms",
        "std_latency_ms",
        "min_latency_ms",
        "max_latency_ms",
        "fps_serial",
        "total_measured_s",
        "pred_id_synthetic",
        "logits_synthetic",
    ]
    raw_fields = ["blob_name", "input_size", "run_index", "latency_ms"]
    write_csv(output_dir / "oak_benchmark_summary.csv", summary_fields, summary_rows)
    write_csv(output_dir / "oak_benchmark_raw.csv", raw_fields, raw_rows)

    plots = plot_summary(summary_rows, raw_rows, output_dir)
    write_markdown_report(output_dir, summary_rows, plots, args)

    print(f"Resultados escritos en: {output_dir}", flush=True)
    print(f"CSV resumen: {output_dir / 'oak_benchmark_summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
