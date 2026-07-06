"""
Copia el dataset manual limpio a una carpeta independiente.

Parte del manifest manual con batches 01+02, toma solo imagenes originales
unicas (no filas de augmentation=horizontal_flip) y las copia a una carpeta
organizada por clase:

    dataset_limpio/
        fire/
        flood/
        collapse/
        discard/

Tambien genera un manifest CSV con la trazabilidad de cada copia.
"""
import argparse
import csv
import shutil
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = PROJECT_ROOT / "datasets" / "incidents_manual_batches01_02_720_hflip_v1" / "manifest.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "dataset_limpio"


def safe_name(value):
    value = value.replace("\\", "_").replace("/", "_").replace(":", "_")
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in value)


def load_unique_original_rows(manifest_path):
    rows_by_path = {}
    with manifest_path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            if row.get("is_augmented") == "1":
                continue
            image_path = row.get("image_path", "")
            if not image_path or image_path in rows_by_path:
                continue
            rows_by_path[image_path] = row
    return list(rows_by_path.values())


def main():
    parser = argparse.ArgumentParser(description="Copia dataset manual limpio a una carpeta independiente.")
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST), help="Manifest manual batches 01+02.")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT), help="Carpeta destino.")
    parser.add_argument("--overwrite", action="store_true", help="Sobrescribe archivos existentes.")
    args = parser.parse_args()

    manifest_path = Path(args.manifest).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = load_unique_original_rows(manifest_path)
    copied_manifest_path = output_dir / "manifest_dataset_limpio.csv"
    missing_path = output_dir / "missing_files.csv"

    copied = 0
    skipped_existing = 0
    missing = 0
    total_bytes = 0

    with copied_manifest_path.open("w", newline="", encoding="utf-8") as out_fh, missing_path.open(
        "w", newline="", encoding="utf-8"
    ) as missing_fh:
        fieldnames = [
            "clean_image_path",
            "source_image_path",
            "class_id",
            "target_class",
            "split",
            "relative_path",
            "downloaded_label",
            "source_folder",
            "original_batch_tag",
            "original_batch_index",
            "manual_reviewed_at",
            "manual_source",
        ]
        writer = csv.DictWriter(out_fh, fieldnames=fieldnames)
        writer.writeheader()

        missing_writer = csv.DictWriter(missing_fh, fieldnames=["source_image_path", "target_class", "relative_path"])
        missing_writer.writeheader()

        for idx, row in enumerate(rows):
            source = Path(row["image_path"])
            target_class = row.get("target_class") or row.get("manual_label") or "unknown"
            class_dir = output_dir / safe_name(target_class)
            class_dir.mkdir(parents=True, exist_ok=True)

            if not source.exists():
                missing += 1
                missing_writer.writerow(
                    {
                        "source_image_path": str(source),
                        "target_class": target_class,
                        "relative_path": row.get("relative_path", ""),
                    }
                )
                continue

            ext = source.suffix.lower() or ".jpg"
            dest_name = f"{idx:06d}_{safe_name(row.get('relative_path', source.stem))}{ext}"
            dest = class_dir / dest_name

            if dest.exists() and not args.overwrite:
                skipped_existing += 1
            else:
                shutil.copy2(source, dest)
                copied += 1

            total_bytes += source.stat().st_size
            writer.writerow(
                {
                    "clean_image_path": str(dest),
                    "source_image_path": str(source),
                    "class_id": row.get("class_id", ""),
                    "target_class": target_class,
                    "split": row.get("split", ""),
                    "relative_path": row.get("relative_path", ""),
                    "downloaded_label": row.get("downloaded_label", ""),
                    "source_folder": row.get("source_folder", ""),
                    "original_batch_tag": row.get("original_batch_tag", ""),
                    "original_batch_index": row.get("original_batch_index", ""),
                    "manual_reviewed_at": row.get("manual_reviewed_at", ""),
                    "manual_source": row.get("manual_source", ""),
                }
            )

            if (idx + 1) % 1000 == 0:
                print(f"Procesadas {idx + 1}/{len(rows)} imagenes...", flush=True)

    print(f"Destino: {output_dir}", flush=True)
    print(f"Imagenes originales unicas en manifest: {len(rows)}", flush=True)
    print(f"Copiadas: {copied}", flush=True)
    print(f"Ya existentes saltadas: {skipped_existing}", flush=True)
    print(f"Faltantes: {missing}", flush=True)
    print(f"Tamano referenciado: {total_bytes / 1_000_000_000:.3f} GB", flush=True)
    print(f"Manifest limpio: {copied_manifest_path}", flush=True)
    print(f"Faltantes CSV: {missing_path}", flush=True)


if __name__ == "__main__":
    main()
