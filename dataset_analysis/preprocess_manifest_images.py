"""
Preprocesa imagenes de un manifest a una cache de tamano fijo.

Objetivo:
    - reducir coste de lectura/decodificacion durante entrenamiento
    - mantener manifest reproducible con rutas a imagenes cacheadas
    - no modificar IncidentsDataset
"""
import argparse
import csv
import hashlib
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image, ImageFile


ImageFile.LOAD_TRUNCATED_IMAGES = True


def resolve_path(path_value):
    path = Path(path_value)
    if not path.is_absolute():
        path = Path.cwd() / path
    return path.resolve()


def stable_name(relative_path):
    digest = hashlib.md5(relative_path.encode("utf-8")).hexdigest()
    return f"{digest}.jpg"


def read_manifest(path):
    with path.open("r", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def write_csv(path, rows, fieldnames):
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def preprocess_image(src, dst, img_size, quality):
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as img:
        image = img.convert("RGB")
        image = image.resize((img_size, img_size), Image.Resampling.BILINEAR)
        image.save(dst, format="JPEG", quality=quality, optimize=False)


def process_row(row, output_dir, images_dir, img_size, quality, overwrite):
    split = row["split"]
    class_id = row["class_id"]
    src = Path(row["image_path"])
    dst = images_dir / split / class_id / stable_name(row["relative_path"])

    skipped = False
    if dst.exists() and not overwrite:
        skipped = True
    else:
        preprocess_image(src, dst, img_size, quality)

    cached_row = dict(row)
    cached_row["source_image_path"] = row["image_path"]
    cached_row["image_path"] = str(dst)
    cached_row["cache_relative_path"] = dst.relative_to(output_dir).as_posix()
    return cached_row, skipped


def row_batches(rows, batch_size):
    for start in range(0, len(rows), batch_size):
        yield rows[start : start + batch_size]


def main():
    parser = argparse.ArgumentParser(description="Crea cache de imagenes redimensionadas desde un manifest.")
    parser.add_argument("--manifest", default="datasets/incidents_cls_v1_balanced/manifest.csv")
    parser.add_argument("--classes", default="datasets/incidents_cls_v1_balanced/classes.txt")
    parser.add_argument("--output-dir", default="datasets/incidents_cls_v1_balanced_cache_160")
    parser.add_argument("--img-size", type=int, default=160)
    parser.add_argument("--quality", type=int, default=90)
    parser.add_argument("--max-images", type=int, default=0, help="Limite para pruebas; 0 = todo")
    parser.add_argument("--overwrite", action="store_true", help="Reprocesar aunque exista la imagen cacheada")
    parser.add_argument("--log-interval", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--pending-factor", type=int, default=16)
    args = parser.parse_args()

    manifest_path = resolve_path(args.manifest)
    classes_path = resolve_path(args.classes)
    output_dir = resolve_path(args.output_dir)
    images_dir = output_dir / "images"
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = read_manifest(manifest_path)
    if args.max_images:
        rows = rows[: args.max_images]

    classes = [line.strip() for line in classes_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    output_rows = []
    split_counter = Counter()
    class_counter = Counter()
    errors = []

    start = time.time()
    processed = 0
    skipped = 0

    max_workers = max(1, args.workers)
    batch_size = max(max_workers, max_workers * max(1, args.pending_factor))
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for batch in row_batches(rows, batch_size):
            futures = {
                executor.submit(
                    process_row,
                    row,
                    output_dir,
                    images_dir,
                    args.img_size,
                    args.quality,
                    args.overwrite,
                ): row
                for row in batch
            }

            for future in as_completed(futures):
                row = futures[future]
                try:
                    cached_row, was_skipped = future.result()
                    skipped += int(was_skipped)
                    processed += 1
                    split_counter[row["split"]] += 1
                    class_counter[row["target_class"]] += 1
                    output_rows.append(cached_row)
                except Exception as exc:
                    errors.append(
                        {
                            "image_path": row["image_path"],
                            "relative_path": row["relative_path"],
                            "error": repr(exc),
                        }
                    )

                done = processed + len(errors)
                if args.log_interval and done % args.log_interval == 0:
                    elapsed = max(time.time() - start, 1e-6)
                    print(
                        f"done={done}/{len(rows)} processed={processed} "
                        f"errors={len(errors)} skipped={skipped} img_s={done / elapsed:.2f}",
                        flush=True,
                    )

    fieldnames = list(output_rows[0].keys()) if output_rows else []
    if output_rows:
        write_csv(output_dir / "manifest.csv", output_rows, fieldnames)

    if errors:
        write_csv(output_dir / "errors.csv", errors, ["image_path", "relative_path", "error"])

    metadata = {
        "dataset_name": output_dir.name,
        "source_manifest": str(manifest_path),
        "classes": classes,
        "img_size": args.img_size,
        "quality": args.quality,
        "workers": args.workers,
        "pending_factor": args.pending_factor,
        "output_dir": str(output_dir),
        "images_dir": str(images_dir),
        "total_rows": len(rows),
        "processed": processed,
        "skipped_existing": skipped,
        "errors": len(errors),
        "splits": dict(split_counter),
        "classes_count": len(classes),
        "seconds": round(time.time() - start, 3),
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    (output_dir / "classes.txt").write_text("\n".join(classes) + "\n", encoding="utf-8")

    print(f"Output dir: {output_dir}")
    print(f"Processed: {processed}")
    print(f"Skipped existing: {skipped}")
    print(f"Errors: {len(errors)}")
    print(f"Seconds: {metadata['seconds']}")


if __name__ == "__main__":
    main()
