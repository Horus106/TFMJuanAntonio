"""
Convierte manifest_dataset_limpio.csv a rutas portables.

El manifest inicial se genero con rutas absolutas de Windows en clean_image_path.
Este script:

1. crea una copia de seguridad;
2. reescribe clean_image_path como ruta relativa a dataset_limpio;
3. reescribe source_image_path con la misma ruta relativa para que el manifest
   sea autocontenido y portable.

El entrenamiento debe resolver clean_image_path relativo contra la carpeta del
dataset.
"""
import argparse
import csv
import shutil
from pathlib import Path


def to_posix_relative(path_value, root):
    path = Path(path_value)
    if path.is_absolute():
        try:
            return path.resolve().relative_to(root.resolve()).as_posix()
        except ValueError:
            return path.name
    return Path(path_value).as_posix()


def main():
    parser = argparse.ArgumentParser(description="Convierte clean_image_path a ruta relativa.")
    parser.add_argument("--manifest", default="manifest_dataset_limpio.csv")
    parser.add_argument("--backup", default="manifest_dataset_limpio.absolute_paths_backup.csv")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    manifest = (root / args.manifest).resolve()
    backup = (root / args.backup).resolve()
    temp = manifest.with_suffix(".tmp.csv")

    if not backup.exists():
        shutil.copy2(manifest, backup)

    changed_clean = 0
    changed_source = 0
    rows = 0
    with manifest.open("r", newline="", encoding="utf-8") as in_fh, temp.open("w", newline="", encoding="utf-8") as out_fh:
        reader = csv.DictReader(in_fh)
        writer = csv.DictWriter(out_fh, fieldnames=reader.fieldnames)
        writer.writeheader()
        for row in reader:
            rows += 1
            original = row.get("clean_image_path", "")
            relative = to_posix_relative(original, root)
            if relative != original:
                changed_clean += 1
            row["clean_image_path"] = relative
            if row.get("source_image_path") != relative:
                changed_source += 1
            row["source_image_path"] = relative
            writer.writerow(row)

    temp.replace(manifest)

    print(f"Manifest actualizado: {manifest}", flush=True)
    print(f"Backup: {backup}", flush=True)
    print(f"Filas procesadas: {rows}", flush=True)
    print(f"clean_image_path modificadas: {changed_clean}", flush=True)
    print(f"source_image_path modificadas: {changed_source}", flush=True)


if __name__ == "__main__":
    main()
