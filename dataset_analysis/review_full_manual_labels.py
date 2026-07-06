"""
Interfaz para etiquetar manualmente todo el dataset.

Botones:
    1 fire
    2 flood
    3 collapse
    4 discard

Por defecto no muestra la etiqueta previa para reducir sesgo durante la
clasificacion manual.
"""
import argparse
import csv
import shutil
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk

from PIL import Image, ImageOps, ImageTk


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = "dataset_analysis/reports/full_manual_labeling_720_clean_corrected_v2/manual_labels.csv"

DECISIONS = [
    ("fire", "1"),
    ("flood", "2"),
    ("collapse", "3"),
    ("discard", "4"),
]


def resolve_path(path_value):
    path = Path(path_value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def read_csv(path):
    with path.open("r", newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        return list(reader), list(reader.fieldnames or [])


def write_csv(path, rows, fieldnames):
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    tmp_path.replace(path)


def append_csv(path, row, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    if exists:
        with path.open("r", newline="", encoding="utf-8-sig") as fh:
            reader = csv.reader(fh)
            existing_fields = next(reader, [])
        if existing_fields != fieldnames:
            old_rows = []
            with path.open("r", newline="", encoding="utf-8-sig") as fh:
                old_rows = list(csv.DictReader(fh))
            with path.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(old_rows)
    with path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def replay_journal(rows, journal_path):
    if not journal_path.exists():
        return 0
    by_index = {str(row.get("queue_index", "")): row for row in rows}
    applied = 0
    with journal_path.open("r", newline="", encoding="utf-8-sig") as fh:
        for entry in csv.DictReader(fh):
            queue_index = str(entry.get("queue_index", ""))
            row = by_index.get(queue_index)
            if not row:
                continue
            if entry.get("journal_action") == "undo":
                row["manual_label"] = ""
                row["manual_notes"] = entry.get("manual_notes", "")
                row["manual_reviewed_at"] = entry.get("manual_reviewed_at", "")
                row["manual_source"] = "journal_undo"
                applied += 1
                continue
            row["manual_label"] = entry.get("manual_label", "")
            row["manual_notes"] = entry.get("manual_notes", "")
            row["manual_reviewed_at"] = entry.get("manual_reviewed_at", "")
            row["manual_source"] = entry.get("manual_source", "journal")
            applied += 1
    return applied


def backup_csv(path):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = path.with_name(f"{path.stem}.backup_{stamp}{path.suffix}")
    shutil.copy2(path, backup_path)
    return backup_path


def is_pending(row):
    return not (row.get("manual_label") or "").strip()


def load_image(row, max_size):
    for col in ["image_path", "source_image_path"]:
        value = row.get(col, "")
        path = Path(value)
        if path.exists():
            try:
                with Image.open(path) as img:
                    image = img.convert("RGB")
                return ImageOps.contain(image, max_size)
            except Exception:
                pass
    return Image.new("RGB", max_size, (30, 30, 30))


class ManualLabelApp:
    def __init__(self, root, csv_path, journal_path, rows, fieldnames, args):
        self.root = root
        self.csv_path = csv_path
        self.journal_path = journal_path
        self.rows = rows
        self.fieldnames = fieldnames
        self.args = args
        self.history = []
        self.current_index = None
        self.photo = None
        self.dirty_count = 0
        self.journal_fields = [
            "journal_action",
            "queue_index",
            "relative_path",
            "batch_tag",
            "split",
            "manual_label",
            "manual_notes",
            "manual_reviewed_at",
            "manual_source",
        ]
        self.reviewed_total = len(self.rows) - sum(1 for row in self.rows if is_pending(row))
        self.active_indices = self.build_active_indices(args.start_index)
        self.active_pos = 0

        self.root.title("Full Manual Labeling")
        self.root.geometry(f"{args.window_width}x{args.window_height}")
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        self.image_label = ttk.Label(root, anchor="center")
        self.image_label.pack(fill="both", expand=True, padx=8, pady=(8, 4))

        self.info_var = tk.StringVar()
        ttk.Label(root, textvariable=self.info_var, justify="left").pack(fill="x", padx=8, pady=4)

        notes_frame = ttk.Frame(root)
        notes_frame.pack(fill="x", padx=8, pady=4)
        ttk.Label(notes_frame, text="notes:").pack(side="left")
        self.notes_var = tk.StringVar()
        ttk.Entry(notes_frame, textvariable=self.notes_var).pack(side="left", fill="x", expand=True, padx=(8, 0))

        button_frame = ttk.Frame(root)
        button_frame.pack(fill="x", padx=8, pady=8)
        for label, key in DECISIONS:
            ttk.Button(
                button_frame,
                text=f"{key} {label}",
                command=lambda value=label: self.apply_label(value),
            ).pack(side="left", padx=4)
        ttk.Button(button_frame, text="S skip", command=self.skip).pack(side="left", padx=12)
        ttk.Button(button_frame, text="U undo", command=self.undo).pack(side="left", padx=4)
        ttk.Button(button_frame, text="Save", command=self.save).pack(side="left", padx=4)

        self.status_var = tk.StringVar()
        ttk.Label(root, textvariable=self.status_var).pack(fill="x", padx=8, pady=(0, 8))

        for label, key in DECISIONS:
            root.bind(key, lambda _event, value=label: self.apply_label(value))
        root.bind("s", lambda _event: self.skip())
        root.bind("S", lambda _event: self.skip())
        root.bind("u", lambda _event: self.undo())
        root.bind("U", lambda _event: self.undo())
        root.bind("<Control-s>", lambda _event: self.save())

        self.next_pending()

    def build_active_indices(self, start):
        indices = []
        for index, row in enumerate(self.rows):
            if index < start:
                continue
            if not is_pending(row):
                continue
            if self.args.split and row.get("split") != self.args.split:
                continue
            if self.args.batch_tag and row.get("batch_tag") != self.args.batch_tag:
                continue
            indices.append(index)
        return indices

    def next_pending(self):
        while self.active_pos < len(self.active_indices):
            candidate = self.active_indices[self.active_pos]
            if is_pending(self.rows[candidate]):
                self.current_index = candidate
                self.show_current()
                return
            self.active_pos += 1

        if self.dirty_count:
            self.save(silent=True)
        self.current_index = None
        self.image_label.configure(image="", text="No quedan imagenes pendientes con los filtros actuales.")
        self.info_var.set("")
        self.status_var.set("Etiquetado completado.")
        return

    def remaining_in_active(self):
        return len(self.active_indices) - self.active_pos

    def append_decision(self, row, action="label"):
        append_csv(
            self.journal_path,
            {
                "journal_action": action,
                "queue_index": row.get("queue_index", ""),
                "relative_path": row.get("relative_path", ""),
                "batch_tag": row.get("batch_tag", ""),
                "split": row.get("split", ""),
                "manual_label": row.get("manual_label", ""),
                "manual_notes": row.get("manual_notes", ""),
                "manual_reviewed_at": row.get("manual_reviewed_at", ""),
                "manual_source": "journal" if action == "label" else "journal_undo",
            },
            self.journal_fields,
        )

    def show_current(self):
        if self.current_index is None:
            self.current_index = None
            return

        row = self.rows[self.current_index]
        image = load_image(row, (self.args.image_width, self.args.image_height))
        self.photo = ImageTk.PhotoImage(image)
        self.image_label.configure(image=self.photo)

        info = [
            f"row={self.current_index + 1}/{len(self.rows)} batch_pending={self.remaining_in_active()} reviewed={self.reviewed_total}",
            f"batch={row.get('batch_tag', '')} split={row.get('split', '')}",
            f"id={row.get('queue_index', '')}",
        ]
        if self.args.show_metadata:
            info.extend(
                [
                    f"previous={row.get('previous_target_class', '')}",
                    f"source={row.get('downloaded_label', '')}",
                    row.get("relative_path", ""),
                ]
            )
        self.info_var.set("\n".join(info))
        self.notes_var.set(row.get("manual_notes", ""))
        self.status_var.set("Teclas: 1 fire | 2 flood | 3 collapse | 4 discard | S skip | U undo")

    def apply_label(self, label):
        if self.current_index is None:
            return
        row = self.rows[self.current_index]
        previous = dict(row)
        was_pending = is_pending(row)
        row["manual_label"] = label
        row["manual_notes"] = self.notes_var.get().strip()
        row["manual_reviewed_at"] = datetime.now().isoformat(timespec="seconds")
        row["manual_source"] = "manual"
        self.history.append((self.current_index, previous))
        self.append_decision(row)
        if was_pending:
            self.reviewed_total += 1
        self.dirty_count += 1
        if self.args.save_every > 0 and self.dirty_count >= self.args.save_every:
            self.save(silent=True)
        self.active_pos += 1
        self.next_pending()

    def skip(self):
        if self.current_index is None:
            return
        self.active_pos += 1
        self.next_pending()

    def undo(self):
        if not self.history:
            self.status_var.set("No hay accion para deshacer.")
            return
        index, previous = self.history.pop()
        current_was_labeled = not is_pending(self.rows[index])
        previous_was_pending = is_pending(previous)
        self.rows[index] = previous
        self.current_index = index
        self.append_decision(previous, action="undo" if previous_was_pending else "label")
        if current_was_labeled and previous_was_pending:
            self.reviewed_total -= 1
        self.dirty_count += 1
        if self.args.save_every > 0 and self.dirty_count >= self.args.save_every:
            self.save(silent=True)
        if index not in self.active_indices:
            self.active_indices.insert(self.active_pos, index)
        self.show_current()

    def save(self, silent=False):
        write_csv(self.csv_path, self.rows, self.fieldnames)
        self.dirty_count = 0
        if not silent:
            messagebox.showinfo("Guardado", f"CSV guardado:\n{self.csv_path}")

    def on_close(self):
        self.save(silent=True)
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description="Interfaz de etiquetado manual completo.")
    parser.add_argument("--csv", default=DEFAULT_CSV)
    parser.add_argument("--split", default="", choices=["", "train", "val", "test"])
    parser.add_argument("--batch-tag", default="", help="Filtra una tanda, por ejemplo batch_001.")
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--show-metadata", action="store_true")
    parser.add_argument("--window-width", type=int, default=1280)
    parser.add_argument("--window-height", type=int, default=920)
    parser.add_argument("--image-width", type=int, default=1180)
    parser.add_argument("--image-height", type=int, default=700)
    parser.add_argument("--save-every", type=int, default=0, help="Guarda el CSV pesado cada N decisiones. 0 = solo Save/cerrar/batch terminado.")
    parser.add_argument("--journal", default="", help="CSV pequeño de decisiones incrementales.")
    parser.add_argument("--no-backup", action="store_true")
    args = parser.parse_args()

    csv_path = resolve_path(args.csv)
    journal_path = resolve_path(args.journal) if args.journal else csv_path.with_name(f"{csv_path.stem}.journal.csv")
    rows, fieldnames = read_csv(csv_path)
    for field in ["manual_label", "manual_notes", "manual_reviewed_at", "manual_source"]:
        if field not in fieldnames:
            fieldnames.append(field)
            for row in rows:
                row[field] = ""
    replayed = replay_journal(rows, journal_path)

    if not args.no_backup:
        print(f"Backup: {backup_csv(csv_path)}")
    print(f"Journal: {journal_path}")
    if replayed:
        print(f"Journal entries replayed: {replayed}")

    root = tk.Tk()
    ManualLabelApp(root, csv_path, journal_path, rows, fieldnames, args)
    root.mainloop()


if __name__ == "__main__":
    main()
