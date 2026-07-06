"""
Interfaz simple para revisar candidatos de calidad del dataset.

Lee review_candidates.csv, muestra la siguiente fila sin review_decision y
permite clasificarla con botones o teclas. Guarda el CSV tras cada decision.
"""
import argparse
import csv
import shutil
import textwrap
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk

from PIL import Image, ImageOps, ImageTk


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = "dataset_analysis/reports/quality_audit_720_all_splits/review_candidates.csv"

DECISIONS = [
    ("keep", "1"),
    ("wrong_label", "2"),
    ("ambiguous", "3"),
    ("out_of_scope", "4"),
    ("duplicate", "5"),
    ("bad_image", "6"),
]


def resolve_path(path_value):
    path = Path(path_value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def is_empty(value):
    return value is None or not str(value).strip()


def backup_csv(path):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = path.with_name(f"{path.stem}.backup_{stamp}{path.suffix}")
    shutil.copy2(path, backup_path)
    return backup_path


def read_csv(path):
    with path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
        fieldnames = list(reader.fieldnames or [])
    return rows, fieldnames


def write_csv(path, rows, fieldnames):
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    tmp_path.replace(path)


def load_display_image(row, max_size):
    path_value = row.get("source_image_path") or row.get("image_path") or ""
    path = Path(path_value)
    if not path.exists():
        path = Path(row.get("image_path", ""))
    try:
        with Image.open(path) as img:
            image = img.convert("RGB")
    except Exception:
        image = Image.new("RGB", (max_size[0], max_size[1]), (30, 30, 30))
    image = ImageOps.contain(image, max_size)
    return image


def wrap(value, width=78):
    return "\n".join(textwrap.wrap(str(value), width=width)) if value else ""


class ReviewApp:
    def __init__(self, root, csv_path, rows, fieldnames, args):
        self.root = root
        self.csv_path = csv_path
        self.rows = rows
        self.fieldnames = fieldnames
        self.args = args
        self.history = []
        self.current_index = None
        self.photo = None

        self.root.title("Quality Audit Review")
        self.root.geometry(f"{args.window_width}x{args.window_height}")
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        self.image_label = ttk.Label(root, anchor="center")
        self.image_label.pack(fill="both", expand=True, padx=8, pady=(8, 4))

        self.info_var = tk.StringVar()
        self.info_label = ttk.Label(root, textvariable=self.info_var, justify="left")
        self.info_label.pack(fill="x", padx=8, pady=4)

        notes_frame = ttk.Frame(root)
        notes_frame.pack(fill="x", padx=8, pady=4)
        ttk.Label(notes_frame, text="review_notes:").pack(side="left")
        self.notes_var = tk.StringVar()
        self.notes_entry = ttk.Entry(notes_frame, textvariable=self.notes_var)
        self.notes_entry.pack(side="left", fill="x", expand=True, padx=(8, 0))

        button_frame = ttk.Frame(root)
        button_frame.pack(fill="x", padx=8, pady=8)
        for decision, key in DECISIONS:
            ttk.Button(
                button_frame,
                text=f"{key} {decision}",
                command=lambda value=decision: self.apply_decision(value),
            ).pack(side="left", padx=3)

        ttk.Button(button_frame, text="S skip", command=self.skip).pack(side="left", padx=12)
        ttk.Button(button_frame, text="U undo", command=self.undo).pack(side="left", padx=3)
        ttk.Button(button_frame, text="Save", command=self.save).pack(side="left", padx=3)

        self.status_var = tk.StringVar()
        ttk.Label(root, textvariable=self.status_var).pack(fill="x", padx=8, pady=(0, 8))

        for decision, key in DECISIONS:
            root.bind(key, lambda _event, value=decision: self.apply_decision(value))
        root.bind("s", lambda _event: self.skip())
        root.bind("S", lambda _event: self.skip())
        root.bind("u", lambda _event: self.undo())
        root.bind("U", lambda _event: self.undo())
        root.bind("<Control-s>", lambda _event: self.save())
        root.bind("<Return>", lambda _event: self.apply_decision("keep"))

        self.next_unreviewed(start=args.start_index)

    def filtered_indices(self):
        indices = []
        for index, row in enumerate(self.rows):
            if not is_empty(row.get("review_decision", "")):
                continue
            if self.args.issue and row.get("issue") != self.args.issue:
                continue
            if self.args.split and row.get("eval_split") != self.args.split:
                continue
            indices.append(index)
        return indices

    def next_unreviewed(self, start=0):
        indices = self.filtered_indices()
        if not indices:
            self.current_index = None
            self.image_label.configure(image="", text="No quedan candidatos pendientes con los filtros actuales.")
            self.info_var.set("")
            self.status_var.set("Revision completada.")
            return
        chosen = None
        for index in indices:
            if index >= start:
                chosen = index
                break
        self.current_index = chosen if chosen is not None else indices[0]
        self.show_current()

    def show_current(self):
        if self.current_index is None:
            return
        row = self.rows[self.current_index]
        image = load_display_image(row, (self.args.image_width, self.args.image_height))
        self.photo = ImageTk.PhotoImage(image)
        self.image_label.configure(image=self.photo)

        pending = len(self.filtered_indices())
        reviewed = len(self.rows) - sum(is_empty(row.get("review_decision", "")) for row in self.rows)
        info = [
            f"row={self.current_index + 1}/{len(self.rows)} pending={pending} reviewed={reviewed}",
            f"issue={row.get('issue', '')} score={row.get('score', '')} split={row.get('eval_split', '')}",
            f"true={row.get('true_class', '')} pred={row.get('pred_class', '')} conf={row.get('pred_confidence', '')}",
            f"top1={row.get('top1_class', '')}:{row.get('top1_prob', '')} "
            f"top2={row.get('top2_class', '')}:{row.get('top2_prob', '')} "
            f"margin={row.get('margin_top1_top2', '')}",
            f"source_label={row.get('source_label', '')}",
            wrap(row.get("relative_path", "")),
            wrap(row.get("note", "")),
        ]
        self.info_var.set("\n".join(info))
        self.notes_var.set(row.get("review_notes", ""))
        self.status_var.set(
            "Teclas: 1 keep | 2 wrong_label | 3 ambiguous | 4 out_of_scope | "
            "5 duplicate | 6 bad_image | S skip | U undo"
        )

    def apply_decision(self, decision):
        if self.current_index is None:
            return
        row = self.rows[self.current_index]
        previous = dict(row)
        row["review_decision"] = decision
        row["review_notes"] = self.notes_var.get().strip()
        row["reviewed_at"] = datetime.now().isoformat(timespec="seconds")
        self.history.append((self.current_index, previous))
        self.save(silent=True)
        self.next_unreviewed(start=self.current_index + 1)

    def skip(self):
        if self.current_index is None:
            return
        self.next_unreviewed(start=self.current_index + 1)

    def undo(self):
        if not self.history:
            self.status_var.set("No hay accion para deshacer.")
            return
        index, previous = self.history.pop()
        self.rows[index] = previous
        self.current_index = index
        self.save(silent=True)
        self.show_current()

    def save(self, silent=False):
        write_csv(self.csv_path, self.rows, self.fieldnames)
        if not silent:
            messagebox.showinfo("Guardado", f"CSV guardado:\n{self.csv_path}")

    def on_close(self):
        self.save(silent=True)
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description="Interfaz de marcado para review_candidates.csv.")
    parser.add_argument("--csv", default=DEFAULT_CSV)
    parser.add_argument("--issue", default="", help="Filtra por issue concreto.")
    parser.add_argument("--split", default="", choices=["", "train", "val", "test"], help="Filtra por split.")
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--window-width", type=int, default=1280)
    parser.add_argument("--window-height", type=int, default=920)
    parser.add_argument("--image-width", type=int, default=1180)
    parser.add_argument("--image-height", type=int, default=650)
    parser.add_argument("--no-backup", action="store_true")
    args = parser.parse_args()

    csv_path = resolve_path(args.csv)
    rows, fieldnames = read_csv(csv_path)
    for required in ["review_decision", "review_notes", "reviewed_at"]:
        if required not in fieldnames:
            fieldnames.append(required)
            for row in rows:
                row[required] = ""

    if not args.no_backup:
        backup_path = backup_csv(csv_path)
        print(f"Backup: {backup_path}")

    root = tk.Tk()
    ReviewApp(root, csv_path, rows, fieldnames, args)
    root.mainloop()


if __name__ == "__main__":
    main()
