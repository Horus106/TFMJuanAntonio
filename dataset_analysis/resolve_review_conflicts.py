"""
Resuelve conflictos de decision en review_candidates.csv.

Una misma imagen puede aparecer varias veces en la auditoria si fue
seleccionada por varios criterios. Este script muestra solo los grupos donde
las decisiones manuales discrepan y permite guardar una decision final.
"""
import argparse
import csv
import shutil
import textwrap
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk

from PIL import Image, ImageOps, ImageTk


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = "dataset_analysis/reports/quality_audit_720_all_splits/review_candidates.csv"
DEFAULT_CONSOLIDATED = (
    "dataset_analysis/reports/quality_audit_720_all_splits/"
    "review_candidates_consolidated.csv"
)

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


def backup_csv(path):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = path.with_name(f"{path.stem}.backup_conflicts_{stamp}{path.suffix}")
    shutil.copy2(path, backup_path)
    return backup_path


def ensure_columns(rows, fieldnames):
    for col in ["resolved_decision", "resolved_notes", "resolved_at"]:
        if col not in fieldnames:
            fieldnames.append(col)
            for row in rows:
                row[col] = ""


def group_rows(rows):
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        key = (row.get("relative_path") or row.get("source_image_path") or row.get("image_path") or "").strip()
        if key:
            groups[key].append((index, row))
    return groups


def original_decisions(group):
    return {
        (row.get("review_decision") or "").strip()
        for _index, row in group
        if (row.get("review_decision") or "").strip()
    }


def resolved_decision(group):
    values = {
        (row.get("resolved_decision") or "").strip()
        for _index, row in group
        if (row.get("resolved_decision") or "").strip()
    }
    if len(values) == 1:
        return next(iter(values))
    return ""


def conflict_groups(groups):
    conflicts = []
    for key, group in groups.items():
        decisions = original_decisions(group)
        if len(group) > 1 and len(decisions) > 1:
            conflicts.append((key, group))
    return conflicts


def load_display_image(group, max_size):
    row = group[0][1]
    for col in ["source_image_path", "image_path"]:
        path_value = row.get(col) or ""
        path = Path(path_value)
        if path.exists():
            try:
                with Image.open(path) as img:
                    image = img.convert("RGB")
                return ImageOps.contain(image, max_size)
            except Exception:
                pass
    return Image.new("RGB", max_size, (30, 30, 30))


def wrap(value, width=100):
    return "\n".join(textwrap.wrap(str(value), width=width)) if value else ""


def summarize_group(key, group):
    first = group[0][1]
    lines = [
        f"relative_path={key}",
        f"source_label={first.get('source_label', '')}",
        f"split={first.get('eval_split', '')}",
        f"true={first.get('true_class', '')} pred={first.get('pred_class', '')} "
        f"conf={first.get('pred_confidence', '')}",
        "",
        "Decisiones previas:",
    ]
    for index, row in group:
        lines.append(
            f"- row={index + 1} issue={row.get('issue', '')} "
            f"decision={row.get('review_decision', '')} "
            f"note={row.get('review_notes', '')}"
        )
    if resolved_decision(group):
        lines.extend(["", f"resuelto={resolved_decision(group)}"])
    return "\n".join(wrap(line) if len(line) > 110 else line for line in lines)


def final_decision_for_group(group):
    resolved = resolved_decision(group)
    if resolved:
        return resolved, "manual_conflict_resolution"
    decisions = original_decisions(group)
    if len(decisions) == 1:
        source = "same_duplicate" if len(group) > 1 else "single_candidate"
        return next(iter(decisions)), source
    return "", "unresolved_conflict"


def write_consolidated(output_path, groups):
    fieldnames = [
        "relative_path",
        "candidate_count",
        "resolution_source",
        "final_review_decision",
        "final_review_notes",
        "final_reviewed_at",
        "original_decisions",
        "issues",
        "eval_split",
        "source_label",
        "true_class",
        "pred_class",
        "pred_confidence",
        "image_path",
        "source_image_path",
    ]
    consolidated = []
    for key, group in sorted(groups.items()):
        first = group[0][1]
        final_decision, source = final_decision_for_group(group)
        notes = "; ".join(
            sorted({(row.get("resolved_notes") or row.get("review_notes") or "").strip() for _i, row in group if (row.get("resolved_notes") or row.get("review_notes") or "").strip()})
        )
        reviewed_at = "; ".join(
            sorted({(row.get("resolved_at") or row.get("reviewed_at") or "").strip() for _i, row in group if (row.get("resolved_at") or row.get("reviewed_at") or "").strip()})
        )
        consolidated.append(
            {
                "relative_path": key,
                "candidate_count": len(group),
                "resolution_source": source,
                "final_review_decision": final_decision,
                "final_review_notes": notes,
                "final_reviewed_at": reviewed_at,
                "original_decisions": "|".join(sorted(original_decisions(group))),
                "issues": "|".join(sorted({row.get("issue", "") for _i, row in group})),
                "eval_split": first.get("eval_split", ""),
                "source_label": first.get("source_label", ""),
                "true_class": first.get("true_class", ""),
                "pred_class": first.get("pred_class", ""),
                "pred_confidence": first.get("pred_confidence", ""),
                "image_path": first.get("image_path", ""),
                "source_image_path": first.get("source_image_path", ""),
            }
        )
    write_csv(output_path, consolidated, fieldnames)
    return consolidated


class ConflictApp:
    def __init__(self, root, csv_path, output_path, rows, fieldnames, conflicts, groups, args):
        self.root = root
        self.csv_path = csv_path
        self.output_path = output_path
        self.rows = rows
        self.fieldnames = fieldnames
        self.conflicts = conflicts
        self.groups = groups
        self.args = args
        self.current_position = 0
        self.history = []
        self.photo = None

        self.root.title("Resolve Review Conflicts")
        self.root.geometry(f"{args.window_width}x{args.window_height}")
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        self.image_label = ttk.Label(root, anchor="center")
        self.image_label.pack(fill="both", expand=True, padx=8, pady=(8, 4))

        self.info_var = tk.StringVar()
        self.info_label = ttk.Label(root, textvariable=self.info_var, justify="left")
        self.info_label.pack(fill="x", padx=8, pady=4)

        notes_frame = ttk.Frame(root)
        notes_frame.pack(fill="x", padx=8, pady=4)
        ttk.Label(notes_frame, text="resolved_notes:").pack(side="left")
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

        self.next_unresolved()

    def unresolved_conflicts(self):
        return [(key, group) for key, group in self.conflicts if not resolved_decision(group)]

    def next_unresolved(self):
        pending = self.unresolved_conflicts()
        if not pending:
            self.current_position = -1
            self.image_label.configure(image="", text="No quedan conflictos pendientes.")
            self.info_var.set("")
            self.status_var.set("Conflictos resueltos. Se genero el CSV consolidado.")
            self.save(silent=True)
            return
        key, group = pending[0]
        self.current_key = key
        self.current_group = group
        self.show_current()

    def show_current(self):
        image = load_display_image(self.current_group, (self.args.image_width, self.args.image_height))
        self.photo = ImageTk.PhotoImage(image)
        self.image_label.configure(image=self.photo)
        pending = len(self.unresolved_conflicts())
        total = len(self.conflicts)
        resolved = total - pending
        self.info_var.set(
            f"conflict={resolved + 1}/{total} pending={pending} resolved={resolved}\n"
            + summarize_group(self.current_key, self.current_group)
        )
        existing_note = next(
            ((row.get("resolved_notes") or "").strip() for _i, row in self.current_group if (row.get("resolved_notes") or "").strip()),
            "",
        )
        self.notes_var.set(existing_note)
        self.status_var.set(
            "Teclas: 1 keep | 2 wrong_label | 3 ambiguous | 4 out_of_scope | "
            "5 duplicate | 6 bad_image | S skip | U undo"
        )

    def apply_decision(self, decision):
        stamp = datetime.now().isoformat(timespec="seconds")
        previous = [(index, dict(row)) for index, row in self.current_group]
        for index, row in self.current_group:
            row["resolved_decision"] = decision
            row["resolved_notes"] = self.notes_var.get().strip()
            row["resolved_at"] = stamp
            self.rows[index] = row
        self.history.append(previous)
        self.save(silent=True)
        self.next_unresolved()

    def skip(self):
        pending = self.unresolved_conflicts()
        if len(pending) <= 1:
            self.status_var.set("No hay otro conflicto pendiente.")
            return
        first = pending[0]
        conflict_index = self.conflicts.index(first)
        self.conflicts.append(self.conflicts.pop(conflict_index))
        self.next_unresolved()

    def undo(self):
        if not self.history:
            self.status_var.set("No hay accion para deshacer.")
            return
        previous = self.history.pop()
        for index, row in previous:
            self.rows[index] = row
        self.groups = group_rows(self.rows)
        self.conflicts = conflict_groups(self.groups)
        self.save(silent=True)
        self.next_unresolved()

    def save(self, silent=False):
        write_csv(self.csv_path, self.rows, self.fieldnames)
        self.groups = group_rows(self.rows)
        write_consolidated(self.output_path, self.groups)
        if not silent:
            messagebox.showinfo(
                "Guardado",
                f"CSV actualizado:\n{self.csv_path}\n\nConsolidado:\n{self.output_path}",
            )

    def on_close(self):
        self.save(silent=True)
        self.root.destroy()


def print_status(rows, groups):
    conflicts = conflict_groups(groups)
    unresolved = [(key, group) for key, group in conflicts if not resolved_decision(group)]
    print(f"rows: {len(rows)}")
    print(f"unique_images: {len(groups)}")
    print(f"conflict_groups: {len(conflicts)}")
    print(f"unresolved_conflicts: {len(unresolved)}")


def main():
    parser = argparse.ArgumentParser(description="Resolver conflictos de review_candidates.csv.")
    parser.add_argument("--csv", default=DEFAULT_CSV)
    parser.add_argument("--output", default=DEFAULT_CONSOLIDATED)
    parser.add_argument("--status", action="store_true", help="Solo muestra estado y genera consolidado.")
    parser.add_argument("--no-backup", action="store_true")
    parser.add_argument("--window-width", type=int, default=1280)
    parser.add_argument("--window-height", type=int, default=920)
    parser.add_argument("--image-width", type=int, default=1180)
    parser.add_argument("--image-height", type=int, default=620)
    args = parser.parse_args()

    csv_path = resolve_path(args.csv)
    output_path = resolve_path(args.output)
    rows, fieldnames = read_csv(csv_path)
    ensure_columns(rows, fieldnames)
    groups = group_rows(rows)
    conflicts = conflict_groups(groups)

    if not args.no_backup and not args.status:
        backup_path = backup_csv(csv_path)
        print(f"Backup: {backup_path}")

    write_consolidated(output_path, groups)
    print_status(rows, groups)

    if args.status:
        print(f"consolidated: {output_path}")
        return

    root = tk.Tk()
    ConflictApp(root, csv_path, output_path, rows, fieldnames, conflicts, groups, args)
    root.mainloop()


if __name__ == "__main__":
    main()
