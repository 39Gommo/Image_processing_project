"""Small reusable modal dialogs for collecting operation parameters."""
import tkinter as tk
from tkinter import ttk


class ParamDialog(tk.Toplevel):
    """
    A small modal dialog that asks for a set of labelled numeric/choice
    fields and returns the collected values (or None if cancelled).

    fields: list of tuples (key, label, kind, default)
        kind is one of "float", "int", "choice"
        for "choice", default is (options_list, default_value)
    """
    def __init__(self, parent, title, fields, colors):
        super().__init__(parent)
        self.title(title)
        self.configure(bg=colors["panel"])
        self.resizable(False, False)
        self.result = None
        self.fields = fields
        self.vars = {}

        self.transient(parent)
        self.grab_set()

        pad = {"padx": 14, "pady": 6}
        tk.Label(self, text=title, bg=colors["panel"], fg=colors["accent"],
                  font=("Segoe UI", 12, "bold")).grid(
            row=0, column=0, columnspan=2, **pad)

        row = 1
        for key, label, kind, default in fields:
            tk.Label(self, text=label, bg=colors["panel"], fg=colors["text"],
                      font=("Segoe UI", 10)).grid(row=row, column=0, sticky="w", **pad)
            if kind == "choice":
                options, dflt = default
                var = tk.StringVar(value=dflt)
                combo = ttk.Combobox(self, textvariable=var, values=options,
                                      state="readonly", width=16)
                combo.grid(row=row, column=1, **pad)
            else:
                var = tk.StringVar(value=str(default))
                entry = tk.Entry(self, textvariable=var, width=18)
                entry.grid(row=row, column=1, **pad)
            self.vars[key] = (var, kind)
            row += 1

        btn_frame = tk.Frame(self, bg=colors["panel"])
        btn_frame.grid(row=row, column=0, columnspan=2, pady=(6, 12))
        ttk.Button(btn_frame, text="Apply", command=self._on_ok).pack(side="left", padx=6)
        ttk.Button(btn_frame, text="Cancel", command=self._on_cancel).pack(side="left", padx=6)

        self.bind("<Return>", lambda e: self._on_ok())
        self.bind("<Escape>", lambda e: self._on_cancel())
        self.update_idletasks()
        self.geometry(f"+{parent.winfo_rootx()+80}+{parent.winfo_rooty()+80}")
        self.wait_window(self)

    def _on_ok(self):
        values = {}
        try:
            for key, (var, kind) in self.vars.items():
                raw = var.get()
                if kind == "float":
                    values[key] = float(raw)
                elif kind == "int":
                    values[key] = int(raw)
                else:
                    values[key] = raw
        except ValueError:
            return  # ignore invalid input, keep dialog open
        self.result = values
        self.destroy()

    def _on_cancel(self):
        self.result = None
        self.destroy()


def ask_params(parent, title, fields, colors):
    dlg = ParamDialog(parent, title, fields, colors)
    return dlg.result
