"""
Image Processing Studio -- main GUI application.

Groups all of the operations from core/ into a single, organized desktop
app: upload an image, see it next to the live result, and apply point
operations, geometric transforms, custom interpolation/resizing, histogram
tools, spatial filters, and ten from-scratch compression algorithms, all
through clearly grouped buttons.
"""
import os
import sys
import threading
import queue
import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import io_utils, basic, geometric, interpolation, histogram, filters
from core.compression import REGISTRY
from gui.dialogs import ask_params

DARK = {
    "bg": "#1a1f2b", "panel": "#232a3a", "panel2": "#2b3348",
    "accent": "#4fd1c5", "accent2": "#f6ad55", "danger": "#f87171",
    "text": "#e6ebf5", "muted": "#93a0b8", "canvas_bg": "#11151d",
    "btn": "#33405a", "btn_hover": "#3f4f70",
}
LIGHT = {
    "bg": "#eef1f8", "panel": "#ffffff", "panel2": "#f4f6fc",
    "accent": "#2563eb", "accent2": "#d97706", "danger": "#dc2626",
    "text": "#1e293b", "muted": "#5b6b85", "canvas_bg": "#dde3f0",
    "btn": "#e2e8f5", "btn_hover": "#cdd8f0",
}

CANVAS_SIZE = 430


class ImageApp:
    def __init__(self, root):
        self.root = root
        self.colors = DARK
        self.dark_mode = True

        self.original_rgb = None       # untouched, as uploaded
        self.current = None            # current working array (RGB or gray)
        self.history = []              # undo stack
        self.filepath = None

        self.crop_start = None
        self.crop_rect_id = None
        self.crop_box = None           # (x0,y0,x1,y1) in image coords

        self.task_queue = queue.Queue()
        self.themed = []               # (widget, kind) for theme toggling

        self.root.title("Image Processing Studio")
        self.root.geometry("1440x900")
        self._build_style()
        self._build_layout()
        self.apply_theme()
        self.root.after(100, self._poll_queue)

    # ------------------------------------------------------------------ #
    # Styling / layout
    # ------------------------------------------------------------------ #
    def _build_style(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

    def _themed(self, widget, kind):
        self.themed.append((widget, kind))
        return widget

    def _build_layout(self):
        c = self.colors
        root = self.root

        header = tk.Frame(root, height=64)
        header.pack(side="top", fill="x")
        self._themed(header, "panel")

        title = tk.Label(header, text="🖼  Image Processing Studio",
                          font=("Segoe UI", 18, "bold"))
        title.pack(side="left", padx=20, pady=12)
        self._themed(title, "panel_text_accent")

        self.theme_btn = tk.Button(header, text="🌙 Toggle Theme", relief="flat",
                                    command=self.toggle_theme, cursor="hand2",
                                    font=("Segoe UI", 10, "bold"), bd=0)
        self.theme_btn.pack(side="right", padx=20, pady=14)
        self._themed(self.theme_btn, "button")

        self.save_btn = tk.Button(header, text="💾 Save Result", relief="flat",
                                   command=self.save_result, cursor="hand2",
                                   font=("Segoe UI", 10, "bold"), bd=0)
        self.save_btn.pack(side="right", padx=6, pady=14)
        self._themed(self.save_btn, "button")

        self.undo_btn = tk.Button(header, text="↺ Undo", relief="flat",
                                   command=self.undo, cursor="hand2",
                                   font=("Segoe UI", 10, "bold"), bd=0)
        self.undo_btn.pack(side="right", padx=6, pady=14)
        self._themed(self.undo_btn, "button")

        self.reset_btn = tk.Button(header, text="⟲ Reset", relief="flat",
                                    command=self.reset_image, cursor="hand2",
                                    font=("Segoe UI", 10, "bold"), bd=0)
        self.reset_btn.pack(side="right", padx=6, pady=14)
        self._themed(self.reset_btn, "button")

        body = tk.Frame(root)
        body.pack(side="top", fill="both", expand=True)
        self._themed(body, "bg")

        # ---- left: scrollable operations panel ----
        left_outer = tk.Frame(body, width=380)
        left_outer.pack(side="left", fill="y")
        left_outer.pack_propagate(False)
        self._themed(left_outer, "bg")

        canvas_scroll = tk.Canvas(left_outer, highlightthickness=0, width=380)
        scrollbar = ttk.Scrollbar(left_outer, orient="vertical", command=canvas_scroll.yview)
        self.left_panel = tk.Frame(canvas_scroll)
        self._themed(canvas_scroll, "bg")
        self._themed(self.left_panel, "bg")

        self.left_panel.bind(
            "<Configure>",
            lambda e: canvas_scroll.configure(scrollregion=canvas_scroll.bbox("all")))
        canvas_scroll.create_window((0, 0), window=self.left_panel, anchor="nw", width=364)
        canvas_scroll.configure(yscrollcommand=scrollbar.set)
        canvas_scroll.pack(side="left", fill="both", expand=True, padx=(10, 0), pady=10)
        scrollbar.pack(side="left", fill="y")

        def _on_mousewheel(event):
            canvas_scroll.yview_scroll(int(-1 * (event.delta / 120)), "units")
        canvas_scroll.bind_all("<MouseWheel>", _on_mousewheel)

        self._build_operation_groups(self.left_panel)

        # ---- right: image panels + output console ----
        right = tk.Frame(body)
        right.pack(side="left", fill="both", expand=True, padx=10, pady=10)
        self._themed(right, "bg")

        images_frame = tk.Frame(right)
        images_frame.pack(side="top", fill="x")
        self._themed(images_frame, "bg")

        self.orig_panel, self.orig_canvas = self._build_image_panel(images_frame, "Original")
        self.orig_panel.pack(side="left", padx=(0, 8))
        self.result_panel, self.result_canvas = self._build_image_panel(images_frame, "Result")
        self.result_panel.pack(side="left", padx=(8, 0))

        self.orig_canvas.bind("<ButtonPress-1>", self._crop_start)
        self.orig_canvas.bind("<B1-Motion>", self._crop_drag)
        self.orig_canvas.bind("<ButtonRelease-1>", self._crop_end)

        info_frame = tk.Frame(right)
        info_frame.pack(side="top", fill="x", pady=(10, 0))
        self._themed(info_frame, "bg")
        self.info_label = tk.Label(info_frame, text="Upload an image to begin.",
                                    font=("Segoe UI", 10), justify="left", anchor="w")
        self.info_label.pack(side="left", fill="x")
        self._themed(self.info_label, "bg_text_muted")

        self.progress = ttk.Progressbar(right, mode="indeterminate")

        console_frame = tk.Frame(right)
        console_frame.pack(side="top", fill="both", expand=True, pady=(10, 0))
        self._themed(console_frame, "panel")
        tk.Label(console_frame, text="Output / Results", font=("Segoe UI", 10, "bold")).pack(
            anchor="w", padx=10, pady=(8, 0))
        self._themed(console_frame.winfo_children()[-1], "panel_text")

        self.console = tk.Text(console_frame, height=10, wrap="word", relief="flat",
                                font=("Consolas", 10), bd=0)
        self.console.pack(fill="both", expand=True, padx=10, pady=10)
        self._themed(self.console, "console")
        self.console.insert("end",
            "Welcome! Upload an image, then use the tools on the left.\n"
            "Tip: drag a rectangle on the ORIGINAL image, then click "
            "'Crop Selection' to crop.\n")
        self.console.config(state="disabled")

    def _build_image_panel(self, parent, label_text):
        c = self.colors
        panel = tk.Frame(parent, bd=0)
        self._themed(panel, "panel")
        lbl = tk.Label(panel, text=label_text, font=("Segoe UI", 11, "bold"))
        lbl.pack(pady=(8, 4))
        self._themed(lbl, "panel_text_accent")
        canvas = tk.Canvas(panel, width=CANVAS_SIZE, height=CANVAS_SIZE,
                            highlightthickness=0)
        canvas.pack(padx=10, pady=(0, 10))
        self._themed(canvas, "canvas")
        return panel, canvas

    def _section(self, parent, title):
        c = self.colors
        frame = tk.LabelFrame(parent, text=title, font=("Segoe UI", 10, "bold"),
                               bd=1, relief="groove", labelanchor="n")
        frame.pack(fill="x", padx=10, pady=8)
        self._themed(frame, "section")
        inner = tk.Frame(frame)
        inner.pack(fill="x", padx=8, pady=8)
        self._themed(inner, "section")
        return inner

    def _btn(self, parent, text, command, wide=True):
        b = tk.Button(parent, text=text, command=command, relief="flat",
                      cursor="hand2", font=("Segoe UI", 9, "bold"), bd=0,
                      anchor="w", padx=10, pady=6)
        b.pack(fill="x", pady=3)
        self._themed(b, "button")
        return b

    def _build_operation_groups(self, parent):
        # -- Image I/O --
        g = self._section(parent, "📂  Image I/O")
        self._btn(g, "Upload Image", self.upload_image)

        # -- Point Operations --
        g = self._section(parent, "🎨  Point Operations")
        self._btn(g, "Convert to Grayscale", self.op_grayscale)
        self._btn(g, "Convert to Binary (avg threshold)", self.op_binary)

        # -- Geometric Transformations --
        g = self._section(parent, "📐  Geometric Transformations")
        self._btn(g, "Translate", self.op_translate)
        self._btn(g, "Scale", self.op_scale)
        self._btn(g, "Rotate", self.op_rotate)
        self._btn(g, "Shear (X)", self.op_shear_x)
        self._btn(g, "Shear (Y)", self.op_shear_y)
        self._btn(g, "Crop Selection (drag on Original)", self.op_crop)

        # -- Interpolation / Resize --
        g = self._section(parent, "🔍  Resolution Enhancement")
        self._btn(g, "Resize (choose method)", self.op_resize)

        # -- Histogram --
        g = self._section(parent, "📊  Histogram Analysis")
        self._btn(g, "Show Histogram", self.op_show_histogram)
        self._btn(g, "Evaluate Histogram Quality", self.op_evaluate_histogram)
        self._btn(g, "Equalize Histogram", self.op_equalize)

        # -- Low pass --
        g = self._section(parent, "🌫️  Low-Pass Filtering")
        self._btn(g, "Gaussian Filter (19x19, σ=3)", self.op_gaussian)
        self._btn(g, "Median Filter (7x7)", self.op_median)

        # -- High pass --
        g = self._section(parent, "✨  High-Pass Filtering")
        self._btn(g, "Laplacian Filter", self.op_laplacian)
        self._btn(g, "Sobel Filter", self.op_sobel)
        self._btn(g, "Gradient Filter", self.op_gradient)

        # -- Compression --
        g = self._section(parent, "🗜️  Image Compression")
        self.compression_var = tk.StringVar(value=list(REGISTRY.keys())[0])
        combo = ttk.Combobox(g, textvariable=self.compression_var,
                              values=list(REGISTRY.keys()), state="readonly")
        combo.pack(fill="x", pady=(0, 6))
        self._btn(g, "Run Compression", self.op_compress)
        self._btn(g, "Compare ALL Compression Methods", self.op_compress_all)

    # ------------------------------------------------------------------ #
    # Theme
    # ------------------------------------------------------------------ #
    def toggle_theme(self):
        self.dark_mode = not self.dark_mode
        self.colors = DARK if self.dark_mode else LIGHT
        self.apply_theme()

    def apply_theme(self):
        c = self.colors
        self.root.configure(bg=c["bg"])
        for widget, kind in self.themed:
            try:
                if kind == "bg":
                    widget.configure(bg=c["bg"])
                elif kind == "panel":
                    widget.configure(bg=c["panel"])
                elif kind == "panel2":
                    widget.configure(bg=c["panel2"])
                elif kind == "section":
                    widget.configure(bg=c["panel2"])
                    if isinstance(widget, tk.LabelFrame):
                        widget.configure(fg=c["accent"])
                elif kind == "panel_text":
                    widget.configure(bg=c["panel"], fg=c["text"])
                elif kind == "panel_text_accent":
                    widget.configure(bg=c["panel"], fg=c["accent"])
                elif kind == "bg_text_muted":
                    widget.configure(bg=c["bg"], fg=c["muted"])
                elif kind == "canvas":
                    widget.configure(bg=c["canvas_bg"])
                elif kind == "console":
                    widget.configure(bg=c["panel2"], fg=c["text"], insertbackground=c["text"])
                elif kind == "button":
                    widget.configure(bg=c["btn"], fg=c["text"],
                                      activebackground=c["btn_hover"],
                                      activeforeground=c["text"])
            except tk.TclError:
                pass

    # ------------------------------------------------------------------ #
    # Async helper (keeps GUI responsive during heavy operations)
    # ------------------------------------------------------------------ #
    def _run_async(self, label, fn, on_done):
        self.progress.pack(fill="x", pady=(6, 0))
        self.progress.start(12)
        self._log(f"▶ {label}...")

        def worker():
            t0 = time.time()
            try:
                result = fn()
                dt = time.time() - t0
                self.task_queue.put(("ok", label, result, dt))
            except Exception as exc:
                self.task_queue.put(("error", label, exc, 0))

        threading.Thread(target=worker, daemon=True).start()
        self._pending_on_done = on_done

    def _poll_queue(self):
        try:
            status, label, payload, dt = self.task_queue.get_nowait()
            self.progress.stop()
            self.progress.pack_forget()
            if status == "ok":
                self._log(f"✔ {label} done in {dt:.2f}s")
                self._pending_on_done(payload)
            else:
                self._log(f"✘ {label} FAILED: {payload}")
                messagebox.showerror("Error", str(payload))
        except queue.Empty:
            pass
        self.root.after(80, self._poll_queue)

    def _log(self, text):
        self.console.config(state="normal")
        self.console.insert("end", text + "\n")
        self.console.see("end")
        self.console.config(state="disabled")

    # ------------------------------------------------------------------ #
    # Display helpers
    # ------------------------------------------------------------------ #
    def _to_thumb(self, array, max_dim=CANVAS_SIZE - 20):
        h, w = array.shape[:2]
        scale = min(max_dim / w, max_dim / h, 1.0)
        new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
        thumb = interpolation.resize(array, new_w, new_h, "nearest")
        return thumb, scale

    def _draw(self, canvas, array):
        thumb, scale = self._to_thumb(array)
        photo = io_utils.array_to_photoimage(thumb)
        canvas.delete("all")
        canvas.image = photo  # keep reference
        cw, ch = int(canvas["width"]), int(canvas["height"])
        x = (cw - thumb.shape[1]) // 2
        y = (ch - thumb.shape[0]) // 2
        canvas.create_image(x, y, anchor="nw", image=photo)
        return x, y, scale

    def refresh_original(self):
        if self.original_rgb is not None:
            self._orig_x, self._orig_y, self._orig_scale = self._draw(
                self.orig_canvas, self.original_rgb)

    def refresh_result(self):
        if self.current is not None:
            self._draw(self.result_canvas, self.current)
            self._update_info()

    def _update_info(self):
        info = io_utils.get_image_info(self.current, self.filepath)
        text = "  •  ".join(f"{k}: {v}" for k, v in info.items())
        self.info_label.config(text=text)

    def _push_history(self):
        if self.current is not None:
            self.history.append(self.current.copy())
            if len(self.history) > 15:
                self.history.pop(0)

    def _set_result(self, array, push=True):
        if push:
            self._push_history()
        self.current = array
        self.refresh_result()

    # ------------------------------------------------------------------ #
    # File operations
    # ------------------------------------------------------------------ #
    def upload_image(self):
        path = filedialog.askopenfilename(
            filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.tiff *.webp")])
        if not path:
            return
        try:
            arr = io_utils.load_image(path)
        except Exception as exc:
            messagebox.showerror("Error", f"Could not load image:\n{exc}")
            return
        self.filepath = path
        self.original_rgb = arr
        self.history = []
        self.current = arr.copy()
        self.refresh_original()
        self.refresh_result()
        self._log(f"Loaded '{os.path.basename(path)}'")

    def save_result(self):
        if self.current is None:
            messagebox.showinfo("Nothing to save", "There is no result yet.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg"), ("Bitmap", "*.bmp")])
        if not path:
            return
        io_utils.save_image(self.current, path)
        self._log(f"Saved result to '{path}'")

    def undo(self):
        if not self.history:
            self._log("Nothing to undo.")
            return
        self.current = self.history.pop()
        self.refresh_result()
        self._log("Undid last operation.")

    def reset_image(self):
        if self.original_rgb is None:
            return
        self.history = []
        self.current = self.original_rgb.copy()
        self.refresh_result()
        self._log("Reset to original image.")

    # ------------------------------------------------------------------ #
    # Guard / helpers
    # ------------------------------------------------------------------ #
    def _require_image(self):
        if self.current is None:
            messagebox.showinfo("No image", "Please upload an image first.")
            return False
        return True

    def _current_gray(self):
        """Return a grayscale version of the current working image."""
        if self.current.ndim == 2:
            return self.current
        return basic.to_grayscale(self.current)

    # ------------------------------------------------------------------ #
    # Point operations
    # ------------------------------------------------------------------ #
    def op_grayscale(self):
        if not self._require_image():
            return
        gray = self._current_gray()
        self._set_result(gray)
        self._log("Converted to grayscale.")

    def op_binary(self):
        if not self._require_image():
            return
        gray = self._current_gray()
        binary, thr = basic.to_binary(gray)
        ev = basic.evaluate_average_threshold(gray, thr)
        self._set_result(binary)
        self._log(f"Binary conversion: average threshold = {thr:.2f}")
        self._log(f"  Optimal threshold (reference) = {ev['optimal_threshold']}, "
                   f"quality ratio = {ev['quality_ratio']}")
        self._log(f"  {ev['verdict']}")

    # ------------------------------------------------------------------ #
    # Geometric transformations
    # ------------------------------------------------------------------ #
    def op_translate(self):
        if not self._require_image():
            return
        vals = ask_params(self.root, "Translate", [
            ("tx", "Shift X (px)", "float", 10),
            ("ty", "Shift Y (px)", "float", 10),
        ], self.colors)
        if not vals:
            return
        M = geometric.translation_matrix(vals["tx"], vals["ty"])
        result = geometric.apply_affine(self.current, M)
        self._set_result(result)
        self._log(f"Translated by ({vals['tx']}, {vals['ty']}).")

    def op_scale(self):
        if not self._require_image():
            return
        vals = ask_params(self.root, "Scale", [
            ("sx", "Scale X", "float", 1.5),
            ("sy", "Scale Y", "float", 1.5),
        ], self.colors)
        if not vals:
            return
        h, w = self.current.shape[:2]
        M = geometric.scaling_matrix(vals["sx"], vals["sy"])
        out_size = (max(1, int(w * vals["sx"])), max(1, int(h * vals["sy"])))
        result = geometric.apply_affine(self.current, M, out_size=out_size)
        self._set_result(result)
        self._log(f"Scaled by ({vals['sx']}, {vals['sy']}).")

    def op_rotate(self):
        if not self._require_image():
            return
        vals = ask_params(self.root, "Rotate", [
            ("angle", "Angle (degrees)", "float", 30),
        ], self.colors)
        if not vals:
            return
        h, w = self.current.shape[:2]
        M = geometric.rotation_matrix(vals["angle"], cx=w / 2, cy=h / 2)
        result = geometric.apply_affine(self.current, M)
        self._set_result(result)
        self._log(f"Rotated by {vals['angle']}°.")

    def op_shear_x(self):
        if not self._require_image():
            return
        vals = ask_params(self.root, "Shear X", [
            ("shx", "Shear factor X", "float", 0.3),
        ], self.colors)
        if not vals:
            return
        M = geometric.shear_x_matrix(vals["shx"])
        result = geometric.apply_affine(self.current, M)
        self._set_result(result)
        self._log(f"Applied X shear = {vals['shx']}.")

    def op_shear_y(self):
        if not self._require_image():
            return
        vals = ask_params(self.root, "Shear Y", [
            ("shy", "Shear factor Y", "float", 0.3),
        ], self.colors)
        if not vals:
            return
        M = geometric.shear_y_matrix(vals["shy"])
        result = geometric.apply_affine(self.current, M)
        self._set_result(result)
        self._log(f"Applied Y shear = {vals['shy']}.")

    # -- crop (interactive drag-select on the Original canvas) --
    def _crop_start(self, event):
        if self.original_rgb is None:
            return
        self.crop_start = (event.x, event.y)
        if self.crop_rect_id:
            self.orig_canvas.delete(self.crop_rect_id)
            self.crop_rect_id = None

    def _crop_drag(self, event):
        if self.crop_start is None:
            return
        if self.crop_rect_id:
            self.orig_canvas.delete(self.crop_rect_id)
        x0, y0 = self.crop_start
        self.crop_rect_id = self.orig_canvas.create_rectangle(
            x0, y0, event.x, event.y, outline=self.colors["accent2"], width=2)

    def _crop_end(self, event):
        if self.crop_start is None or self.original_rgb is None:
            return
        x0, y0 = self.crop_start
        x1, y1 = event.x, event.y
        ox, oy, scale = self._orig_x, self._orig_y, self._orig_scale
        ix0 = int((min(x0, x1) - ox) / scale)
        iy0 = int((min(y0, y1) - oy) / scale)
        ix1 = int((max(x0, x1) - ox) / scale)
        iy1 = int((max(y0, y1) - oy) / scale)
        self.crop_box = (ix0, iy0, ix1, iy1)
        self.crop_start = None
        self._log(f"Selected crop region: {self.crop_box} (click 'Crop Selection' to apply)")

    def op_crop(self):
        if not self._require_image():
            return
        if not self.crop_box:
            messagebox.showinfo("No selection",
                                 "Drag a rectangle on the ORIGINAL image first.")
            return
        try:
            x0, y0, x1, y1 = self.crop_box
            result = geometric.crop(self.current, x0, y0, x1, y1)
        except Exception as exc:
            messagebox.showerror("Crop failed", str(exc))
            return
        self._set_result(result)
        self._log(f"Cropped region {self.crop_box}.")
        if self.orig_canvas.find_withtag("all"):
            self.orig_canvas.delete(self.crop_rect_id) if self.crop_rect_id else None
        self.crop_rect_id = None
        self.crop_box = None

    # ------------------------------------------------------------------ #
    # Interpolation / resize
    # ------------------------------------------------------------------ #
    def op_resize(self):
        if not self._require_image():
            return
        h, w = self.current.shape[:2]
        vals = ask_params(self.root, "Resize", [
            ("width", "New width (px)", "int", w * 2),
            ("height", "New height (px)", "int", h * 2),
            ("method", "Method", "choice", (["nearest", "bilinear", "bicubic"], "bilinear")),
        ], self.colors)
        if not vals:
            return
        result = interpolation.resize(self.current, vals["width"], vals["height"], vals["method"])
        self._set_result(result)
        self._log(f"Resized to {vals['width']}x{vals['height']} using {vals['method']} interpolation.")

    # ------------------------------------------------------------------ #
    # Histogram
    # ------------------------------------------------------------------ #
    def op_show_histogram(self):
        if not self._require_image():
            return
        gray = self._current_gray()
        hist = histogram.compute_histogram(gray)
        self._show_histogram_window(hist)

    def _show_histogram_window(self, hist, title="Histogram"):
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

        win = tk.Toplevel(self.root)
        win.title(title)
        win.configure(bg=self.colors["panel"])
        fig = Figure(figsize=(6, 4), dpi=100)
        ax = fig.add_subplot(111)
        ax.bar(np.arange(256), hist, width=1.0, color="#4fd1c5")
        ax.set_xlabel("Intensity level")
        ax.set_ylabel("Pixel count")
        ax.set_title(title)
        canvas = FigureCanvasTkAgg(fig, master=win)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)

    def op_evaluate_histogram(self):
        if not self._require_image():
            return
        gray = self._current_gray()
        hist = histogram.compute_histogram(gray)
        ev = histogram.evaluate_histogram(hist)
        self._log(f"Histogram mean={ev['mean']}, std={ev['std_dev']}, "
                   f"levels used={ev['levels_used']}/256")
        self._log(f"  {ev['verdict']}")

    def op_equalize(self):
        if not self._require_image():
            return
        gray = self._current_gray()
        eq = histogram.histogram_equalization(gray)
        self._set_result(eq)
        self._log("Applied histogram equalization.")
        hist_before = histogram.compute_histogram(gray)
        hist_after = histogram.compute_histogram(eq)
        self._show_histogram_window(hist_before, "Before Equalization")
        self._show_histogram_window(hist_after, "After Equalization")

    # ------------------------------------------------------------------ #
    # Filtering
    # ------------------------------------------------------------------ #
    def op_gaussian(self):
        if not self._require_image():
            return
        gray = self._current_gray()
        self._run_async("Gaussian filter (19x19)",
                         lambda: filters.gaussian_filter(gray, size=19, sigma=3),
                         lambda res: (self._set_result(res)))

    def op_median(self):
        if not self._require_image():
            return
        gray = self._current_gray()
        self._run_async("Median filter (7x7)",
                         lambda: filters.median_filter(gray, size=7),
                         lambda res: (self._set_result(res)))

    def op_laplacian(self):
        if not self._require_image():
            return
        gray = self._current_gray()
        self._set_result(filters.laplacian_filter(gray))
        self._log("Applied Laplacian filter.")

    def op_sobel(self):
        if not self._require_image():
            return
        gray = self._current_gray()
        self._set_result(filters.sobel_filter(gray))
        self._log("Applied Sobel filter.")

    def op_gradient(self):
        if not self._require_image():
            return
        gray = self._current_gray()
        self._set_result(filters.gradient_filter(gray))
        self._log("Applied gradient filter.")

    # ------------------------------------------------------------------ #
    # Compression
    # ------------------------------------------------------------------ #
    def _compression_source(self):
        """Downscale to keep the from-scratch codecs snappy in a GUI demo."""
        gray = self._current_gray()
        h, w = gray.shape
        max_dim = 160
        if max(h, w) > max_dim:
            scale = max_dim / max(h, w)
            gray = interpolation.resize(gray, max(1, int(w * scale)),
                                         max(1, int(h * scale)), "bilinear")
        return gray

    def op_compress(self):
        if not self._require_image():
            return
        name = self.compression_var.get()
        enc, dec = REGISTRY[name]
        gray = self._compression_source()

        def work():
            payload, bits, info = enc(gray)
            recon = dec(payload, gray.shape)
            return gray, payload, bits, info, recon

        def done(result):
            gray_used, payload, bits, info, recon = result
            orig_bits = gray_used.size * 8
            ratio = orig_bits / bits if bits > 0 else float("inf")
            lossless = np.array_equal(recon, gray_used)
            mse = float(np.mean((recon.astype(float) - gray_used.astype(float)) ** 2))
            self._log(f"[{name}] on {gray_used.shape[1]}x{gray_used.shape[0]} preview: "
                       f"{orig_bits} -> {bits} bits (ratio {ratio:.2f}x), "
                       f"{'lossless' if lossless else f'lossy, MSE={mse:.2f}'}")
            for k, v in info.items():
                self._log(f"    {k}: {v}")
            self._set_result(recon)

        self._run_async(f"Compressing with {name}", work, done)

    def op_compress_all(self):
        if not self._require_image():
            return
        gray = self._compression_source()

        def work():
            rows = []
            for name, (enc, dec) in REGISTRY.items():
                payload, bits, info = enc(gray)
                kb = bits/8192
                recon = dec(payload, gray.shape)
                orig_bits = gray.size * 8
                ratio = orig_bits / bits if bits > 0 else float("inf")
                lossless = np.array_equal(recon, gray)
                mse = float(np.mean((recon.astype(float) - gray.astype(float)) ** 2))
                rows.append((name, kb, ratio, lossless, mse))
            return rows

        def done(rows):
            rows.sort(key=lambda x: x[1])
            
            self._log(f"--- Compression comparison on {gray.shape[1]}x{gray.shape[0]} preview ---")
            self._log(f"{'Method':32s}{'Size (KB)':>10s}{'Ratio':>8s}{'Lossless':>10s}{'MSE':>8s}")
            for name, kb, ratio, lossless, mse in rows:
                self._log(f"{name:32s}{kb:10.2f}{ratio:8.2f}{str(lossless):>10s}{mse:8.2f}")

        self._run_async("Comparing all compression methods", work, done)


def main():
    root = tk.Tk()
    app = ImageApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
