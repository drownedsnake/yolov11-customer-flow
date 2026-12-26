"""Local desktop entry point for one video. Tk widgets stay on the main thread."""

import json
import math
import os
import subprocess
import sys
import threading
import time
import tkinter as tk
from datetime import datetime
from pathlib import Path
from queue import Empty, Queue
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageTk
from onnxruntime import get_available_providers


INK, MUTED, PAPER = "#152338", "#52647a", "#f2f5f9"
GREEN, ORANGE = "#5cf0be", "#ffc179"
FONT = "Microsoft YaHei UI" if sys.platform == "win32" else "sans-serif"


ACTIVE_MODEL = Path(__file__).resolve().parent / "models" / "active.json"


def remember_model(path):
    if path is None:
        ACTIVE_MODEL.unlink(missing_ok=True)
        return
    ACTIVE_MODEL.parent.mkdir(parents=True, exist_ok=True)
    tmp = ACTIVE_MODEL.with_suffix(".tmp")
    tmp.write_text(json.dumps({"model": str(Path(path).resolve())}, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, ACTIVE_MODEL)


def last_model():
    try:
        path = Path(json.loads(ACTIVE_MODEL.read_text(encoding="utf-8"))["model"])
        if path.is_absolute() and path.suffix.lower() == ".onnx" and path.is_file():
            return str(path)
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return None


def fit(width, height, canvas_w, canvas_h):
    """Return the displayed image rectangle, excluding letterboxing."""
    ratio = min(canvas_w / width, canvas_h / height)
    w, h = max(2, round(width * ratio)), max(2, round(height * ratio))
    return (canvas_w - w) // 2, (canvas_h - h) // 2, w, h


def read_first(path):
    capture = cv2.VideoCapture(str(path))
    try:
        ok, frame = capture.read()
        if not ok or min(frame.shape[:2]) < 2:
            raise ValueError("无法读取视频首帧，请检查文件和编码格式。")
        return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        capture.release()


def analyze(options, messages):
    """Send at most one pending preview to Tk, even on very fast videos."""
    last = 0.0

    def preview(frame, current, total, forward, reverse):
        nonlocal last
        now = time.monotonic()
        if not messages.empty() or now - last < 0.1:
            return
        last = now
        scale = min(1152 / frame.shape[1], 720 / frame.shape[0])
        if scale < 1:
            frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        messages.put(("preview", image, current, total, forward, reverse))

    try:
        from flow import analyze_video, write_report

        options = options.copy()
        output = options.pop("output")
        result = analyze_video(**options, progress=preview)
        try:
            write_report([result], output, options["stop"])
        except OSError as exc:
            messages.put(("save_error", result, str(exc)))
        else:
            messages.put(("done", result))
    except InterruptedError:
        messages.put(("cancelled",))
    except Exception as exc:
        messages.put(("error", str(exc) or type(exc).__name__))


class App:
    def __init__(self, root):
        self.root = root
        root.title("Flow26  ·  本地客流分析与训练")
        root.geometry(f"{min(1120, root.winfo_screenwidth()-40)}x{min(720, root.winfo_screenheight()-90)}")
        root.minsize(860, 570)
        root.configure(bg=PAPER)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.video = self.weights = self.first = self.preview = None
        self.points = []
        self.running = self.closing = False
        self.controls = []
        self.messages = Queue()

        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure(".", font=(FONT, -14), foreground=INK, background=PAPER)
        style.configure("TButton", padding=(10, 7), background="#dfe7f1", borderwidth=0)
        style.map("TButton", background=[("active", "#cfdeed")])
        for name, color, hover in (("Go", "#136752", "#095541"), ("Stop", "#ab3d34", "#812b23")):
            style.configure(name + ".TButton", foreground="white", background=color, padding=11)
            style.map(name + ".TButton", background=[("disabled", "#c4d0dd"), ("active", hover)])
        style.configure("TProgressbar", background="#168565", troughcolor="#dce3ec", borderwidth=0)

        header = tk.Frame(root, bg=PAPER)
        header.pack(fill="x", padx=22, pady=(17, 13))
        ttk.Label(header, text="客流计数", font=(FONT, -23, "bold")).pack(side="left")
        self.button(header, "选择视频", self.choose_video).pack(side="right")
        self.button(header, "视频训练", self.open_trainer).pack(side="right", padx=(0, 8))
        self.title = ttk.Label(header, text="本地视频分析", foreground=MUTED, width=25)
        self.title.pack(side="left", padx=20, fill="x", expand=True)

        panel = tk.Frame(root, bg=PAPER, width=255)
        panel.pack(side="right", padx=(0, 22), pady=(0, 16), fill="y")
        self.action = ttk.Button(panel, text="开始检测", style="Go.TButton", command=self.toggle)
        self.action.pack(side="bottom", fill="x")
        self.folder = ttk.Button(panel, text="打开结果目录", command=self.open_folder, state="disabled")
        self.folder.pack(side="bottom", fill="x", pady=8)
        ttk.Label(panel, text="检测设置", font=(FONT, -17, "bold")).pack(anchor="w", pady=(4, 10))
        self.model = ttk.Label(panel, text="Flow26n  ·  行人专用", width=26, foreground=MUTED)
        self.model.pack(anchor="w")
        buttons = tk.Frame(panel, bg=PAPER)
        buttons.pack(fill="x", pady=(7, 14))
        self.button(buttons, "选择 ONNX", self.choose_model).pack(side="left")
        self.button(buttons, "恢复默认", self.reset_model).pack(side="right")

        devices = ["CPU"]
        if "CUDAExecutionProvider" in get_available_providers():
            devices.append("CUDA")
        self.device = self.field(panel, "计数设备", "CPU", devices)
        self.anchor = self.field(panel, "计数位置", "框中心", ["框中心", "脚点"])
        self.conf = self.field(panel, "置信度", "0.25")
        self.stride = self.field(panel, "帧间隔", "1")
        self.margin = self.field(panel, "缓冲带（像素）", "3")
        ttk.Label(panel, text="在画面上依次点击两个端点即可重新画线。箭头指向穿越后的那一侧。帧间隔设为 1 时逐帧检测。",
                  wraplength=226, foreground=MUTED).pack(anchor="w", pady=10)

        main = tk.Frame(root, bg=PAPER)
        main.pack(fill="both", expand=True, padx=(22, 20), pady=(0, 16))
        strip = tk.Frame(main, bg=INK)
        strip.pack(fill="x")
        self.counts = []
        for label, color in (("正向", GREEN), ("反向", ORANGE), ("过线合计", "white")):
            item = tk.Label(strip, bg=INK, fg=color, font=(FONT, -18, "bold"), pady=10)
            item.pack(side="left", expand=True)
            self.counts.append((label, item))
        self.set_counts(0, 0)
        tools = tk.Frame(main, bg=PAPER)
        tools.pack(side="bottom", fill="x", pady=(9, 0))
        self.swap = self.button(tools, "交换方向", lambda: self.set_points(self.points[::-1]))
        self.swap.pack(side="left")
        self.clear = self.button(tools, "清除", lambda: self.set_points([]))
        self.clear.pack(side="left", padx=8)
        self.center = self.button(tools, "恢复中线", self.center_line)
        self.center.pack(side="left")
        self.status = ttk.Label(tools, width=12, anchor="e", foreground=MUTED)
        self.status.pack(side="right", fill="x", expand=True)
        self.bar = ttk.Progressbar(main, maximum=100)
        self.bar.pack(side="bottom", fill="x", pady=(8, 0))
        self.canvas = tk.Canvas(main, bg="#0d1625", width=1, height=1, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", self.render)
        self.canvas.bind("<Button-1>", self.click)
        self.set_points([])
        active = last_model()
        if active:
            self.use_model(active, remember=False)

    def button(self, parent, label, command):
        widget = ttk.Button(parent, text=label, command=command)
        self.controls.append(widget)
        return widget

    def field(self, panel, label, default, values=None):
        row = tk.Frame(panel, bg=PAPER)
        row.pack(fill="x", pady=5)
        ttk.Label(row, text=label).pack(side="left")
        var = tk.StringVar(value=default)
        if values:
            widget = ttk.Combobox(row, textvariable=var, values=values, width=9, state="readonly")
        else:
            widget = ttk.Entry(row, textvariable=var, width=11)
        widget.pack(side="right", ipady=3)
        self.controls.append(widget)
        return var

    def open_trainer(self):
        from training_ui import open_training
        open_training(self.root, self.use_model, self.weights)

    def use_model(self, path, remember=True):
        self.weights = path
        name = "Flow26n  ·  行人专用"
        if path:
            p = Path(path)
            name = f"训练版 · {p.parents[2].name[:15]}" if p.name == "best.onnx" and len(p.parents) > 2 else p.name
        self.model.configure(text=name)
        if remember:
            try:
                remember_model(path)
            except OSError as exc:
                messagebox.showwarning("仅本次生效", f"无法保存启动设置。{exc}", parent=self.root)

    def choose_model(self):
        path = filedialog.askopenfilename(title="选择本地检测模型", filetypes=[("ONNX", "*.onnx")])
        if path:
            from detector import get_detector
            try:
                get_detector(path)
            except Exception as exc:
                messagebox.showerror("无法加载模型", str(exc), parent=self.root)
                return
            self.use_model(path)

    def reset_model(self):
        self.use_model(None)

    def choose_video(self):
        path = filedialog.askopenfilename(
            title="选择视频", filetypes=[("视频", "*.mp4 *.mov *.avi *.mkv *.m4v"), ("所有文件", "*.*")]
        )
        if not path:
            return
        try:
            self.first = read_first(path)
        except (ValueError, cv2.error) as exc:
            messagebox.showerror("视频打开失败", str(exc))
            return
        self.video = Path(path)
        self.title.configure(text=f"{self.first.width} × {self.first.height}    {self.video.name}")
        self.folder.state(["disabled"])
        self.center_line()

    def center_line(self):
        w, h = self.first.size
        self.set_points([(0, h // 2), (w - 1, h // 2)])

    def set_counts(self, forward, reverse):
        for (label, widget), number in zip(self.counts, (forward, reverse, forward + reverse)):
            widget.configure(text=f"{label}  {number:,}")

    def set_points(self, points):
        self.points = points
        self.preview = None
        self.bar["value"] = 0
        self.set_counts(0, 0)
        self.status.configure(text=["点击起点", "点击终点", "准备就绪"][len(points)] if self.video else "")
        self.enable_controls()
        self.render()

    def enable_controls(self):
        for widget in self.controls:
            widget.state(["disabled" if self.running else "!disabled"])
        for widget, ready in ((self.center, self.video), (self.clear, self.points), (self.swap, len(self.points) == 2)):
            if not ready:
                widget.state(["disabled"])
        self.action.state(["!disabled" if len(self.points) == 2 else "disabled"])
        self.canvas.configure(cursor="arrow" if self.running else ("crosshair" if self.video else "hand2"))

    def click(self, event):
        if self.running:
            return
        if not self.video:
            self.choose_video()
            return
        x, y, w, h = self.rect
        if x <= event.x < x + w and y <= event.y < y + h:
            point = (round((event.x - x) * (self.first.width - 1) / (w - 1)),
                     round((event.y - y) * (self.first.height - 1) / (h - 1)))
            if len(self.points) != 1:
                self.set_points([point])
            elif point != self.points[0]:
                self.set_points(self.points + [point])

    def render(self, event=None):
        canvas = self.canvas
        cw, ch = canvas.winfo_width(), canvas.winfo_height()
        canvas.delete("all")
        if self.first is None:
            canvas.create_text(cw / 2, ch / 2 - 16, text="点击选择视频", font=(FONT, -21, "bold"), fill="white")
            canvas.create_text(cw / 2, ch / 2 + 21, text="MP4   /   AVI   /   MOV   /   MKV",
                               font=(FONT, -13), fill="#a3b6cd")
            return
        fw, fh = self.first.size
        x, y, w, h = self.rect = fit(fw, fh, cw, ch)
        image = self.preview if self.preview is not None else self.first
        self.photo = ImageTk.PhotoImage(image.resize((w, h), Image.Resampling.BILINEAR))
        canvas.create_image(x, y, image=self.photo, anchor="nw")
        if self.preview is not None:
            return
        coords = [(x + px * (w - 1) / (fw - 1), y + py * (h - 1) / (fh - 1)) for px, py in self.points]
        for px, py in coords:
            canvas.create_oval(px-5, py-5, px+5, py+5, fill="white", outline=INK, width=2)
        if len(coords) == 2:
            (a, b), (c, d) = coords
            canvas.create_line(a, b, c, d, fill=INK, width=5)
            canvas.create_line(a, b, c, d, fill="white", width=2)
            mid_x, mid_y = (a+c)/2, (b+d)/2
            length = math.hypot(c-a, d-b)
            for sign, label, color in ((1, "正向", GREEN), (-1, "反向", ORANGE)):
                dx, dy = sign * (b-d) / length, sign * (c-a) / length
                canvas.create_line(mid_x, mid_y, mid_x+dx*36, mid_y+dy*36,
                                   fill=color, arrow="last", width=3)
                tx = max(23, min(cw - 23, mid_x + dx*56))
                ty = max(13, min(ch - 13, mid_y + dy*56))
                canvas.create_rectangle(tx-22, ty-12, tx+22, ty+12, fill=INK, outline="")
                canvas.create_text(tx, ty, text=label, fill=color, font=(FONT, -13, "bold"))

    def toggle(self):
        if self.running:
            self.stop.set()
            self.action.state(["disabled"])
            self.status.configure(text="正在停止…")
            return
        try:
            confidence, stride, margin = float(self.conf.get()), int(self.stride.get()), float(self.margin.get())
            if not (0 < confidence <= 1 and stride >= 1 and math.isfinite(margin) and margin >= 0):
                raise ValueError
        except ValueError:
            messagebox.showerror("检查检测设置", "置信度应大于 0 且不超过 1，帧间隔为正整数，缓冲带不能为负数。")
            return
        default = Path.cwd() / "outputs"
        try:
            default.mkdir(exist_ok=True)
        except OSError:
            default = Path.home()
        output = filedialog.asksaveasfilename(
            title="保存客流统计表", initialdir=str(default), defaultextension=".xlsx",
            initialfile=f"{self.video.stem}_{datetime.now():%Y%m%d_%H%M%S}.xlsx", filetypes=[("Excel", "*.xlsx")]
        )
        if not output:
            return
        if Path(output).suffix.lower() != ".xlsx":
            messagebox.showerror("检查保存位置", "请选择扩展名为 .xlsx 的文件。")
            return
        self.output = Path(output)
        if self.output.suffix.lower() != ".xlsx":
            messagebox.showerror("检查文件名", "结果文件应以 .xlsx 结尾。")
            return
        self.stop = threading.Event()
        options = dict(video=str(self.video), line=(*self.points[0], *self.points[1]), weights=self.weights,
                       output=output, device=self.device.get().lower(), confidence=confidence, skip_frames=stride,
                       anchor="foot" if self.anchor.get() == "脚点" else "center", margin=margin, stop=self.stop)
        self.running = True
        self.folder.state(["disabled"])
        self.set_points(self.points)
        self.action.configure(text="停止检测", style="Stop.TButton")
        self.status.configure(text="正在加载模型…")
        threading.Thread(target=analyze, args=(options, self.messages), daemon=True).start()
        self.root.after(50, self.poll)

    def poll(self):
        try:
            kind, *data = self.messages.get_nowait()
        except Empty:
            self.root.after(50, self.poll)
            return
        if kind == "preview":
            self.preview, current, total, forward, reverse = data
            self.set_counts(forward, reverse)
            if not self.stop.is_set():
                self.bar["value"] = min(100, current * 100 / total) if total else 0
                self.status.configure(text=f"{current:,} / {total:,} 帧" if total else f"{current:,} 帧")
                self.render()
            self.root.after(50, self.poll)
            return

        if self.closing:
            self.root.destroy()
            return
        self.running = False
        self.action.configure(text="开始检测", style="Go.TButton")
        self.set_points(self.points)
        if kind == "save_error":
            # Keep the completed counts in memory if Excel locked the file.
            from flow import write_report

            error = data[1]
            while messagebox.askretrycancel("无法保存结果", f"{error}\n请关闭已打开的表格，或点击重试另存到其他位置。"):
                path = filedialog.asksaveasfilename(title="另存客流统计表", defaultextension=".xlsx",
                                                    filetypes=[("Excel", "*.xlsx")])
                if not path:
                    break
                try:
                    write_report([data[0]], path)
                except (OSError, ValueError) as exc:
                    error = str(exc)
                    continue
                self.output = Path(path)
                kind = "done"
                break
            if kind != "done":
                self.set_counts(data[0]["forward"], data[0]["reverse"])
                self.status.configure(text="结果未保存")
                return
        if kind == "done":
            result = data[0]
            self.set_counts(result["forward"], result["reverse"])
            self.bar["value"] = 100
            self.status.configure(text=f"已保存  ·  处理 {result['processed_frames']:,} 帧")
            self.folder.state(["!disabled"])
        elif kind == "error":
            self.status.configure(text="检测失败")
            messagebox.showerror("检测失败", data[0])
        else:
            self.status.configure(text="检测已停止")

    def open_folder(self):
        folder = str(self.output.parent)
        try:
            if sys.platform == "win32":
                os.startfile(folder)
            else:
                subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", folder])
        except OSError:
            messagebox.showinfo("结果目录", folder)

    def close(self):
        trainer = getattr(self.root, "training_window", None)
        if trainer and trainer.winfo_exists():
            trainer.lift()
            trainer.focus_set()
            return
        if self.closing:
            return
        if self.running and not messagebox.askyesno("退出", "是否停止当前检测并退出？"):
            return
        # Tk may process a finished job while the confirmation dialog is up.
        if self.running:
            self.closing = True
            self.toggle()
        else:
            self.root.destroy()


if __name__ == "__main__":
    window = tk.Tk()
    App(window)
    window.mainloop()
