"""Local video import, person-box review and YOLO training in one Tk window."""

import os
import threading
import tkinter as tk
from pathlib import Path
from queue import Empty, Queue
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

from local_app import FONT, GREEN, INK, MUTED, ORANGE, PAPER, fit
from video_dataset import extract_videos, list_samples, save_labels


def open_training(root, on_ready, weights=None):
    existing = getattr(root, "training_window", None)
    if existing and existing.winfo_exists():
        existing.lift()
        return existing
    window = tk.Toplevel(root)
    root.training_window = window
    window.transient(root)
    Training(window, on_ready, weights)
    window.wait_visibility()
    window.grab_set()
    return window


def run_task(task, project, options, stop, events):
    """Only this worker reads whole projects, extracts frames or runs training."""
    def log(text):
        events.put(("log", str(text)))

    try:
        if task == "train":
            from train_local import train_project

            path = train_project(project, **options, progress=log, stop=stop)
            events.put(("model", str(path)))
            return
        if task == "extract":
            try:
                samples = extract_videos(project, **options, progress=log, stop=stop)
            except InterruptedError:
                log("已停止导入，已保存的样本仍可审核。")
                samples = list_samples(project)
            except Exception:
                # Keep frames already persisted from this or earlier videos.
                events.put(("samples", list_samples(project)))
                raise
        else:
            samples = list_samples(project)
        events.put(("samples", samples))
        events.put(("done", None))
    except InterruptedError:
        events.put(("done", "已停止训练。"))
    except Exception as exc:
        events.put(("error", str(exc) or type(exc).__name__))


class Training:
    def __init__(self, window, on_ready, weights):
        self.win, self.on_ready, self.weights = window, on_ready, weights
        self.project = self.image = self.drag = self.task = None
        self.samples, self.boxes, self.history = [], [], []
        self.index = self.reviewed = 0
        self.events = Queue()
        self.closing = False
        self.controls = []
        window.title("客流计数  ·  本地模型训练")
        window.geometry(f"{min(1180, window.winfo_screenwidth()-36)}x{min(760, window.winfo_screenheight()-84)}")
        window.minsize(800, 520)
        window.configure(bg=PAPER)
        window.protocol("WM_DELETE_WINDOW", self.close)

        header = ttk.Frame(window)
        header.pack(fill="x", padx=16, pady=12)
        ttk.Label(header, text="本地模型训练", font=(FONT, -21, "bold")).pack(side="left")
        self.button(header, "新建 / 打开项目", self.choose_project).pack(side="right")
        if os.name == "nt":
            self.button(header, "显卡训练环境", self.setup_gpu).pack(side="right", padx=(0, 8))
        self.path = tk.StringVar(value="选择独立文件夹，保存样本、标注和模型")
        ttk.Entry(header, textvariable=self.path, state="readonly").pack(side="left", fill="x", expand=True, padx=16)
        self.settings(window)
        self.editor(window)
        model = Path(weights).name if weights else "Flow26n"
        self.log(f"预标注模型 · {model}    选择多个视频即可自动抽帧。")
        self.refresh()

    def button(self, parent, title, command, **kwargs):
        button = ttk.Button(parent, text=title, command=command, **kwargs)
        self.controls.append(button)
        return button

    def field(self, panel, label, default, choices=None):
        row = ttk.Frame(panel)
        row.pack(fill="x", pady=3)
        ttk.Label(row, text=label).pack(side="left")
        value = tk.StringVar(value=default)
        if choices:
            entry = ttk.Combobox(row, values=choices, state="readonly", width=8, textvariable=value)
        else:
            entry = ttk.Entry(row, width=10, textvariable=value)
        entry.pack(side="right", ipady=2)
        self.controls.append(entry)
        return value

    def setup_gpu(self):
        script = Path(__file__).resolve().with_name("enable-gpu.cmd")
        if (script.parent / "gpu" / "ready").is_file():
            messagebox.showinfo("显卡训练", "已安装 NVIDIA 训练环境。训练时选择 auto 或 cuda。", parent=self.win)
        elif messagebox.askyesno("启用 NVIDIA 训练",
              "CPU 训练已内置。安装显卡训练组件需联网下载数 GB，请预留 12 GB 空间并确保已安装 NVIDIA 驱动。继续吗？",
              parent=self.win):
            try:
                os.startfile(str(script))
                self.log("请等安装窗口提示成功后再使用显卡训练。")
            except OSError as exc:
                messagebox.showerror("无法启动安装程序", str(exc), parent=self.win)

    def settings(self, window):
        panel = ttk.Frame(window)
        panel.pack(side="right", fill="y", padx=(0, 16), pady=(0, 14))
        self.action = ttk.Button(panel, text="开始训练", style="Go.TButton", command=self.toggle)
        self.action.pack(side="bottom", fill="x")
        ttk.Label(panel, text="视频采样", font=(FONT, -17, "bold")).pack(anchor="w")
        ttk.Label(panel, text="自动从片头到片尾均匀抽帧", foreground=MUTED).pack(anchor="w", pady=5)
        self.limit = self.field(panel, "每段上限（张）", "300")
        self.button(panel, "导入视频并预标注", self.import_videos).pack(fill="x", pady=(6, 12))
        ttk.Label(panel, text="训练设置", font=(FONT, -17, "bold")).pack(anchor="w", pady=(0, 4))
        self.epochs = self.field(panel, "训练轮数", "30")
        self.imgsz = self.field(panel, "图像尺寸", "640")
        self.batch = self.field(panel, "批大小", "4")
        self.device = self.field(panel, "运算设备", "auto", ("auto", "cpu", "cuda"))
        self.include = tk.BooleanVar(value=False)
        check = ttk.Checkbutton(panel, text="同时使用未审核的预标注", variable=self.include)
        check.pack(anchor="w", pady=(7, 4))
        self.controls.append(check)
        ttk.Label(panel, text="默认仅用已确认帧。至少需要 4 张不同画面，其中应包含行人。",
                  foreground=MUTED, wraplength=212).pack(anchor="w")

    def editor(self, window):
        left = ttk.Frame(window)
        left.pack(fill="both", expand=True, padx=16, pady=(0, 14))
        bar = tk.Frame(left, bg=INK, padx=10, pady=8)
        bar.pack(fill="x")
        self.counter = tk.Label(bar, bg=INK, fg=GREEN, font=(FONT, -15, "bold"))
        self.counter.pack(side="right")
        self.caption = tk.Label(bar, bg=INK, width=1, anchor="w", fg="white", font=(FONT, -14))
        self.caption.pack(side="left", expand=True, fill="x")
        logbox = ttk.Frame(left)
        logbox.pack(side="bottom", fill="x", pady=(8, 0))
        self.output = tk.Text(logbox, height=3, width=1, bg="#e5ecf4", fg=INK, font=(FONT, -13),
                              relief="flat", padx=7, pady=5, state="disabled", wrap="char")
        scroll = ttk.Scrollbar(logbox, command=self.output.yview)
        scroll.pack(side="right", fill="y")
        self.output.configure(yscrollcommand=scroll.set)
        self.output.pack(fill="x", expand=True)
        nav = ttk.Frame(left)
        nav.pack(side="bottom", fill="x")
        actions = [
            ("上一帧", lambda: self.move(-1)), ("下一帧", lambda: self.move(1)),
            ("找待审", self.next_pending), ("撤销", self.undo), ("清空", lambda: self.edit([])),
            ("确认并下一帧", self.confirm),
        ]
        self.buttons = []
        style = ttk.Style(window)
        for name in ("Review.TButton", "Review.Go.TButton"):
            style.configure(name, padding=(6, 7))
        for i, (label, func) in enumerate(actions):
            button = self.button(nav, label, func, style="Review.Go.TButton" if i == 5 else "Review.TButton",
                                 width=0)
            button.pack(side="left", expand=True, fill="x", padx=(0 if not i else 4, 0))
            self.buttons.append(button)
        ttk.Label(left, text="左键拖框 · 右键删框 · Ctrl+Z 撤销 · ← → 切帧 · 回车确认（空帧也可确认）",
                  foreground=MUTED, font=(FONT, -13)).pack(side="bottom", pady=7, anchor="w")
        self.canvas = tk.Canvas(left, width=1, height=1, highlightthickness=0, bg="#0d1625")
        self.canvas.pack(fill="both", expand=True)
        for event, fn in (("<Configure>", self.draw), ("<Button-1>", self.press),
                          ("<B1-Motion>", self.motion), ("<ButtonRelease-1>", self.release),
                          ("<Button-3>", self.remove)):
            self.canvas.bind(event, fn)
        for key, button in zip(("Left", "Right", "u", "Control-z", "Delete", "Return"), self.buttons):
            self.canvas.bind(f"<{key}>", lambda event, b=button: b.invoke())

    def log(self, message):
        self.output.configure(state="normal")
        self.output.insert("end", message.rstrip() + "\n")
        self.output.delete("1.0", "end-400lines linestart")
        self.output.see("end")
        self.output.configure(state="disabled")

    def refresh(self):
        busy, count = bool(self.task), len(self.samples)
        for control in self.controls:
            control.state(["disabled" if busy else "!disabled"])
        if not busy:
            ready = (self.index > 0, self.index + 1 < count, self.reviewed < count,
                     self.history, self.boxes, self.image)
            for button, enabled in zip(self.buttons, ready):
                if not enabled:
                    button.state(["disabled"])
        self.action.configure(text="停止任务" if busy else "开始训练",
                              style="Stop.TButton" if busy else "Go.TButton")
        self.action.state(["!disabled" if busy or count else "disabled"])
        self.counter.configure(text=f"已确认 {self.reviewed} / {count}")
        self.canvas.configure(cursor="crosshair" if self.image and not busy else "arrow")
        title = "样本审核"
        if count:
            s = self.samples[self.index]
            state = "未保存" if self.dirty else ("已确认" if s["reviewed"] else "待审核")
            title = f"{self.index+1}/{count}  ·  {state}  ·  {len(self.boxes)} 个框  ·  第 {s['frame']} 帧   {s['video']}"
        self.caption.configure(text=title)

    @property
    def dirty(self):
        return bool(self.image and self.boxes != self.samples[self.index]["boxes"])

    def may_leave(self):
        if not self.dirty:
            return True
        answer = messagebox.askyesnocancel("标注尚未保存", "确认并保存当前帧的修改吗？\n选择“否”将丢弃修改。",
                                          parent=self.win)
        if answer is None:
            return False
        if answer:
            return self.save()
        self.show(self.index)
        return True

    def show(self, index):
        self.index, self.image, self.history, self.boxes = index, None, [], []
        if self.samples:
            sample = self.samples[index]
            try:
                with Image.open(sample["image"]) as image:
                    self.image = image.convert("RGB")
                self.boxes = list(sample["boxes"])
            except OSError as exc:
                self.log(f"样本读取失败 · {exc}")
        self.refresh()
        self.draw()
        self.canvas.focus_set()

    def move(self, step):
        target = self.index + step
        if 0 <= target < len(self.samples) and self.may_leave():
            self.show(target)

    def next_pending(self):
        if self.may_leave():
            n = len(self.samples)
            for step in range(1, n + 1):
                i = (self.index + step) % n
                if not self.samples[i]["reviewed"]:
                    self.show(i)
                    return

    def save(self):
        sample = self.samples[self.index]
        try:
            save_labels(self.project, sample["id"], self.boxes)
        except Exception as exc:
            messagebox.showerror("未能保存标注", str(exc), parent=self.win)
            return False
        self.reviewed += int(not sample["reviewed"])
        sample.update(boxes=list(self.boxes), reviewed=True)
        self.history.clear()
        self.refresh()
        self.draw()
        return True

    def confirm(self):
        if self.save():
            if self.index + 1 < len(self.samples):
                self.move(1)
            elif self.reviewed < len(self.samples):
                self.next_pending()
            else:
                self.log("全部标注已确认，可以开始训练。")

    def draw(self, event=None):
        self.drag = None
        c = self.canvas
        w, h = c.winfo_width(), c.winfo_height()
        c.delete("all")
        if not self.image:
            text = "无法显示样本" if self.samples else "导入视频，开始审核行人框"
            c.create_text(w/2, h/2, text=text, font=(FONT, -19, "bold"), fill="white")
            return
        x, y, width, height = self.rect = fit(*self.image.size, w, h)
        self.photo = ImageTk.PhotoImage(self.image.resize((width, height), Image.Resampling.BILINEAR))
        c.create_image(x, y, image=self.photo, anchor="nw")
        color = GREEN if self.samples[self.index]["reviewed"] and not self.dirty else ORANGE
        for a, b, d, e in self.boxes:
            c.create_rectangle(*self.screen(a, b), *self.screen(d, e), outline=color, width=2)

    def screen(self, px, py):
        x, y, w, h = self.rect
        return x + px*w/self.image.width, y + py*h/self.image.height

    def point(self, event, clamp=False):
        if self.task or not self.image:
            return None
        x, y, w, h = self.rect
        dx, dy = event.x - x, event.y - y
        if not clamp and not (0 <= dx <= w and 0 <= dy <= h):
            return None
        return min(w, max(dx, 0))*self.image.width/w, min(h, max(dy, 0))*self.image.height/h

    def press(self, event):
        self.canvas.focus_set()
        self.drag = self.point(event)

    def motion(self, event):
        if self.drag:
            self.canvas.delete("draft")
            self.canvas.create_rectangle(*self.screen(*self.drag), *self.screen(*self.point(event, True)),
                                         tags="draft", outline="white", dash=(5, 3), width=2)

    def release(self, event):
        if self.drag:
            x, y = self.drag
            a, b = self.point(event, True)
            self.drag = None
            self.canvas.delete("draft")
            if min(abs(x-a), abs(y-b)) >= 2:
                self.edit(self.boxes + [[min(x, a), min(y, b), max(x, a), max(y, b)]])

    def remove(self, event):
        point = self.point(event)
        if point:
            x, y = point
            hits = [((r-l)*(b-t), i) for i, (l, t, r, b) in enumerate(self.boxes) if l <= x <= r and t <= y <= b]
            if hits:
                _, index = min(hits)
                self.edit(self.boxes[:index] + self.boxes[index+1:])

    def edit(self, boxes):
        self.history.append(self.boxes)
        self.boxes = boxes
        self.refresh()
        self.draw()
        self.canvas.focus_set()

    def undo(self):
        if self.history:
            self.boxes = self.history.pop()
            self.refresh()
            self.draw()
            self.canvas.focus_set()

    def folder(self):
        return filedialog.askdirectory(parent=self.win, title="选择独立训练目录，可新建或打开已有项目",
                                       initialdir=self.project or str(Path.home()), mustexist=False)

    def choose_project(self):
        path = self.folder()
        if path and self.may_leave():
            self.start("open", path)

    def import_videos(self):
        try:
            limit = int(self.limit.get())
            if limit < 1:
                raise ValueError
        except ValueError:
            messagebox.showerror("检查抽帧设置", "每段上限应为正整数。", parent=self.win)
            return
        path = self.project or self.folder()
        if not path:
            return
        videos = filedialog.askopenfilenames(parent=self.win, title="选择一个或多个视频",
                                             filetypes=[("视频", "*.mp4 *.mkv *.mov *.avi *.m4v"), ("所有文件", "*.*")])
        if videos and self.may_leave():
            self.start("extract", path, videos=videos, interval=None, limit=limit, weights=self.weights)

    def toggle(self):
        if self.task:
            self.stop.set()
            self.action.configure(text="正在停止…")
            self.action.state(["disabled"])
            return
        try:
            epochs, imgsz, batch = int(self.epochs.get()), int(self.imgsz.get()), int(self.batch.get())
            if min(epochs, imgsz, batch) < 1:
                raise ValueError
        except ValueError:
            messagebox.showerror("检查训练设置", "轮数、图像尺寸和批大小应为正整数。", parent=self.win)
            return
        if not self.may_leave():
            return
        include = self.include.get()
        pending = len(self.samples) - self.reviewed
        if (len(self.samples) if include else self.reviewed) < 4:
            messagebox.showinfo("样本不足", "请至少准备 4 张不同画面，默认只统计已确认帧。", parent=self.win)
            return
        if include and pending and not messagebox.askyesno(
            "包含未审核样本", f"本次将额外使用 {pending} 张未审核的预标注。\n误检或漏检可能降低模型质量，继续训练吗？",
            parent=self.win, default="no"
        ):
            return
        self.start("train", self.project, epochs=epochs, imgsz=imgsz, batch=batch,
                   device=self.device.get(), include_unreviewed=include)

    def start(self, task, project, **options):
        self.task, self.target, self.stop = task, project, threading.Event()
        self.drag = None
        self.refresh()
        self.log({"train": "正在准备训练…", "extract": "正在导入视频…", "open": "正在读取项目…"}[task])
        threading.Thread(target=run_task, args=(task, project, options, self.stop, self.events),
                         daemon=True).start()
        self.win.after(50, self.poll)

    def poll(self):
        for _ in range(100):
            try:
                kind, data = self.events.get_nowait()
            except Empty:
                break
            if kind == "log":
                self.log(data)
                continue
            if kind == "samples":
                if not self.closing and not (self.task == "open" and self.stop.is_set()):
                    self.project, self.samples = self.target, data
                    self.path.set(self.project)
                    self.include.set(False)
                    self.reviewed = sum(s["reviewed"] for s in self.samples)
                    first = next((i for i, s in enumerate(data) if not s["reviewed"]), 0)
                    self.show(first)
                    self.log(f"已载入 {len(data)} 张样本，待审核 {len(data) - self.reviewed} 张。")
                continue
            self.task = None
            if self.closing:
                self.destroy()
                return
            self.refresh()
            if kind == "error":
                self.log(data)
                messagebox.showerror("任务失败", data, parent=self.win)
            elif kind == "model":
                if self.stop.is_set():
                    self.log(f"训练已结束，保留当前模型。新模型位于 {data}")
                    return
                try:
                    self.on_ready(data)
                except Exception as exc:
                    messagebox.showerror("已保存模型，自动启用失败", f"{data}\n{exc}", parent=self.win)
                    return
                messagebox.showinfo("训练完成", f"已启用新模型，可直接进行客流检测。\n{data}", parent=self.win)
                self.destroy()
            elif data:
                self.log(data)
            return
        self.win.after(50, self.poll)

    def destroy(self):
        self.win.master.training_window = None
        self.win.destroy()

    def close(self):
        if self.closing:
            return
        if self.task and not messagebox.askyesno("退出训练", "要停止当前任务并关闭训练窗口吗？", parent=self.win):
            return
        if not self.win.winfo_exists():
            return
        if self.task:
            self.closing = True
            self.toggle()
        elif self.may_leave():
            self.destroy()
