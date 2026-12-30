"""Local desktop entry point for local batch processing. Tk widgets stay on the main thread."""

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
from PIL import Image, ImageDraw, ImageTk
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


from batch_flow import list_videos, run_batch, worker_count
from crossing import validate_gate
from reporting import write_flow_report


def rescale(points, source, target):
    if not points:
        return []
    return [(round(x * (target[0]-1) / (source[0]-1)), round(y * (target[1]-1) / (source[1]-1)))
            for x, y in points]


def options_for_report(place, dates, adjust, direction):
    return dict(place=place.strip(), date_label=dates.strip(), adjust=bool(adjust),
                back_direction={"未设置": None, "正向": "forward", "反向": "reverse"}[direction])


def _run(options, output, report, messages):
    def notify(item):
        if item["state"] == "running" and messages.qsize() > 12:
            return
        messages.put(("progress", item))
    try:
        rows = run_batch(progress=notify, **options)
        messages.put(("results", rows))
        if any(not row.get("error") for row in rows):
            try:
                write_flow_report(rows, output, stop=options["stop"], **report)
            except InterruptedError:
                raise
            except Exception as exc:
                messages.put(("save_error", str(exc)))
                return
            messages.put(("done", None))
        else:
            messages.put(("error", "所有视频都处理失败。首个错误：" + rows[0]["error"]))
    except InterruptedError:
        messages.put(("cancelled", None))
    except Exception as exc:
        messages.put(("error", str(exc) or type(exc).__name__))


class App:
    def __init__(self, root):
        self.root = root
        root.title("Flow26    |    本地客流工作台    2.1")
        root.geometry(f"{min(1340, root.winfo_screenwidth()-34)}x{min(850, root.winfo_screenheight()-85)}")
        root.minsize(955, 605)
        root.configure(bg=PAPER)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.video = self.weights = self.first = self.preview = self.output = self.source_root = None
        self.points, self.region, self.videos, self.results = [], [], [], []
        self.checked, self.run_videos, self.run_indices = set(), [], []
        self.default_gate, self.overrides, self.progress, self.controls = {}, {}, {}, []
        self.running = self.closing = False
        self.messages = Queue()
        self.mode = tk.StringVar(value="计数线")
        self.custom = tk.BooleanVar()
        self.recursive = tk.BooleanVar(value=True)
        self.classify = tk.BooleanVar(value=True)
        self.adjust = tk.BooleanVar()
        self.fresh = True
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure(".", background=PAPER, foreground=INK, font=(FONT, -14))
        style.configure("TButton", padding=(10, 7), background="#e0e8f2", borderwidth=0, relief="flat")
        style.map("TButton", background=[("active", "#cedae7")])
        style.configure("TNotebook", padding=0, borderwidth=0)
        style.configure("TNotebook.Tab", padding=(12, 8))
        style.map("TNotebook.Tab", foreground=[("selected", "#076451")], background=[("selected", "#d6eee7")])
        style.configure("Treeview", rowheight=27, fieldbackground="white", background="white")
        style.configure("Treeview.Heading", padding=4, font=(FONT, -13, "bold"))
        style.configure("TProgressbar", background="#138461", troughcolor="#dae4f0", borderwidth=0)
        for name, color, hover in (("Go", "#136752", "#095541"), ("Stop", "#ab3d34", "#812b23")):
            style.configure(name+".TButton", foreground="white", background=color, padding=(12, 9))
            style.map(name+".TButton", background=[("disabled", "#a7b8c3"), ("active", hover)])
        header = ttk.Frame(root)
        header.pack(fill="x", padx=18, pady=(12, 10))
        ttk.Label(header, text="Flow26", font=(FONT, -24, "bold"), foreground="#0b715a").pack(side="left")
        ttk.Label(header, text="客流工作台", font=(FONT, -18, "bold")).pack(side="left", padx=(10, 18))
        for title, fn in (("选择文件夹", self.choose_folder), ("选择视频", self.choose_video),
                          ("视频训练", self.open_trainer), ("男女模型", self.open_attributes),
                          ("合并旧表", self.merge)):
            b = self.button(header, title, fn)
            if title == "选择文件夹":
                b.configure(style="Go.TButton")
            b.pack(side="right", padx=(7, 0))
        chk = ttk.Checkbutton(header, variable=self.recursive, text="含子目录")
        chk.pack(side="right")
        self.controls.append(chk)
        width = min(1340, root.winfo_screenwidth()-34)
        right = ttk.Frame(root, width=max(344, min(466, width-609)))
        self.queue_panel = right
        right.pack(side="right", fill="y", padx=(0, 16), pady=(0, 12))
        right.pack_propagate(False)
        self.action = ttk.Button(right, text="开始统计并出表", style="Go.TButton", command=self.toggle)
        self.action.pack(side="bottom", fill="x", pady=(8, 0))
        actions = ttk.Frame(right)
        actions.pack(side="bottom", fill="x")
        self.review = ttk.Button(actions, text="复核与修正", command=self.review_events)
        self.review.pack(side="left", expand=True, fill="x", padx=(0, 4))
        self.folder = ttk.Button(actions, text="打开结果目录", command=self.open_folder)
        self.folder.pack(side="left", expand=True, fill="x")
        self.queue_widgets(right)
        self.options_window = tk.Toplevel(root)
        self.options_window.withdraw()
        self.options_window.title("统计与出表设置")
        self.options_window.transient(root)
        self.options_window.geometry("407x535")
        self.options_window.minsize(370, 490)
        self.options_window.configure(bg=PAPER)
        self.options_window.protocol("WM_DELETE_WINDOW", self.hide_options)
        self.options_window.bind("<Escape>", lambda e: self.hide_options())
        ttk.Button(self.options_window, text="完成", style="Go.TButton", command=self.hide_options).pack(
            side="bottom", fill="x", padx=14, pady=12)
        tabs = ttk.Notebook(self.options_window, padding=6)
        tabs.pack(fill="both", expand=True)
        self.tabs = tabs
        panel, forms, models = [ttk.Frame(tabs, padding=(7, 8)) for _ in range(3)]
        for f, t in ((panel, "统计设置"), (forms, "出表"), (models, "模型与机位")):
            tabs.add(f, text=t)
        self.workers = self.field(panel, "并行进程（0 自动）", "0")
        self.anchor = self.field(panel, "过线位置", "脚点", ["脚点", "框中心"])
        self.conf = self.field(panel, "检测置信度", "0.25")
        self.stride = self.field(panel, "帧间隔", "1")
        self.margin = self.field(panel, "缓冲带（像素）", "5")
        self.confirm = self.field(panel, "连续确认帧", "2")
        self.rearm = self.field(panel, "折返间隔（秒）", "0.8")
        self.threshold = self.field(panel, "男女判断阈值", "0.70")
        self.check(panel, "统计男女与未判定", self.classify)
        self.hint(panel, "按轨迹综合多帧作外观估计。不能确定的样本仍计入总数。人群密集建议逐帧检测。")
        self.place = self.field(forms, "商圈 / 地点", "", width=18)
        self.date_label = self.field(forms, "报表日期", "", width=18)
        self.start = self.field(forms, "首段开始", "", width=18)
        self.back = self.field(forms, "背面方向", "未设置", ["未设置", "正向", "反向"])
        self.hint(forms, "连续录像可填起始时间，如 2026-12-25 08:30:00。按列表顺序累计各片实际时长。不连续请留空。报表日期仅用于标题。")
        self.hint(forms, "按实际机位设置哪个方向背对镜头。未设置时背面人数留空。")
        self.check(forms, "附加旧表修正列", self.adjust)
        self.hint(forms, "80–120 人按 75%，超过 120 人按 2/3。原始人数和过线明细会保留。")
        devices = ["CPU"] + (["CUDA"] if "CUDAExecutionProvider" in get_available_providers() else [])
        self.device = self.field(models, "计数设备", "CPU", devices)
        self.hint(models, "此设备仅用于客流检测。训练会自动测试 NVIDIA 显卡并优先使用可用显卡。")
        self.model = ttk.Label(models, text="行人检测 · Flow26n", wraplength=264, font=(FONT, -14, "bold"))
        self.model.pack(anchor="w", pady=8)
        row = ttk.Frame(models)
        row.pack(fill="x")
        self.button(row, "选择 ONNX", self.choose_model).pack(side="left")
        self.button(row, "恢复默认", self.reset_model).pack(side="left", padx=6)
        self.hint(models, "按机位保存计数折线与有效区域。用于同机位、不同分辨率的录像时，坐标按比例缩放。")
        row = ttk.Frame(models)
        row.pack(fill="x", pady=6)
        self.button(row, "保存机位", lambda: self.preset(True)).pack(side="left")
        self.button(row, "加载机位", lambda: self.preset(False)).pack(side="left", padx=6)
        self.button(models, "加载商场通道示例", lambda: self.preset(False, example=True)).pack(anchor="w")
        self.hint(models, "默认编辑整批共享的机位。双击队列中的某段，勾选“单独设置”可仅为这段录像调整。")
        main = ttk.Frame(root)
        root.bind("<Configure>", self.resize_layout, add="+")
        main.pack(fill="both", expand=True, padx=16, pady=(0, 12))
        strip = tk.Frame(main, bg=INK)
        strip.pack(fill="x")
        self.counts = []
        for label, color in (("总人次", "white"), ("正向", GREEN), ("反向", ORANGE),
                             ("男", "#b4d9ff"), ("女", "#ffcee0"), ("未判定", "#d4ddea")):
            item = tk.Label(strip, bg=INK, fg=color, font=(FONT, -16, "bold"), pady=10)
            item.pack(side="left", expand=True)
            self.counts.append((label, item))
        self.set_counts(0, 0)
        self.title = ttk.Label(main, text="添加视频或选择整个文件夹", width=10, foreground=MUTED)
        self.title.pack(fill="x", pady=(6, 5))
        self.bar = ttk.Progressbar(main, maximum=100)
        self.bar.pack(side="bottom", fill="x", pady=(5, 0))
        self.status = ttk.Label(main, width=10, foreground=MUTED)
        self.status.pack(side="bottom", fill="x", pady=(7, 0))
        short = ttk.Frame(main)
        short.pack(side="bottom", fill="x", pady=(9, 0))
        for idx, title in enumerate(("统计设置", "出表设置", "模型与机位")):
            self.button(short, title, lambda idx=idx: self.show_options(idx)).pack(side="left", padx=(0, 5))
        self.parallel_label = ttk.Label(short, foreground=MUTED, text="并行进程 · 自动")
        self.parallel_label.pack(side="right")
        tools = ttk.Frame(main)
        tools.pack(side="bottom", fill="x", pady=(6, 0))
        for mode in ("计数线", "有效区"):
            rb = ttk.Radiobutton(tools, text=mode, variable=self.mode, value=mode, command=self.switch_mode)
            self.controls.append(rb)
            rb.pack(side="left", padx=(0, 4))
        for label, fn in (("撤销", self.undo), ("清除", self.clear), ("换向", self.swap), ("中线", self.center_line)):
            btn = self.button(tools, label, fn)
            btn.configure(width=5)
            btn.pack(side="left", padx=2)
        self.check(tools, "单独设置", self.custom, self.scope, side="right")
        self.canvas = tk.Canvas(main, bg="#111e30", width=1, height=1, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", self.render)
        self.canvas.bind("<Button-1>", self.click)
        self.canvas.bind("<Button-3>", lambda e: self.undo() if not self.running else None)
        self.status.configure(text="同机位可共用计数线，不同机位请逐段设置或分批导入。")
        self.enable_controls()
        if last_model():
            self.use_model(last_model(), remember=False)

    def queue_widgets(self, panel):
        header = ttk.Frame(panel)
        header.pack(fill="x", pady=(1, 9))
        ttk.Label(header, text="待测列表", font=(FONT, -18, "bold")).pack(side="left")
        self.queue_total = ttk.Label(header, text="已选 0 / 0", foreground="#076451", font=(FONT, -14, "bold"))
        self.queue_total.pack(side="right")
        marks = ttk.Frame(panel)
        marks.pack(fill="x", pady=(0, 7))
        for label, mode in (("全选", "all"), ("全不选", "none"), ("反选", "invert")):
            b = self.button(marks, label, lambda op=mode: self.mark_all(op))
            b.configure(width=6)
            b.pack(side="left", padx=(0, 5))
        self.failed_filter = self.button(marks, "仅失败", lambda: self.mark_all("failed"))
        self.failed_filter.configure(width=7)
        self.failed_filter.pack(side="right")
        self.queue_counter = ttk.Label(panel, foreground=MUTED, text="选择文件夹后自动勾选全部视频")
        self.queue_counter.pack(fill="x", pady=(1, 8))
        self.row_info = ttk.Label(panel, text="单击方框勾选，双击文件名预览", width=10, foreground=MUTED)
        self.row_info.pack(side="bottom", fill="x", pady=(8, 9))
        listing = ttk.Frame(panel)
        listing.pack(fill="both", expand=True)
        self.icons = {}
        for value in (True, False):
            im = Image.new("RGBA", (19, 19))
            draw = ImageDraw.Draw(im)
            color = "#08785f" if value else "#8292a7"
            draw.rounded_rectangle((1, 1, 17, 17), radius=4, outline=color,
                                   fill=color if value else "white", width=2)
            if value:
                draw.line([(5, 9), (8, 12), (14, 6)], fill="white", width=2)
            self.icons[value] = ImageTk.PhotoImage(im)
        style = ttk.Style(panel)
        style.configure("Queue.Treeview", rowheight=32, indent=0, font=(FONT, -13))
        style.layout("Queue.Treeview.Item", [("Treeitem.padding", {"sticky": "nswe", "children": [
            ("Treeitem.image", {"side": "left", "sticky": "w"}),
            ("Treeitem.text", {"side": "left", "sticky": "w"})]})])
        style.map("Queue.Treeview", background=[("selected", "#d9f2eb")], foreground=[("selected", "#0b5348")])
        self.table = ttk.Treeview(listing, columns=("clip","state","all","male","female","unknown"),
                                  style="Queue.Treeview", height=5, selectmode="browse")
        self.table.column("#0", width=32, minwidth=32, stretch=False, anchor="center")
        self.table.heading("#0", text="选", command=self.flip_all)
        scroll = ttk.Scrollbar(listing, orient="vertical", command=self.table.yview)
        scroll.pack(side="right", fill="y")
        self.table.configure(yscrollcommand=scroll.set)
        for col, title, size in zip(self.table["columns"], ("录像文件","状态","人次","男","女","待定"),
                                     (132, 81, 48, 35, 35, 46)):
            self.table.heading(col, text=title)
            self.table.column(col, width=size, minwidth=105 if col=="clip" else size,
                              stretch=col=="clip", anchor="w" if col=="clip" else "center")
        self.table.pack(fill="both", expand=True)
        self.table.bind("<Button-1>", self.queue_click)
        self.table.bind("<Double-1>", self.queue_double)
        self.table.bind("<Return>", self.select_row)
        self.table.bind("<space>", self.queue_space)
        self.table.bind("<Control-a>", lambda e: self.mark_all("all"))
        self.root.bind("<Control-a>", lambda e: self.mark_all("all"))
        self.table.bind("<<TreeviewSelect>>", self.row_details)
        for tag, color in (("error", "#bd403a"), ("done", "#147454"), ("running", "#2157a4"), ("skip", "#788899")):
            self.table.tag_configure(tag, foreground=color)

    def resize_layout(self, event):
        if event.widget is not self.root:
            return
        width = max(344, min(490, event.width-609))
        self.queue_panel.configure(width=width)
        self.table.configure(displaycolumns="#all" if width >= 427 else ("clip","state","all"))

    def show_options(self, index):
        w = self.options_window
        self.tabs.select(index)
        w.geometry(f"+{max(0,self.root.winfo_rootx() + (self.root.winfo_width()-407)//2)}"
                   f"+{max(0,self.root.winfo_rooty() + (self.root.winfo_height()-535)//2)}")
        w.deiconify()
        w.lift()
        w.grab_set()
        w.focus_set()

    def hide_options(self):
        self.options_window.grab_release()
        self.options_window.withdraw()
        self.parallel_label.configure(text="并行进程 · " + ("自动" if self.workers.get()=="0" else self.workers.get()))

    def queue_click(self, event):
        item = self.table.identify_row(event.y)
        if item and self.table.identify_column(event.x) == "#0":
            self.table.focus_set()
            self.table.focus(item)
            self.table.selection_set(item)
            self.toggle_row(int(item))
            return "break"

    def queue_double(self, event):
        if self.table.identify_column(event.x) != "#0" and self.table.identify_row(event.y):
            self.select_row()
        return "break"

    def queue_space(self, event):
        if self.table.selection():
            self.toggle_row(int(self.table.selection()[0]))
        return "break"

    def row_details(self, event=None):
        if not self.table.selection():
            return
        row = self.table.selection()[0]
        x = self.table.set(row)
        reason = self.progress.get(int(row), {}).get("error")
        stats = f"男 {x['male']}    女 {x['female']}    未判定 {x['unknown']}"
        if x["all"] == "—":
            stats = "双击预览"
        self.row_info.configure(text=reason or f"{stats}    ·    {x['clip']}")

    def flip_all(self):
        self.mark_all("none" if len(self.checked) == len(self.videos) else "all")

    def toggle_row(self, index):
        if self.running or not 0 <= index < len(self.videos):
            return
        self.checked.symmetric_difference_update({index})
        self.display_check(index)
        self.queue_stats()
        self.enable_controls()

    def display_check(self, index):
        item = str(index)
        check = index in self.checked
        self.table.item(item, image=self.icons[check])
        if self.table.set(item, "state") in ("已跳过", "未选择", "等待中", "已停止"):
            self.table.set(item, "state", "等待中" if check else "未选择")
            self.table.item(item, tags=() if check else ("skip",))

    def mark_all(self, mode):
        if self.running:
            return "break"
        all_rows = set(range(len(self.videos)))
        chosen = {"all": all_rows, "none": set(), "invert": all_rows - self.checked,
                  "failed": {i for i, item in self.progress.items() if item["state"] == "error"}}[mode]
        changed = chosen ^ self.checked
        self.checked = chosen
        for i in changed:
            self.display_check(i)
        self.queue_stats()
        self.enable_controls()
        return "break"

    def queue_stats(self, finished=False):
        count = len(self.checked)
        self.queue_total.configure(text=f"已选 {count} / {len(self.videos)}")
        if self.running or finished:
            states = [data["state"] for data in self.progress.values()]
            waiting = max(0, len(self.run_indices) - len(states))
            text = (f"等待 {waiting if self.running else 0}    检测中 {states.count('running') if self.running else 0}"
                    f"    完成 {states.count('done')}    失败 {states.count('error')}")
        else:
            text = f"待测 {count} 段    ·    未选 {len(self.videos)-count} 段    ·    仅勾选项参与出表"
        self.queue_counter.configure(text=text)

    def hint(self, panel, msg):
        ttk.Label(panel, text=msg, wraplength=332, foreground=MUTED, justify="left").pack(anchor="w", pady=7)

    def check(self, panel, title, variable, command=None, side="top"):
        c = ttk.Checkbutton(panel, text=title, variable=variable, command=command)
        c.pack(side=side, anchor="w", pady=5)
        self.controls.append(c)
    def button(self, parent, label, command):
        widget = ttk.Button(parent, text=label, command=command)
        self.controls.append(widget)
        return widget

    def field(self, panel, label, default, values=None, width=11):
        row = tk.Frame(panel, bg=PAPER)
        row.pack(fill="x", pady=3)
        ttk.Label(row, text=label).pack(side="left")
        var = tk.StringVar(value=default)
        if values:
            widget = ttk.Combobox(row, textvariable=var, values=values, width=9, state="readonly")
        else:
            widget = ttk.Entry(row, textvariable=var, width=width)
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
        path = filedialog.askopenfilename(parent=self.options_window, title="选择本地检测模型", filetypes=[("ONNX", "*.onnx")])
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

    def open_attributes(self):
        from attributes_ui import open_attributes
        open_attributes(self.root)

    def merge(self):
        from report_ui import open_merge
        open_merge(self.root)

    def review_events(self):
        from report_ui import open_review
        sources = {r["video"]: path for r, path in zip(self.results, self.run_videos, strict=True)}
        open_review(self.root, self.results, self.output, sources=sources, **self.report_settings())

    def report_settings(self):
        return options_for_report(self.place.get(), self.date_label.get(), self.adjust.get(), self.back.get())

    def choose_video(self):
        paths = filedialog.askopenfilenames(title="选择视频 · Ctrl+A 全选，Ctrl 或 Shift 多选", filetypes=[
            ("视频文件", "*.mp4 *.avi *.mov *.mkv *.m4v *.wmv *.webm *.mpg *.mpeg *.ts"), ("全部文件", "*.*")])
        if paths:
            self.load_videos(paths, None)

    def choose_folder(self):
        path = filedialog.askdirectory(title="选择录像文件夹")
        if path:
            try:
                self.load_videos(list_videos(path, self.recursive.get()), path)
            except OSError as exc:
                messagebox.showerror("无法读取文件夹", str(exc), parent=self.root)

    def load_videos(self, paths, folder=None):
        files = list(dict.fromkeys(Path(p).absolute() for p in paths))
        if not files:
            return messagebox.showinfo("没有录像", "该目录中未找到支持的文件，请核对是否包含子目录。", parent=self.root)
        bad = set()
        for i, p in enumerate(files):
            try:
                first = read_first(p)
                break
            except (ValueError, cv2.error, OSError):
                bad.add(i)
        else:
            return messagebox.showerror("无法导入", "没有可解码的录像，请检查文件或视频编码。", parent=self.root)
        self.source_root = Path(folder).absolute() if folder else None
        self.videos, self.results, self.progress, self.output = files, [], {}, None
        self.run_indices, self.run_videos = [], []
        self.checked = set(range(len(files)))
        self.first, self.video = first, p
        self.overrides.clear()
        self.custom.set(False)
        self.mode.set("计数线")
        self.region = []
        self.table.delete(*self.table.get_children())
        names = [f.name for f in files]
        self.keys = [f.relative_to(self.source_root).as_posix() for f in files] if self.source_root else names
        if not self.source_root and len(set(names)) != len(names):
            self.keys = [str(f) for f in files]
        for k, key in enumerate(self.keys):
            self.table.insert("", "end", iid=str(k), image=self.icons[True],
                              values=(key, "读取异常" if k in bad else "等待中", "—", "—", "—", "—"))
        self.queue_stats()
        self.table.focus(str(i))
        self.table.selection_set(str(i))
        self.table.see(str(i))
        self.bar["value"] = 0
        self.set_counts(0, 0)
        self.center_line()
        self.set_title(i)
        self.switch_mode()

    def set_title(self, i):
        w, h = self.first.size
        self.title.configure(text=f"{i+1} / {len(self.videos)}    {w} × {h}    {self.keys[i]}")

    def select_row(self, event=None):
        if self.running or not self.table.selection():
            return
        i = int(self.table.selection()[0])
        path = self.videos[i]
        try:
            image = read_first(path)
        except Exception as exc:
            return messagebox.showerror("无法预览", str(exc), parent=self.root)
        self.video, self.first, self.preview = path, image, None
        self.custom.set(str(path) in self.overrides)
        self.display_gate(self.overrides.get(str(path), self.default_gate))
        self.set_title(i)
        self.mode.set("计数线")
        self.switch_mode()

    def switch_mode(self):
        self.fresh = True
        self.preview = None
        who = "仅本片" if self.custom.get() else "整批共享"
        tip = "沿入口依次点击两点或多点，右键撤销。箭头表示正向。" if self.mode.get() == "计数线" else (
            "沿有效区域边缘依次点击至少三点，自动闭合。清除后统计全画面。")
        self.status.configure(text=f"{who}  ·  {tip}")
        self.render()

    def scope(self):
        if not self.video:
            self.custom.set(False)
            return
        if self.custom.get():
            self.save_gate()
        else:
            self.overrides.pop(str(self.video), None)
            self.display_gate(self.default_gate)
        i = self.videos.index(self.video)
        self.table.set(str(i), "clip", ("◆ " if self.custom.get() else "") + self.keys[i])
        self.switch_mode()

    def display_gate(self, data):
        self.points = rescale(data["line"], data["reference_size"], self.first.size)
        self.region = rescale(data["roi"], data["reference_size"], self.first.size)
        self.enable_controls()

    def current_gate(self):
        return dict(line=list(self.points), roi=list(self.region), reference_size=list(self.first.size))

    def save_gate(self):
        if not self.video:
            return
        if self.custom.get():
            self.overrides[str(self.video)] = self.current_gate()
        else:
            self.default_gate = self.current_gate()
        self.preview = None
        self.enable_controls()
        self.render()

    def preset(self, save, example=False):
        if not self.video:
            return messagebox.showinfo("机位", "请先加载录像。", parent=self.options_window)
        try:
            if save:
                validate_gate(self.points, self.region)
                fn = filedialog.asksaveasfilename(parent=self.options_window, title="保存机位", defaultextension=".json",
                                                   filetypes=[("机位设置", "*.json")])
                if fn:
                    Path(fn).write_text(json.dumps(self.current_gate(), indent=2), encoding="utf8")
            else:
                fn = (Path(__file__).resolve().parent / "presets/mall-passage.json" if example else
                      filedialog.askopenfilename(parent=self.options_window, title="加载机位",
                                                 filetypes=[("机位设置", "*.json")]))
                if not fn:
                    return
                obj = json.loads(Path(fn).read_text(encoding="utf8"))
                a, b = validate_gate(obj["line"], obj["roi"])
                w, h = obj["reference_size"]
                if min(w, h) < 2 or not all(0 <= x < w and 0 <= y < h for x, y in a+b):
                    raise ValueError("计数线或有效区超出参考画面。")
                self.display_gate(obj)
                self.fresh = True
                self.save_gate()
                if example:
                    self.anchor.set("脚点")
                    self.hide_options()
                    self.status.configure(text="商场通道示例 · 已按脚点设线，请对照入口调整。朝镜头为正向。")
        except Exception as exc:
            messagebox.showerror("机位设置错误", str(exc), parent=self.root)

    def center_line(self):
        if self.first:
            w, h = self.first.size
            self.points = [(0, h//2), (w-1, h//2)]
            self.mode.set("计数线")
            self.fresh = True
            self.save_gate()

    def swap(self):
        self.points.reverse()
        self.save_gate()

    def editing(self):
        return self.region if self.mode.get() == "有效区" else self.points

    def clear(self):
        self.editing().clear()
        self.fresh = False
        self.save_gate()

    def undo(self):
        if self.editing():
            self.editing().pop()
            self.fresh = False
            self.save_gate()

    def click(self, event):
        if self.running:
            return
        if not self.video:
            self.choose_folder()
            return
        x, y, w, h = self.rect
        if x <= event.x < x+w and y <= event.y < y+h:
            pt = (round((event.x-x) * (self.first.width-1)/(w-1)),
                  round((event.y-y) * (self.first.height-1)/(h-1)))
            data = self.editing()
            if self.fresh:
                data.clear()
            self.fresh = False
            if pt not in data:
                data.append(pt)
            self.save_gate()

    def enable_controls(self):
        for widget in self.controls:
            widget.state(["disabled" if self.running else "!disabled"])
        can_retry = any(v["state"] == "error" for v in self.progress.values())
        self.failed_filter.state(["!disabled" if can_retry and not self.running else "disabled"])
        self.action.state(["!disabled" if self.running or self.checked else "disabled"])
        if not self.running:
            self.action.configure(text=f"开始统计并出表   ·   已选 {len(self.checked)} 段")
        self.folder.state(["!disabled" if self.output and self.output.exists() and not self.running else "disabled"])
        self.review.state(["!disabled" if self.results and not self.running else "disabled"])
        self.canvas.configure(cursor="arrow" if self.running else ("crosshair" if self.video else "hand2"))

    def set_counts(self, forward, reverse, male=0, female=0, unknown=0):
        for (label, widget), number in zip(self.counts, (forward+reverse, forward, reverse, male, female, unknown)):
            widget.configure(text=f"{label}  {number:,}")

    def render(self, event=None):
        canvas = self.canvas
        cw, ch = canvas.winfo_width(), canvas.winfo_height()
        canvas.delete("all")
        if self.first is None:
            canvas.create_text(cw/2, ch/2-42, text="＋", font=(FONT, -36), fill=GREEN)
            canvas.create_text(cw/2, ch/2, text="选择整个录像文件夹", font=(FONT, -22, "bold"), fill="white")
            canvas.create_text(cw/2, ch/2+35, text="自动匹配不同片长   ·   多进程统计   ·   合并导出 Excel",
                               font=(FONT, -14), fill="#a3b6cd")
            return
        image = self.preview if self.preview is not None else self.first
        x, y, w, h = self.rect = fit(*image.size, cw, ch)
        self.photo = ImageTk.PhotoImage(image.resize((w, h), Image.Resampling.BILINEAR))
        canvas.create_image(x, y, image=self.photo, anchor="nw")
        if self.preview is not None:
            return
        def screen(pts):
            return [(x+a, y+b) for a, b in rescale(pts, self.first.size, (w, h))]
        for pts, closed, color in ((self.region, True, ORANGE), (self.points, False, GREEN)):
            coords = screen(pts)
            if len(coords) >= 2:
                path = coords + ([coords[0]] if closed and len(coords)>2 else [])
                canvas.create_line(*path, fill=INK, width=5)
                canvas.create_line(*path, fill=color, width=3, dash=(7, 3) if closed else ())
            for px, py in coords:
                canvas.create_oval(px-5, py-5, px+5, py+5, fill="white", outline=INK, width=2)
        coords = screen(self.points)
        for (a,b),(c,d) in zip(coords, coords[1:]):
            midx, midy = (a+c)/2, (b+d)/2
            length = math.hypot(c-a, d-b)
            if length < 2:
                continue
            dx, dy = (b-d)/length, (c-a)/length
            for color, sign in ((GREEN, 1), (ORANGE, -1)):
                canvas.create_line(midx, midy, midx+dx*sign*27, midy+dy*sign*27,
                                   fill=color, arrow="last", width=3)
        canvas.create_text(x+10, y+10, anchor="nw", text="  " + ("单独机位" if self.custom.get() else "共享机位"),
                           fill=INK, font=(FONT, -13, "bold"), tags="gate")
        left, top, right, bottom = canvas.bbox("gate")
        canvas.create_rectangle(left-3, top-3, right+9, bottom+3, outline="", fill=GREEN)
        canvas.tag_raise("gate")

    def settings(self):
        confidence, stride, margin = float(self.conf.get()), int(self.stride.get()), float(self.margin.get())
        confirm, rearm = int(self.confirm.get()), float(self.rearm.get())
        threshold, workers = float(self.threshold.get()), int(self.workers.get())
        if not (0 < confidence <= 1 and stride >= 1 and 0 <= margin <= 1000 and 0.5 <= threshold <= 1
                and 1 <= confirm <= 60 and 0 <= rearm <= 3600 and 0 <= workers <= 16):
            raise ValueError("进程数 0–16，帧间隔至少 1，确认 1–60 帧，男女阈值 0.5–1。请核对参数。")
        selected = [path for i,path in enumerate(self.videos) if i in self.checked]
        if not selected:
            raise ValueError("请在右侧待测列表中勾选视频。")
        custom = {str(p): self.overrides[str(p)] for p in selected if str(p) in self.overrides}
        for item in ([self.default_gate] if len(custom) < len(selected) else []) + list(custom.values()):
            validate_gate(item["line"], item["roi"])
        start_time = datetime.fromisoformat(self.start.get().strip()) if self.start.get().strip() else None
        if start_time and start_time.tzinfo:
            raise ValueError("请输入不带时区的录像本地时间。")
        from attributes import BASE, active_model, get_classifier
        model = active_model() or BASE
        if self.classify.get():
            get_classifier(model)
        return dict(videos=selected, root=self.source_root, **self.default_gate,
                    overrides=custom, weights=self.weights,
                    workers=workers, start_time=start_time, device=self.device.get().lower(),
                    confidence=confidence, skip_frames=stride, margin=margin, confirm_frames=confirm,
                    rearm_seconds=rearm, anchor="foot" if self.anchor.get()=="脚点" else "center",
                    classify=self.classify.get(), attribute_model=str(model), attribute_threshold=threshold)

    def toggle(self):
        if self.running:
            self.stop.set()
            self.action.state(["disabled"])
            self.status.configure(text="正在停止所有进程…")
            return
        try:
            options = self.settings()
        except Exception as exc:
            messagebox.showerror("设置有误", f"{exc}\n请检查各片计数线、有效区和出表时间。", parent=self.root)
            return
        if options["start_time"] and len(options["videos"]) != len(self.videos):
            if not messagebox.askokcancel("核对录像时间", "只按所选视频的片长连续累计，跳过的时段不会计入时间。"
                                           "若录像不连续，请先清空出表设置中的首段开始时间。", parent=self.root):
                return
        name = self.source_root.name if self.source_root else options["videos"][0].stem
        output = filedialog.asksaveasfilename(title="保存客流统计表", defaultextension=".xlsx",
                    initialfile=f"{name}_客流_{datetime.now():%Y%m%d_%H%M%S}.xlsx", filetypes=[("Excel", "*.xlsx")])
        if not output:
            return
        self.launch(options, Path(output))

    def launch(self, options, output):
        self.run_videos = list(options["videos"])
        index = {p: i for i,p in enumerate(self.videos)}
        self.run_indices = [index[path] for path in self.run_videos]
        self.stop = threading.Event()
        self.output, self.results, self.progress, self.running = output, [], {}, True
        self.preview = None
        self.set_counts(0, 0)
        self.bar["value"] = 0
        included = set(self.run_indices)
        for i in range(len(self.videos)):
            self.table.item(str(i), values=(self.table.set(str(i), "clip"),
                            "等待中" if i in included else "已跳过", "—","—","—","—"),
                            tags=() if i in included else ("skip",))
        self.queue_stats()
        self.table.see(str(self.run_indices[0]))
        self.row_details()
        self.enable_controls()
        self.action.configure(text="停止全部任务", style="Stop.TButton")
        self.parallel = worker_count(len(self.run_videos), options["workers"], options["device"])
        self.status.configure(text=f"启动 {self.parallel} 个进程…")
        self.last_preview = self.last_rotate = 0.
        self.preview_index = -1
        options["stop"] = self.stop
        self.run_report = self.report_settings()
        threading.Thread(target=_run, args=(options, output, self.run_report, self.messages), daemon=True).start()
        self.root.after(50, self.poll)

    def on_progress(self, data):
        i = self.run_indices[data["index"]]
        pic = data.pop("preview", None)
        self.progress[i] = data
        self.set_counts(*(sum(v[k] for v in self.progress.values()) for k in
                          ("forward","reverse","male","female","unknown")))
        state = data["state"]
        ratio = min(1, data["frame"] / data["frames"]) if data["frames"] else 0
        text = {"running": f"检测 {ratio:.0%}", "done":"已完成", "error":"失败"}[state]
        self.table.item(str(i), values=(self.table.set(str(i), "clip"), text,
                        data["forward"]+data["reverse"], data["male"], data["female"], data["unknown"]), tags=(state,))
        fraction = sum(min(1, r["frame"]/r["frames"]) for r in self.progress.values()
                       if r["state"]=="running" and r["frames"])
        self.bar["value"] = 100 * (data["completed"]+fraction) / len(self.run_videos)
        self.queue_stats()
        if self.table.selection() == (str(i),):
            self.row_details()
        self.status.configure(text=f"{self.parallel} 个进程    已处理 {data['completed']} / {len(self.run_videos)}    {data['video']}")
        now = time.monotonic()
        if pic is not None and now-self.last_preview >= .10:
            if self.preview_index != i:
                if now-self.last_rotate < 2.0 and self.progress.get(self.preview_index, {}).get("state")=="running":
                    return
                self.last_rotate = now
                self.preview_index = i
            self.last_preview = now
            self.preview = Image.fromarray(cv2.cvtColor(pic, cv2.COLOR_BGR2RGB))
            self.title.configure(text=f"实时预览   ·   {data['video']}     {data['frame']:,} / {data['frames']:,} 帧")
            self.render()

    def poll(self):
        for _ in range(32):
            try:
                kind, data = self.messages.get_nowait()
            except Empty:
                break
            if kind == "progress":
                self.on_progress(data)
            elif kind == "results":
                self.results = data
                self.status.configure(text="正在汇总各视频和过线明细…")
            else:
                self.finish(kind, data)
                return
        self.root.after(50, self.poll)

    def finish(self, kind, message):
        self.running = False
        if self.closing:
            self.root.destroy()
            return
        self.action.configure(text="开始统计并出表", style="Go.TButton")
        if kind in ("cancelled", "error"):
            for i in self.run_indices:
                if self.progress.get(i, {}).get("state") not in ("done", "error"):
                    self.table.set(str(i), "state", "已停止")
        self.queue_stats(finished=True)
        self.row_details()
        self.preview = None
        self.fresh = True
        self.set_title(self.videos.index(self.video))
        self.render()
        self.enable_controls()
        if kind == "done":
            bad = sum(bool(r["error"]) for r in self.results)
            self.bar["value"] = 100
            self.status.configure(text=f"已出表    成功 {len(self.results)-bad} 段，失败 {bad} 段    ·    {self.output.name}")
            if bad:
                messagebox.showwarning("部分视频失败", f"{bad} 段无法处理，原因见表内异常记录。失败项未计入总人数。")
        elif kind == "cancelled":
            self.status.configure(text="任务已停止，已保存的报表不受影响。")
        else:
            self.status.configure(text="报表未保存，可点击复核与修正另存。" if kind == "save_error" else "检测失败")
            messagebox.showerror("保存失败" if kind == "save_error" else "检测失败", message, parent=self.root)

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
    import multiprocessing
    multiprocessing.freeze_support()
    window = tk.Tk()
    App(window)
    window.mainloop()
