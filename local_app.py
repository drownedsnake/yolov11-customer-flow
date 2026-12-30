"""Local desktop entry point for local batch processing. Tk widgets stay on the main thread."""

import json
import math
import os
import subprocess
import sys
import tempfile
import threading
import time
import tkinter as tk
import webbrowser
from datetime import datetime
from pathlib import Path
from queue import Empty, Queue
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageDraw, ImageTk
from ort_local import ort
import storage


CREDIT = "copy@drownedsnake"
ICON = Path(__file__).resolve().parent / "windows" / "Flow26.ico"
QUESTION_URL = "https://github.com/drownedsnake/yolov11-customer-flow/issues/new?labels=question"
INK, MUTED, PAPER = "#152338", "#52647a", "#f2f5f9"
GREEN, ORANGE = "#5cf0be", "#ffc179"
FONT = "Microsoft YaHei UI" if sys.platform == "win32" else "sans-serif"


ACTIVE_MODEL = storage.settings_dir() / "active.json"


def remember_model(path):
    if ACTIVE_MODEL.resolve() != ACTIVE_MODEL:
        raise ValueError("行人模型设置不能保存到链接目录。")
    if path is None:
        ACTIVE_MODEL.unlink(missing_ok=True)
        return
    ACTIVE_MODEL.parent.mkdir(parents=True, exist_ok=True)
    _save_json(ACTIVE_MODEL, {"model": str(Path(path).resolve())})


def _save_json(path, value):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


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
from save_report import ReportDraft, SaveDialog
from presence import empty_motion


AXES = {"↓ 向下": "down", "↑ 向上": "up", "→ 向右": "right", "← 向左": "left"}
LABELS = {"forward": "正向", "reverse": "反向", "unknown": "方向未定"}


def update_directions(totals, previous, current, screen):
    """Replace the latest snapshot of one video without double-counting its progress."""
    key = "motion" if screen else "breakdown"
    for direction, counts in totals.items():
        old = previous.get(key, {}).get(direction, {})
        new = current.get(key, {}).get(direction, {})
        for attr in counts:
            counts[attr] += new.get(attr, 0) - old.get(attr, 0)


def split_text(counts):
    return f"男 {counts['male']}   女 {counts['female']}   未判 {counts['unknown']}"


def rescale(points, source, target):
    if not points:
        return []
    return [(round(x * (target[0]-1) / (source[0]-1)), round(y * (target[1]-1) / (source[1]-1)))
            for x, y in points]


def _run(options, messages):
    def notify(item):
        if item["state"] == "running" and messages.qsize() > 12:
            return
        messages.put(("progress", item))
    try:
        rows = run_batch(progress=notify, **options)
        if options["stop"].is_set():
            raise InterruptedError
        if any(not row.get("error") for row in rows):
            messages.put(("done", rows))
        else:
            messages.put(("error", "所有视频都处理失败。首个错误：" + rows[0]["error"]))
    except InterruptedError:
        messages.put(("cancelled", None))
    except Exception as exc:
        messages.put(("error", str(exc) or type(exc).__name__))


def ask_on_github(parent):
    """Only a deliberate click navigates to the static, public support URL."""
    try:
        if webbrowser.open(QUESTION_URL, new=2):
            return
    except (OSError, webbrowser.Error):
        pass
    if messagebox.askyesno("GitHub 提问", f"未能打开浏览器。要复制提问链接吗？\n{QUESTION_URL}", parent=parent):
        parent.clipboard_clear()
        parent.clipboard_append(QUESTION_URL)


def question_button(parent):
    button = ttk.Button(parent, text="GitHub 提问 ↗", style="Question.TButton", width=0,
                        command=lambda: ask_on_github(parent.winfo_toplevel()))
    button.pack(side="right", padx=(8, 0))
    return button


def apply_icon(root):
    with Image.open(ICON) as source:
        # Use the original DS artwork packaged with the app at Windows icon sizes.
        icons = [ImageTk.PhotoImage(source.ico.getimage((n, n)), master=root)
                 for n in (256, 64, 40, 32, 16)]
    root.ds_icons = icons
    if sys.platform == "win32":
        root.iconbitmap(default=str(ICON))
    else:
        root.iconphoto(True, *icons)
    return icons[2]


class App:
    def __init__(self, root):
        self.root = root
        self.logo = apply_icon(root)
        root.title("Flow26    |    本地客流工作台    2.3.3")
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
        self.exclusion = []
        self.count_mode = tk.StringVar(value="screen")
        self.mode = tk.StringVar(value="有效区")
        self.run_mode = None
        self.custom = tk.BooleanVar()
        self.recursive = tk.BooleanVar(value=True)
        self.classify = tk.BooleanVar(value=True)
        self.draft = ReportDraft()
        self.report_dialog = None
        self.original_output = None
        self.fresh = True
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure(".", background=PAPER, foreground=INK, font=(FONT, -14))
        style.configure("TButton", padding=(10, 7), background="#e0e8f2", borderwidth=0, relief="flat")
        style.map("TButton", background=[("active", "#cedae7")])
        style.configure("Question.TButton", font=(FONT, -13, "bold"), foreground="#096854",
                        background=PAPER, padding=(4, 1))
        style.map("Question.TButton", background=[("active", "#d6eee7")])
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
        self.brand = ttk.Label(header, image=self.logo)
        self.brand.pack(side="left", padx=(0, 8))
        ttk.Label(header, text="Flow26", font=(FONT, -24, "bold"), foreground="#0b715a").pack(side="left")
        ttk.Label(header, text="客流工作台", font=(FONT, -18, "bold")).pack(side="left", padx=(10, 18))
        for title, fn in (("选择文件夹", self.choose_folder), ("选择视频", self.choose_video),
                          ("一键训练", self.quick_train), ("视频训练", self.open_trainer),
                          ("男女模型", self.open_attributes),
                          ("合并旧表", self.merge)):
            b = self.button(header, title, fn)
            b.configure(width=0)
            if title in ("选择文件夹", "一键训练"):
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
        self.action = ttk.Button(right, text="开始统计", style="Go.TButton", command=self.toggle)
        self.action.pack(side="bottom", fill="x", pady=(8, 0))
        actions = ttk.Frame(right)
        actions.pack(side="bottom", fill="x")
        self.review = ttk.Button(actions, text="复核与修正", command=self.review_events)
        self.review.pack(side="left", expand=True, fill="x", padx=(0, 4))
        self.export = ttk.Button(actions, text="保存报表", command=self.save_report)
        self.export.pack(side="left", expand=True, fill="x", padx=(0, 4))
        self.folder = ttk.Button(actions, text="结果目录", command=self.open_folder)
        self.folder.pack(side="left", expand=True, fill="x")
        self.queue_widgets(right)
        self.options_window = tk.Toplevel(root)
        self.options_window.withdraw()
        self.options_window.title("统计与机位设置")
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
        panel, models = [ttk.Frame(tabs, padding=(7, 8)) for _ in range(2)]
        for f, t in ((panel, "统计设置"), (models, "模型与机位")):
            tabs.add(f, text=t)
        self.workers = self.field(panel, "并行进程（0 自动）", "0")
        self.conf = self.field(panel, "检测置信度", "0.25")
        self.stride = self.field(panel, "帧间隔", "1")
        self.confirm = self.field(panel, "连续确认帧", "2")
        self.threshold = self.field(panel, "男女判断阈值", "0.70")
        self.check(panel, "估计男女类别", self.classify)
        self.cross_options = ttk.Frame(panel)
        self.anchor = self.field(self.cross_options, "过线位置", "脚点", ["脚点", "框中心"])
        self.margin = self.field(self.cross_options, "缓冲带（像素）", "5")
        self.rearm = self.field(self.cross_options, "折返间隔（秒）", "0.8")
        self.screen_options = ttk.Frame(panel)
        self.hint(self.screen_options, "出现即计，每段中同一轨迹只计一次。方向按首尾位移统计，默认向下为正。静止、短轨和方向不明者也计入总数。")
        self.hint(self.screen_options, "上排按男、女、背面、未判定互斥统计。下排按行进方向独立估计男女，含背面。请勿将两排相加。")
        self.hint(panel, "按轨迹综合多帧作外观估计。不能确定的样本仍计入总数。人群密集建议逐帧检测。")
        devices = ["CPU"] + (["CUDA"] if "CUDAExecutionProvider" in ort.get_available_providers() else [])
        self.device = self.field(models, "计数设备", "CPU", devices)
        self.hint(models, "此设备仅用于客流检测。训练会自动测试 NVIDIA 显卡并优先使用可用显卡。")
        self.model = ttk.Label(models, text="行人检测 · Flow26n", wraplength=264, font=(FONT, -14, "bold"))
        self.model.pack(anchor="w", pady=8)
        row = ttk.Frame(models)
        row.pack(fill="x")
        self.button(row, "选择 ONNX", self.choose_model).pack(side="left")
        self.button(row, "恢复默认", self.reset_model).pack(side="left", padx=6)
        self.hint(models, "可保存有效区、排除区和计数线。同机位的录像按分辨率缩放。")
        row = ttk.Frame(models)
        row.pack(fill="x", pady=6)
        self.button(row, "保存机位", lambda: self.preset(True)).pack(side="left")
        self.button(row, "加载机位", lambda: self.preset(False)).pack(side="left", padx=6)
        self.example_btn = self.button(models, "加载商场通道示例", lambda: self.preset(False, example=True))
        self.example_btn.pack(anchor="w")
        self.hint(models, "默认编辑整批共享的机位。双击队列中的某段，勾选“单独设置”可仅为这段录像调整。")
        main = ttk.Frame(root)
        root.bind("<Configure>", self.resize_layout, add="+")
        main.pack(fill="both", expand=True, padx=16, pady=(0, 12))
        chooser = ttk.Frame(main)
        chooser.pack(fill="x", pady=(1, 9))
        for label, kind in (("画面人数", "screen"), ("过线计数", "crossing")):
            item = ttk.Radiobutton(chooser, text=label, variable=self.count_mode, value=kind,
                                   command=self.change_count_mode)
            item.pack(side="left", padx=(0, 18))
            self.controls.append(item)
        self.axis_bar = ttk.Frame(chooser)
        ttk.Label(self.axis_bar, text="正向").pack(side="left", padx=(0, 4))
        self.axis = ttk.Combobox(self.axis_bar, values=list(AXES), state="readonly", width=7)
        self.axis.current(0)
        self.controls.append(self.axis)
        self.axis.pack(side="left")
        self.rule = ttk.Label(chooser, text="", foreground="#076451", font=(FONT, -13, "bold"))
        self.rule.pack(side="right")
        strip = tk.Frame(main, bg=INK)
        strip.pack(fill="x")
        self.counts = {}
        for label, color in (("总人数", "white"), ("总人次", "white"), ("男", "#a7d4ff"),
                             ("女", "#ffc2dc"), ("背面", ORANGE), ("未判定", "#e4ebf8")):
            self.counts[label] = tk.Label(strip, bg=INK, fg=color, font=(FONT, -16, "bold"), pady=6)
        base = tk.Frame(main, bg="#32455b")
        base.pack(fill="x")
        self.split_panels, self.split_labels = {}, {}
        for key, color in zip(LABELS, (GREEN, ORANGE, "#e4ebf8")):
            panel = self.split_panels[key] = tk.Frame(base, bg="#203249")
            heading = self.counts[LABELS[key]] = tk.Label(panel, bg="#203249", fg=color,
                                                         font=(FONT, -14, "bold"), pady=1)
            heading.pack(fill="x")
            line = self.split_labels[key] = tk.Label(panel, width=1, bg="#203249", fg="white",
                                                    font=(FONT, -13), pady=2)
            line.pack(fill="x")
        self.set_counts(0, 0)
        self.title = ttk.Label(main, text="添加视频或选择整个文件夹", width=10, foreground=MUTED)
        self.title.pack(fill="x", pady=(6, 5))
        self.bar = ttk.Progressbar(main, maximum=100)
        self.bar.pack(side="bottom", fill="x", pady=(5, 0))
        footer = ttk.Frame(main)
        footer.pack(side="bottom", fill="x", pady=(7, 0))
        self.credit = ttk.Label(footer, text=CREDIT, foreground="#496479", font=(FONT, -13))
        self.credit.pack(side="right", padx=(10, 0))
        self.question = question_button(footer)
        self.status = ttk.Label(footer, width=10, foreground=MUTED)
        self.status.pack(side="left", fill="x", expand=True)
        short = ttk.Frame(main)
        short.pack(side="bottom", fill="x", pady=(9, 0))
        for idx, title in enumerate(("统计设置", "模型与机位")):
            self.button(short, title, lambda idx=idx: self.show_options(idx)).pack(side="left", padx=(0, 5))
        self.data_folder = ttk.Button(short, text="数据目录", command=self.open_data_folder)
        self.data_folder.pack(side="left", padx=(0, 5))
        self.parallel_label = ttk.Label(short, foreground=MUTED, text="并行进程 · 自动")
        self.parallel_label.pack(side="right")
        tools = ttk.Frame(main)
        tools.pack(side="bottom", fill="x", pady=(6, 0))
        self.toolbars = {}
        for kind, modes, commands in (
            ("screen", ("有效区", "排除区"), [("全画面", self.full_frame), ("右侧橱窗", self.window_mask)]),
            ("crossing", ("计数线", "有效区"), [("换向", self.swap), ("中线", self.center_line)])):
            bar = self.toolbars[kind] = ttk.Frame(tools)
            for mode in modes:
                rb = ttk.Radiobutton(bar, text=mode, variable=self.mode, value=mode, command=self.switch_mode)
                self.controls.append(rb)
                rb.pack(side="left", padx=(0, 4))
            for label, fn in [("撤销", self.undo), ("清除", self.clear)] + commands:
                btn = self.button(bar, label, fn)
                btn.configure(width=8 if len(label)==4 else 6 if len(label)>2 else 4)
                btn.pack(side="left", padx=2)
        self.check(tools, "单独设置", self.custom, self.scope, side="right")
        self.canvas = tk.Canvas(main, bg="#111e30", width=1, height=1, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", self.render)
        self.canvas.bind("<Button-1>", self.click)
        self.canvas.bind("<Button-3>", lambda e: self.undo() if not self.running else None)
        self.change_count_mode()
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
        self.table = ttk.Treeview(listing, columns=("clip","state","all","male","female","back","unknown"),
                                  style="Queue.Treeview", height=5, selectmode="browse")
        self.table.column("#0", width=32, minwidth=32, stretch=False, anchor="center")
        self.table.heading("#0", text="选", command=self.flip_all)
        scroll = ttk.Scrollbar(listing, orient="vertical", command=self.table.yview)
        scroll.pack(side="right", fill="y")
        self.table.configure(yscrollcommand=scroll.set)
        for col, title, size in zip(self.table["columns"], ("录像文件","状态","人数","男","女","背面","待定"),
                                     (135, 75, 46, 34, 34, 44, 44)):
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
        self.configure_columns(width)

    def configure_columns(self, width):
        cols = ["clip", "state", "all"]
        if self.screen:
            if width >= 450:
                cols.extend(["male", "female", "back", "unknown"])
            else:
                cols.append("back")
        elif width >= 410:
            cols.extend(["male", "female", "unknown"])
        self.table.configure(displaycolumns=cols)
        self.table.heading("all", text="人数" if self.screen else "人次")

    @property
    def screen(self):
        return self.count_mode.get() == "screen"

    def change_count_mode(self):
        kind = self.count_mode.get()
        for name, widget in self.toolbars.items():
            widget.pack_forget()
            if name == kind:
                widget.pack(side="left")
        for pane in (self.screen_options, self.cross_options):
            pane.pack_forget()
        (self.screen_options if self.screen else self.cross_options).pack(fill="x")
        self.axis_bar.pack_forget()
        if self.screen:
            self.axis_bar.pack(side="left")
        self.rule.configure(text="出现即计 · 方向分项含背面" if self.screen else "双向过线 · 每次穿越计一次")
        self.example_btn.configure(text="加载右侧橱窗排除示例" if self.screen else "加载商场通道示例")
        for label, item in self.counts.items():
            if label not in LABELS.values():
                item.pack_forget()
        for key, panel in self.split_panels.items():
            panel.pack_forget()
            if key != "unknown" or self.screen:
                panel.pack(side="left", fill="x", expand=True, padx=(1 if key != "forward" else 0, 0))
        names = (("总人数", "男", "女", "背面", "未判定") if self.screen else
                 ("总人次", "男", "女", "未判定"))
        for key in names:
            self.counts[key].pack(side="left", expand=True)
        self.configure_columns(self.queue_panel.winfo_width())
        self.mode.set("有效区" if self.screen else "计数线")
        if self.run_mode and self.run_mode != kind:
            self.set_counts(0, 0)
            self.progress.clear()
            self.bar["value"] = 0
            for i in range(len(self.videos)):
                self.table.item(str(i), values=(self.table.set(str(i), "clip"),
                    "等待中" if i in self.checked else "未选择", "—", "—", "—", "—", "—"), tags=())
            self.queue_stats()
            self.row_details()
        self.switch_mode()
        self.enable_controls()

    def window_mask(self):
        if self.first is None:
            return messagebox.showinfo("排除区", "请先加载录像。", parent=self.root)
        src = Path(__file__).resolve().parent / "presets/shop-window.json"
        mask = json.loads(src.read_text(encoding="utf8"))
        self.exclusion = rescale(mask["exclude_roi"], mask["reference_size"], self.first.size)
        self.mode.set("排除区")
        self.save_gate()
        self.switch_mode()
        self.status.configure(text="已排除右侧橱窗示例区域。请对照预览，单击可重新画红框。")

    def full_frame(self):
        self.region.clear()
        self.exclusion.clear()
        self.mode.set("有效区")
        self.save_gate()
        self.switch_mode()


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
        rear = f"背面 {x['back']}    " if self.screen else ""
        stats = f"男 {x['male']}    女 {x['female']}    {rear}未判定 {x['unknown']}"
        if x["all"] == "—":
            stats = "双击预览"
        data = self.progress.get(int(row), {})
        matrix = data.get("motion" if self.screen else "breakdown", {})
        if matrix:
            stats = "\n".join(f"{LABELS[key]} {sum(c.values())}    ·    {split_text(c)}"
                              for key, c in matrix.items())
        else:
            stats += f"    ·    {x['clip']}"
        self.row_info.configure(text=reason or stats)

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

    def quick_train(self):
        from quick_ui import open_quick
        videos = [p for i, p in enumerate(self.videos) if i in self.checked]
        if not videos and self.videos:
            return messagebox.showinfo("一键训练", "请勾选需要训练的录像。", parent=self.root)
        open_quick(self.root, self.use_model, self.weights, videos)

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
            except (OSError, ValueError, RuntimeError) as exc:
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
        from quick_ui import project_home
        open_attributes(self.root, project_home())

    def merge(self):
        from report_ui import open_merge
        open_merge(self.root)

    def review_events(self):
        from report_ui import open_review
        sources = {r["video"]: path for r, path in zip(self.results, self.run_videos, strict=True)}
        open_review(self.root, self.results, sources, self.save_review)

    def suggested_report(self):
        name = self.source_root.name if self.source_root else self.run_videos[0].stem
        name = "".join(c if c not in '<>:"/\\|?*' and ord(c) >= 32 else "_" for c in name)
        name = name[:60].strip(" .") or "录像"
        folder = storage.monthly_reports()
        return storage.check_report(folder / f"{datetime.now():%Y%m%d_%H%M%S_%f}_{name}_客流.xlsx")

    def save_report(self):
        if self.running or not self.results:
            return
        if self.report_dialog and self.report_dialog.win.winfo_exists():
            self.report_dialog.win.lift()
            return
        try:
            self.report_dialog = SaveDialog(self.root, self.results, self.draft, self.suggested_report(),
                                            self.saved, skipped=len(self.videos)-len(self.run_videos))
        except (OSError, ValueError) as exc:
            self.report_error(self.root, exc)

    def report_error(self, parent, exc):
        messagebox.showerror("无法使用报表目录", f"{exc}\n请检查 {storage.reports_dir()} 的写入权限和空间。"
                             "\n本次统计结果已保留，请修复后再保存。", parent=parent)

    def saved(self, path, review=False):
        self.output = path
        if not review:
            self.original_output = path
        bad = sum(bool(r.get("error")) for r in self.results)
        self.status.configure(text=f"已保存{'复核表' if review else '报表'}    成功 {len(self.results)-bad} 段，"
                                   f"失败 {bad} 段    ·    {path.name}")
        self.enable_controls()

    def save_review(self, parent, rows, draft):
        from dataclasses import replace
        if draft is None:
            draft = replace(self.draft, path="")
        def complete(path):
            self.saved(path, review=True)
            messagebox.showinfo("复核表已保存", str(path), parent=parent)
        try:
            source = self.original_output or self.suggested_report()
            self.report_dialog = SaveDialog(parent, rows, draft, source.with_name(source.stem+"_复核.xlsx"),
                                            complete, review=True, protected=self.original_output,
                                            skipped=len(self.videos)-len(self.run_videos))
        except (OSError, ValueError) as exc:
            self.report_error(parent, exc)
        return draft

    def may_replace_results(self):
        if not self.results or self.output:
            return True
        return messagebox.askyesno("报表尚未保存", "继续将丢弃本批检测结果。确定不保存吗？"
                                   "如需保留，请选“否”后点击“保存报表”。", default="no", parent=self.root)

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
        if not self.may_replace_results():
            return
        self.source_root = Path(folder).absolute() if folder else None
        self.report_dialog = self.original_output = None
        self.videos, self.results, self.progress, self.output = files, [], {}, None
        self.run_indices, self.run_videos = [], []
        self.checked = set(range(len(files)))
        self.first, self.video = first, p
        self.overrides.clear()
        self.custom.set(False)
        self.run_mode = None
        self.mode.set("有效区" if self.screen else "计数线")
        self.region, self.exclusion = [], []
        self.table.delete(*self.table.get_children())
        names = [f.name for f in files]
        self.keys = [f.relative_to(self.source_root).as_posix() for f in files] if self.source_root else names
        if not self.source_root and len(set(names)) != len(names):
            self.keys = [str(f) for f in files]
        for k, key in enumerate(self.keys):
            self.table.insert("", "end", iid=str(k), image=self.icons[True],
                              values=(key, "读取异常" if k in bad else "等待中", "—", "—", "—", "—", "—"))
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
        self.mode.set("有效区" if self.screen else "计数线")
        self.switch_mode()

    def switch_mode(self):
        self.fresh = True
        self.preview = None
        who = "仅本片" if self.custom.get() else "整批共享"
        if self.mode.get() == "计数线":
            tip = "沿入口依次点击两点或多点，右键撤销。箭头表示正向。"
        elif self.mode.get() == "排除区":
            tip = "点击至少 3 点，圈出橱窗、模特等干扰区。红框内的行人框中心不计。"
        elif self.screen and not self.region:
            tip = "默认统计全画面，直接开始即可。可用排除区过滤橱窗模特。" if not self.exclusion else "已排除红框内的目标，可直接开始。"
        else:
            tip = "沿有效区边缘点击至少 3 点，自动闭合。清除后取消限制。"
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
        self.exclusion = rescale(data.get("exclude_roi"), data["reference_size"], self.first.size)
        self.enable_controls()

    def current_gate(self):
        return dict(line=list(self.points), roi=list(self.region), exclude_roi=list(self.exclusion),
                    reference_size=list(self.first.size))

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
                from presence import validate_regions
                validate_regions(self.region, self.exclusion)
                if self.points or not self.screen:
                    validate_gate(self.points, self.region)
                fn = filedialog.asksaveasfilename(parent=self.options_window, title="保存机位到 Settings / Presets",
                                                   initialdir=str(storage.ensure_presets()), defaultextension=".json",
                                                   filetypes=[("机位设置", "*.json")])
                if fn:
                    _save_json(storage.check_preset(fn), self.current_gate())
            else:
                fn = (Path(__file__).resolve().parent / "presets" /
                      ("shop-window.json" if self.screen else "mall-passage.json") if example else
                      filedialog.askopenfilename(parent=self.options_window, title="加载机位",
                                                 initialdir=str(storage.ensure_presets()),
                                                 filetypes=[("机位设置", "*.json")]))
                if not fn:
                    return
                obj = json.loads(Path(fn).read_text(encoding="utf8"))
                from presence import validate_regions
                b, c = validate_regions(obj["roi"], obj.get("exclude_roi"))
                a = validate_gate(obj["line"], obj["roi"])[0] if obj["line"] or not self.screen else ()
                w, h = obj["reference_size"]
                if min(w, h) < 2 or not all(0 <= x < w and 0 <= y < h for x, y in a+b+c):
                    raise ValueError("计数线或有效区超出参考画面。")
                self.display_gate(obj)
                self.fresh = True
                self.save_gate()
                if example:
                    if not self.screen:
                        self.anchor.set("脚点")
                    self.hide_options()
                    self.status.configure(text="已排除右侧橱窗，请按实际镜头重画红框。" if self.screen else
                                          "商场通道示例 · 已按脚点设线，请对照入口调整。朝镜头为正向。")
        except Exception as exc:
            messagebox.showerror("机位设置错误", str(exc), parent=self.root)

    def center_line(self):
        if self.first:
            w, h = self.first.size
            self.points = [(0, h//2), (w-1, h//2)]
            self.mode.set("有效区" if self.screen else "计数线")
            self.fresh = True
            self.save_gate()

    def swap(self):
        self.points.reverse()
        self.save_gate()

    def editing(self):
        return {"有效区": self.region, "排除区": self.exclusion, "计数线": self.points}[self.mode.get()]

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
            self.action.configure(text=f"开始统计   ·   已选 {len(self.checked)} 段")
        self.folder.state(["!disabled" if self.output and self.output.exists() and not self.running else "disabled"])
        for widget in (self.review, self.export):
            widget.state(["!disabled" if self.results and not self.running else "disabled"])
        self.export.configure(style="Go.TButton" if self.results and not self.output else "TButton")
        self.review.configure(text="复核与修正" if not self.results or self.run_mode == self.count_mode.get()
                             else "复核上次结果")
        self.canvas.configure(cursor="arrow" if self.running else ("crosshair" if self.video else "hand2"))

    def set_counts(self, forward, reverse, male=0, female=0, unknown=0, back=0, *, reset=True):
        if reset:
            self.directions = empty_motion()
        values = {"总人数": male+female+unknown+back, "总人次": forward+reverse, "正向": forward,
                  "反向": reverse, "男": male, "女": female, "背面": back, "未判定": unknown}
        for label, widget in self.counts.items():
            if label in LABELS.values():
                continue
            caption = "累计人数" if label == "总人数" else label
            widget.configure(text=f"{caption}  {values[label]:,}")
        for key, counts in self.directions.items():
            title = LABELS[key]
            self.counts[title].configure(text=f"{title}  {sum(counts.values()):,}")
            text = split_text(counts)
            self.split_labels[key].configure(text=text, font=(FONT, -11 if len(text) > 21 else -13))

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
        overlays = ((self.region, True, GREEN), (self.exclusion, True, "#ff7267")) if self.screen else (
            (self.region, True, ORANGE), (self.points, False, GREEN))
        for pts, closed, color in overlays:
            coords = screen(pts)
            if len(coords) >= 2:
                path = coords + ([coords[0]] if closed and len(coords)>2 else [])
                canvas.create_line(*path, fill=INK, width=5)
                canvas.create_line(*path, fill=color, width=3, dash=(7, 3) if closed else ())
            for px, py in coords:
                canvas.create_oval(px-5, py-5, px+5, py+5, fill="white", outline=INK, width=2)
        coords = [] if self.screen else screen(self.points)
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
        confidence, stride = float(self.conf.get()), int(self.stride.get())
        margin = 0. if self.screen else float(self.margin.get())
        confirm, rearm = int(self.confirm.get()), 0. if self.screen else float(self.rearm.get())
        threshold, workers = float(self.threshold.get()), int(self.workers.get())
        if not (0 < confidence <= 1 and stride >= 1 and 0 <= margin <= 1000 and 0.5 <= threshold <= 1
                and 1 <= confirm <= 60 and 0 <= rearm <= 3600 and 0 <= workers <= 16):
            raise ValueError("进程数 0–16，帧间隔至少 1，确认 1–60 帧，男女阈值 0.5–1。请核对参数。")
        selected = [path for i,path in enumerate(self.videos) if i in self.checked]
        if not selected:
            raise ValueError("请在右侧待测列表中勾选视频。")
        def effective(gate):
            return dict(gate, line=[]) if self.screen else dict(gate, exclude_roi=[])
        default = effective(self.default_gate)
        custom = {str(p): effective(self.overrides[str(p)]) for p in selected if str(p) in self.overrides}
        for item in ([default] if len(custom) < len(selected) else []) + list(custom.values()):
            if self.screen:
                from presence import validate_regions
                validate_regions(item["roi"], item["exclude_roi"])
            else:
                validate_gate(item["line"], item["roi"])
        if self.screen:
            from orientation import get_orientation
            get_orientation()
        from attributes import BASE, active_model, get_classifier
        model = active_model() or BASE
        if self.classify.get():
            get_classifier(model)
        return dict(videos=selected, root=self.source_root, count_mode=self.count_mode.get(), **default,
                    overrides=custom, weights=self.weights, screen_direction=AXES[self.axis.get()],
                    workers=workers, device=self.device.get().lower(),
                    confidence=confidence, skip_frames=stride, margin=margin, confirm_frames=confirm,
                    rearm_seconds=rearm, anchor="foot" if not self.screen and self.anchor.get()=="脚点" else "center",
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
            messagebox.showerror("设置有误", f"{exc}\n请检查统计参数和绘制区域。", parent=self.root)
            return
        if self.may_replace_results():
            self.launch(options)

    def launch(self, options):
        self.draft = self.draft.next_batch()
        self.report_dialog = self.original_output = None
        self.run_mode = options["count_mode"]
        self.run_videos = list(options["videos"])
        index = {p: i for i,p in enumerate(self.videos)}
        self.run_indices = [index[path] for path in self.run_videos]
        self.stop = threading.Event()
        self.output, self.results, self.progress, self.running = None, [], {}, True
        self.preview = None
        self.set_counts(0, 0)
        self.bar["value"] = 0
        included = set(self.run_indices)
        for i in range(len(self.videos)):
            self.table.item(str(i), values=(self.table.set(str(i), "clip"),
                            "等待中" if i in included else "已跳过", "—","—","—","—","—"),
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
        threading.Thread(target=_run, args=(options, self.messages), daemon=True).start()
        self.root.after(50, self.poll)

    def on_progress(self, data):
        i = self.run_indices[data["index"]]
        pic = data.pop("preview", None)
        update_directions(self.directions, self.progress.get(i, {}), data, self.screen)
        self.progress[i] = data
        self.set_counts(*(sum(v.get(k, 0) for v in self.progress.values()) for k in
                          ("forward","reverse","male","female","unknown","back")), reset=False)
        state = data["state"]
        ratio = min(1, data["frame"] / data["frames"]) if data["frames"] else 0
        text = {"running": f"检测 {ratio:.0%}", "done":"已完成", "error":"失败"}[state]
        self.table.item(str(i), values=(self.table.set(str(i), "clip"), text,
                        data["total_people"] if self.screen else data["forward"]+data["reverse"],
                        data["male"], data["female"], data.get("back", 0), data["unknown"]), tags=(state,))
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
            live = data.get("visible")
            heading = ("当前画面  " + str(sum(live.values())) + " 人    "
                       + f"男 {live['male']}    女 {live['female']}    背面 {live['back']}    未判定 {live['unknown']}"
                       if live else "实时预览")
            self.title.configure(text=f"{heading}    ·    {data['video']}    {data['frame']:,} / {data['frames']:,} 帧")
            self.render()

    def poll(self):
        for _ in range(32):
            try:
                kind, data = self.messages.get_nowait()
            except Empty:
                break
            if kind == "progress":
                self.on_progress(data)
            else:
                self.finish(kind, data)
                return
        self.root.after(50, self.poll)

    def finish(self, kind, message):
        self.running = False
        if self.closing:
            self.root.destroy()
            return
        if kind == "done" and self.stop.is_set():
            kind = "cancelled"
        if kind == "done":
            self.results = message
        self.action.configure(text="开始统计", style="Go.TButton")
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
            self.status.configure(text=f"检测完成    成功 {len(self.results)-bad} 段，失败 {bad} 段"
                                       "    ·    尚未保存，点击“保存报表”继续")
            self.save_report()
        elif kind == "cancelled":
            self.status.configure(text="任务已停止，已保存的报表不受影响。")
        else:
            self.status.configure(text="检测失败")
            messagebox.showerror("检测失败", message, parent=self.root)

    def open_folder(self):
        self.show_directory(self.output.parent)

    def open_data_folder(self):
        self.show_directory(storage.DATA_ROOT)

    def show_directory(self, path):
        folder = str(path)
        try:
            if sys.platform == "win32":
                os.startfile(folder)
            else:
                subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", folder])
        except OSError:
            messagebox.showinfo("数据目录", folder, parent=self.root)

    def close(self):
        trainer = getattr(self.root, "training_window", None)
        if trainer and trainer.winfo_exists():
            trainer.lift()
            trainer.focus_set()
            return
        if self.report_dialog and self.report_dialog.win.winfo_exists():
            self.report_dialog.win.lift()
            return
        if self.closing:
            return
        if self.running and not messagebox.askyesno("退出", "是否停止当前检测并退出？"):
            return
        # Tk may process a finished job while the confirmation dialog is up.
        if self.running:
            self.closing = True
            self.toggle()
        elif self.may_replace_results():
            self.root.destroy()


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("DrownedSnake.Flow26")
    window = tk.Tk()
    try:
        storage.prepare_desktop()
    except (OSError, ValueError) as exc:
        window.withdraw()
        messagebox.showerror("无法写入安装目录",
                             f"无法使用 {storage.DATA_ROOT}。\n{exc}\n"
                             "请检查安装目录的写入权限和可用空间，或将 Flow26 安装在有写入权限的目录。",
                             parent=window)
        window.destroy()
        sys.exit(1)
    App(window)
    window.mainloop()
