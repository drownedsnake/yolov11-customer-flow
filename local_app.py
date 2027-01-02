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
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from queue import Empty, Queue
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageDraw, ImageTk
import storage


CREDIT = "copyright@drownedsnake"
ICON = Path(__file__).resolve().parent / "windows" / "Flow26.ico"
QUESTION_URL = "https://github.com/drownedsnake/yolov11-customer-flow/issues/new?labels=question"
INK, MUTED, PAPER = "#17191c", "#626974", "#ffffff"
LINE, SOFT, HOVER = "#e2e4e8", "#f3f4f6", "#e7e9ed"
GREEN, ORANGE = "#5cf0be", "#ffc179"
FONT = "Microsoft YaHei UI" if sys.platform == "win32" else "Noto Sans CJK SC"


ACTIVE_MODEL = storage.settings_dir() / "active.json"
WINDOWS_COUNT = sys.platform == "win32"
COUNT_DEVICES = {"auto": "自动（优先 NVIDIA GPU）", "cuda": "NVIDIA GPU（CUDA）", "cpu": "CPU"}


def count_preference():
    path = storage.settings_dir() / "count_device.json"
    try:
        if path.resolve() == path and path.is_file():
            choice = json.loads(path.read_text(encoding="utf-8"))["device"]
            if choice in COUNT_DEVICES:
                return choice
    except (OSError, RuntimeError, ValueError, TypeError, KeyError):
        pass
    return "auto"


def _probe_count_device(weights):
    from count_gpu import probe
    return probe(weights)


def _detect_device(weights, result):
    # Keep Tk objects on the main thread even if the window closes during a probe.
    try:
        info = _probe_count_device(weights)
        if info["device"] not in ("cpu", "cuda") or not info["name"] or not info["reason"]:
            raise ValueError("计数设备检测无有效结果。")
    except Exception as exc:
        info = dict(device="cpu", name="CPU", reason=f"GPU 检测失败。{exc}")
    result.put(info)


def remember_model(path):
    if ACTIVE_MODEL.resolve() != ACTIVE_MODEL:
        raise ValueError("行人模型设置不能保存到链接目录。")
    from training_state import digest
    ACTIVE_MODEL.parent.mkdir(parents=True, exist_ok=True)
    current = last_model()
    chosen = str(Path(path).resolve()) if path else None
    if current != chosen or (not chosen and ACTIVE_MODEL.exists()):
        _save_json(ACTIVE_MODEL, {
            "model": chosen, "sha256": digest(chosen) if chosen else None,
            "previous": current, "previous_sha256": digest(current) if current else None,
        })


def previous_model():
    """Return whether a known-good previous choice exists. None means the current bundled default."""
    from training_state import digest
    try:
        config = json.loads(ACTIVE_MODEL.read_text(encoding="utf-8"))
        value = config["previous"]
        if value is None:
            return (config.get("model") is not None), None
        p = Path(value)
        if p.is_absolute() and p.suffix.lower() == ".onnx" and p.is_file() and digest(p) == config["previous_sha256"]:
            return True, str(p)
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return False, None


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
        from training_state import digest
        state = json.loads(ACTIVE_MODEL.read_text(encoding="utf-8"))
        path = Path(state["model"])
        if state.get("sha256") and digest(path) != state["sha256"]:
            return None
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
from crossing import _contains, _edges, validate_gate
from detector import detector_name
from save_report import ReportDraft, SaveDialog
from presence import empty_motion


AXES = {"↓ 向下": "down", "↑ 向上": "up", "→ 向右": "right", "← 向左": "left"}
LABELS = {"forward": "正向", "reverse": "反向", "unknown": "方向未定"}
STITCH_MODES = {"自动判断": "auto", "已确认连续": "continuous", "逐段统计": "off"}
STITCH_HINTS = {
    "auto": "根据文件名判断时间是否连续，时间不明则分开统计。",
    "continuous": "缺少时间时，请确认同机位录像按列表顺序连续。",
    "off": "每段单独统计，交界处的同一人可能重复计入。",
}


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


def appearance_text(male, female, total):
    from reporting import appearance_rates
    coverage, men, women = ("—" if rate is None else f"{rate:.1%}"
                            for rate in appearance_rates(male, female, total))
    return f"已判定中  男 {men}    女 {women}     ·     判定覆盖率 {coverage}"


def screen_counts(record):
    """Use the same attribute votes as the direction panels, including turns and rear views."""
    keys = ("male", "female", "unknown")
    total = record["total_people"]
    for split in ("motion", "breakdown"):
        groups = record.get(split, {}).values()
        counts = {key: sum(group.get(key, 0) for group in groups) for key in keys}
        if sum(counts.values()) == total:
            return counts
    # Old records can lack detailed votes. Never guess an attribute for a back view.
    male, female = record.get("male", 0), record.get("female", 0)
    return dict(male=male, female=female, unknown=total-male-female)


def preview_text(live):
    if not live:
        return "实时预览"
    total = live["male"] + live["female"] + live["unknown"]
    return (f"当前画面  {total} 人    男 {live['male']}    女 {live['female']}    "
            f"未判定 {live['unknown']}    其中背面 {live['back']}")


def rescale(points, source, target):
    if not points:
        return []
    return [(round(x * (target[0]-1) / (source[0]-1)), round(y * (target[1]-1) / (source[1]-1)))
            for x, y in points]


def view_points(points, source, rect):
    x, y, w, h = rect
    return [(x+a, y+b) for a, b in rescale(points, source, (w, h))]


def hit_test(points, mouse, closed):
    """Prefer handles even on a corner. Distances are in display pixels."""
    if not points:
        return None
    vertex = min(range(len(points)), key=lambda i: math.dist(mouse, points[i]))
    if math.dist(mouse, points[vertex]) <= 9:
        return vertex
    edges = _edges(tuple(points), closed and len(points) >= 3)
    if closed and len(points) >= 3 and _contains(edges, mouse):
        return "move"
    x, y = mouse
    for (ax, ay), (bx, by) in edges:
        dx, dy = bx - ax, by - ay
        t = ((x-ax)*dx + (y-ay)*dy) / max(1, dx*dx + dy*dy)
        if 0 <= t <= 1 and math.hypot(x-ax-t*dx, y-ay-t*dy) <= 5:
            return "move"
    return None


@dataclass
class Drag:
    """A preview stays separate from the committed geometry until release."""
    origin: tuple
    target: int | str | None
    points: list
    rect: tuple
    moving: bool = False

    def preview(self, mouse, source):
        if math.dist(self.origin, mouse) >= 3:
            self.moving = True
        result = list(self.points)
        if not self.moving or self.target is None:
            return result
        if self.target == "rectangle":
            x, y, w, h = self.rect
            a, b = self.origin[0]-x, self.origin[1]-y
            c, d = max(0, min(w-1, mouse[0]-x)), max(0, min(h-1, mouse[1]-y))
            if abs(c-a) < 3 or abs(d-b) < 3:
                return result
            return rescale([(a, b), (c, b), (c, d), (a, d)], (w, h), source)
        # Clamp a single delta for translations so clipping cannot distort the polygon.
        selected = range(len(result)) if self.target == "move" else [self.target]
        offset = []
        for axis in (0, 1):
            end = source[axis] - 1
            delta = round((mouse[axis] - self.origin[axis]) * end / (self.rect[axis+2]-1))
            coords = [result[i][axis] for i in selected]
            offset.append(max(-min(coords), min(end-max(coords), delta)))
        for i in selected:
            x, y = result[i]
            result[i] = (x+offset[0], y+offset[1])
        return result


def check_shape(points, closed):
    if len(points) != len(set(points)):
        raise ValueError("请勿重叠顶点。")
    if closed and len(points) >= 3:
        validate_gate([(0, 0), (1, 1)], points)
    elif not closed and len(points) >= 2:
        validate_gate(points)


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


def theme(root):
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure(".", background=PAPER, foreground=INK, font=(FONT, -14),
                    bordercolor=LINE, lightcolor=PAPER, darkcolor=LINE, focuscolor=MUTED)
    style.configure("TButton", background=SOFT, padding=(10, 7), borderwidth=0, relief="flat")
    style.map("TButton", foreground=[("disabled", "#92979f")],
              background=[("disabled", "#f5f6f7"), ("pressed", LINE), ("active", HOVER)])
    for name, color, hover in (("Go", INK, "#383c42"), ("Stop", "#b4302d", "#86241f")):
        style.configure(name+".TButton", foreground=PAPER, background=color,
                        padding=(12, 8), font=(FONT, -14, "bold"))
        style.map(name+".TButton", foreground=[("disabled", "#707680"), ("!disabled", PAPER)],
                  background=[("disabled", LINE), ("active", hover), ("!active", color)])
    for name, bg, pad, fg in (("Nav", PAPER, (10, 7), INK), ("Small", SOFT, (8, 5), INK),
                              ("Question", PAPER, (5, 1), MUTED), ("Flat", PAPER, (6, 5), INK)):
        style.configure(name+".TButton", font=(FONT, -13), foreground=fg,
                        background=bg, padding=pad)
    style.configure("TNotebook", padding=0, borderwidth=0)
    style.configure("TNotebook.Tab", padding=(12, 8))
    style.map("TNotebook.Tab", foreground=[("selected", INK)], background=[("selected", SOFT)])
    style.configure("Treeview", rowheight=28, fieldbackground=PAPER, background=PAPER,
                    bordercolor=LINE, lightcolor=LINE, darkcolor=LINE)
    style.configure("Treeview.Heading", padding=4, font=(FONT, -13, "bold"), background=SOFT)
    style.configure("TProgressbar", background=INK, troughcolor=LINE, borderwidth=0)
    style.configure("Queue.Treeview.Heading", padding=(2, 6), relief="flat", borderwidth=0,
                    lightcolor=SOFT, darkcolor=SOFT, bordercolor=SOFT, foreground=MUTED,
                    font=(FONT, -13), background=SOFT)
    style.map("Queue.Treeview.Heading", background=[("active", HOVER)])
    style.configure("Queue.Vertical.TScrollbar", width=10, arrowsize=10, borderwidth=0,
                    troughcolor=SOFT, lightcolor=HOVER, darkcolor=HOVER, background=HOVER)

    style.configure("TCheckbutton", indicatorbackground=PAPER, indicatorforeground=INK)
    style.map("TCheckbutton", background=[("active", PAPER)])
    style.map("TCombobox", fieldbackground=[("readonly", PAPER)], foreground=[("readonly", INK)])
    # Stretch only the centers; retain native focus, mnemonic and keyboard support.
    root.button_faces = []

    def face(fill, outline):
        art = Image.new("RGBA", (80, 80))
        pen = ImageDraw.Draw(art)
        pen.rounded_rectangle((0, 0, 79, 79), radius=24, fill=fill, outline=outline, width=4)
        image = ImageTk.PhotoImage(art.resize((20, 20), Image.Resampling.LANCZOS), master=root)
        root.button_faces.append(image)
        return image

    for name, normal, edge, hover, down, disabled in (
            ("Go", INK, INK, "#34383e", "#08090a", LINE),
            ("Stop", "#b4302d", "#b4302d", "#9e2826", "#86241f", LINE),
            ("Nav", PAPER, LINE, SOFT, LINE, SOFT),
            ("Small", PAPER, LINE, SOFT, LINE, SOFT)):
        element = "Flow." + name + ".border"
        style.element_create(element, "image", face(normal, edge), ("disabled", face(disabled, disabled)),
                             ("pressed", face(down, down)), ("active", face(hover, hover)),
                             border=7, padding=0, sticky="nsew")
        style.layout(name + ".TButton", [
            (element, {"sticky": "nswe", "children": [
                ("Button.padding", {"sticky": "nswe", "children": [
                    ("Button.focus", {"sticky": "nswe", "children": [
                        ("Button.label", {"sticky": "nswe"})]})]})]})])
    # Keep native keyboard navigation and radio group semantics in a segmented control.
    style.layout("Choice.TRadiobutton", [
        ("Radiobutton.padding", {"sticky": "nswe", "children": [
            ("Radiobutton.focus", {"sticky": "nswe", "children": [
                ("Radiobutton.label", {"sticky": "nswe"})]})]})])
    style.configure("Choice.TRadiobutton", padding=(10, 6), background=SOFT, font=(FONT, -13))
    style.map("Choice.TRadiobutton",
              background=[("disabled", SOFT), ("selected", INK), ("active", HOVER)],
              foreground=[("disabled", MUTED), ("selected", PAPER)])


def divider(parent, vertical=False, pad=0):
    if vertical:
        tk.Frame(parent, width=1, height=20, bg=LINE).pack(side="left", padx=pad)
    else:
        tk.Frame(parent, height=1, bg=LINE).pack(fill="x", pady=pad)


class App:
    def __init__(self, root):
        self.root = root
        self.logo = apply_icon(root)
        root.title("Flow26    |    本地客流工作台    2.4.3")
        width = min(1440, root.winfo_screenwidth()-34)
        root.geometry(f"{width}x{min(880, root.winfo_screenheight()-84)}")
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
        self.moving_only = tk.BooleanVar(value=True)
        self.run_moving_only = None
        self.stitch_mode = tk.StringVar(value="自动判断")
        self.run_stitch_mode = None
        self.mode = tk.StringVar(value="有效区")
        self.run_axis = None
        self.run_mode = None
        self.custom = tk.BooleanVar()
        self.recursive = tk.BooleanVar(value=True)
        self.classify = tk.BooleanVar(value=True)
        self.draft = ReportDraft()
        self.report_dialog = None
        self.original_output = None
        self.fresh = True
        self.drag = self.drag_preview = None
        self.changes = deque(maxlen=64)
        self.frame_cache = None
        theme(root)
        self.header(root)
        self.metrics(root)
        self.footer(root)
        right = self.queue_panel = ttk.Frame(root, width=self.panel_width(width))
        right.pack(side="right", fill="y", padx=(0, 18), pady=(14, 14))
        right.pack_propagate(False)
        tk.Frame(root, bg=LINE, width=1).pack(side="right", fill="y", padx=18)
        self.action = ttk.Button(right, text="开始统计", style="Go.TButton", command=self.toggle)
        self.action.pack(side="bottom", fill="x", pady=(8, 0), ipady=3)
        actions = ttk.Frame(right)
        actions.pack(side="bottom", fill="x")
        self.review = ttk.Button(actions, text="复核与修正", width=0, command=self.review_events)
        self.review.pack(side="left", expand=True, fill="x", padx=(0, 5))
        self.export = ttk.Button(actions, text="保存报表", width=0, command=self.save_report)
        self.export.pack(side="left", expand=True, fill="x", padx=(0, 5))
        self.folder = ttk.Button(actions, text="结果目录", width=0, command=self.open_folder)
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
        classification = ttk.Frame(panel)
        classification.pack(fill="x")
        self.check(classification, "估计男女类别", self.classify, side="left")
        ttk.Label(classification, text="关闭后均计入未判定", foreground=MUTED,
                  font=(FONT, -13)).pack(side="right")
        self.cross_options = ttk.Frame(panel)
        self.anchor = self.field(self.cross_options, "过线位置", "脚点", ["脚点", "框中心"])
        self.margin = self.field(self.cross_options, "缓冲带（像素）", "5")
        self.rearm = self.field(self.cross_options, "折返间隔（秒）", "0.8")
        self.screen_options = ttk.Frame(panel)
        self.stitch_options = ttk.Frame(self.screen_options)
        ttk.Label(self.stitch_options, text="跨段去重").pack(side="left")
        self.stitch_box = ttk.Combobox(self.stitch_options, textvariable=self.stitch_mode,
                                       values=list(STITCH_MODES), state="readonly", width=12)
        self.stitch_box.pack(side="right", ipady=3)
        self.stitch_box.bind("<<ComboboxSelected>>", lambda event: self.enable_controls())
        self.stitch_hint = ttk.Label(self.screen_options, font=(FONT, -13), foreground=MUTED, wraplength=324)
        self.stitch_hint.pack(anchor="w", pady=4)
        self.device_check = self.device_result = self.pending_batch = None
        self.run_device = ""
        self.device = tk.StringVar(value=COUNT_DEVICES[count_preference()])
        row = ttk.Frame(models)
        row.pack(fill="x", pady=3)
        ttk.Label(row, text="计数设备").pack(side="left")
        self.device_box = ttk.Combobox(row, textvariable=self.device, width=24, state="readonly",
                                      values=list(COUNT_DEVICES.values()))
        self.device_box.pack(side="right", ipady=3)
        self.device_box.bind("<<ComboboxSelected>>", self.select_device)
        self.controls.append(self.device_box)
        row = ttk.Frame(models)
        row.pack(fill="x", pady=3)
        self.probe_button = self.button(row, "重新检测", lambda: self.check_device(force=True))
        self.probe_button.configure(style="Small.TButton", width=0)
        self.probe_button.pack(side="right")
        self.device_status = ttk.Label(row, font=(FONT, -13), wraplength=243, foreground=MUTED)
        self.device_status.pack(side="left", fill="x", expand=True)
        self.tabs.bind("<<NotebookTabChanged>>", lambda event: self.inspect_device())
        self.model = ttk.Label(models, wraplength=264, font=(FONT, -14, "bold"))
        self.model.pack(anchor="w", pady=3)
        row = ttk.Frame(models)
        row.pack(fill="x")
        self.button(row, "选择 ONNX", self.choose_model).pack(side="left")
        self.button(row, "恢复默认", self.reset_model).pack(side="left", padx=6)
        ttk.Label(models, text="有效区、排除区和计数线可随分辨率缩放。", foreground=MUTED,
                  font=(FONT, -13)).pack(anchor="w", pady=(7, 0))
        row = ttk.Frame(models)
        row.pack(fill="x", pady=6)
        self.button(row, "保存机位", lambda: self.preset(True)).pack(side="left")
        self.button(row, "加载机位", lambda: self.preset(False)).pack(side="left", padx=6)
        self.example_btn = self.button(models, "加载商场通道示例", lambda: self.preset(False, example=True))
        self.example_btn.pack(anchor="w")
        ttk.Label(models, text="默认整批共用。双击录像可“单独设置”。", foreground=MUTED,
                  font=(FONT, -13)).pack(anchor="w", pady=(5, 0))
        main = ttk.Frame(root)
        root.bind("<Configure>", self.resize_layout, add="+")
        main.pack(fill="both", expand=True, padx=16, pady=(0, 12))
        chooser = ttk.Frame(main)
        chooser.pack(fill="x", pady=(14, 8))
        for label, kind in (("画面人数", "screen"), ("过线计数", "crossing")):
            item = ttk.Radiobutton(chooser, text=label, variable=self.count_mode, value=kind,
                                   command=self.change_count_mode, style="Choice.TRadiobutton")
            item.pack(side="left")
            self.controls.append(item)
        self.axis_bar = ttk.Frame(chooser)
        ttk.Label(self.axis_bar, text="正向", foreground=MUTED, font=(FONT, -13)).pack(side="left", padx=(14, 6))
        self.axis = ttk.Combobox(self.axis_bar, values=list(AXES), state="readonly", width=7)
        self.axis.current(0)
        self.axis.bind("<<ComboboxSelected>>", lambda event: self.enable_controls())
        self.controls.append(self.axis)
        self.axis.pack(side="left", ipady=2)
        for index, label in ((1, "模型与机位"), (0, "统计设置")):
            btn = self.button(chooser, label, lambda idx=index: self.show_options(idx))
            btn.configure(width=0, style="Small.TButton")
            btn.pack(side="right", padx=(6, 0))
        self.title = ttk.Label(main, text="录像预览", width=10, foreground=MUTED, font=(FONT, -13))
        self.title.pack(fill="x", pady=(1, 8))
        info = ttk.Frame(main)
        info.pack(side="bottom", fill="x", pady=(8, 0))
        self.motion_check = ttk.Checkbutton(info, text="只计移动行人", variable=self.moving_only,
                                            command=self.enable_controls)
        self.controls.append(self.motion_check)
        self.rule = ttk.Label(info, foreground=MUTED, font=(FONT, -13))
        self.rule.pack(side="left")
        self.parallel_label = ttk.Label(info, foreground=MUTED, text="并行进程 · 自动", font=(FONT, -13))
        self.parallel_label.pack(side="right")
        tools = ttk.Frame(main)
        tools.pack(side="bottom", fill="x", pady=(10, 0))
        self.toolbars = {}
        first_editor = len(self.controls)
        for kind, modes, commands in (
            ("screen", ("有效区", "排除区"), [("全画面", self.full_frame), ("右侧橱窗", self.window_mask)]),
            ("crossing", ("计数线", "有效区"), [("换向", self.swap), ("中线", self.center_line)])):
            bar = self.toolbars[kind] = ttk.Frame(tools)
            for mode in modes:
                rb = ttk.Radiobutton(bar, text=mode, variable=self.mode, value=mode,
                                     command=self.switch_mode, style="Choice.TRadiobutton")
                self.controls.append(rb)
                rb.pack(side="left")
            divider(bar, True, 10)
            for label, fn in [("撤销", self.undo), ("清除", self.clear)] + commands:
                btn = self.button(bar, label, fn)
                btn.configure(width=0, style="Small.TButton")
                btn.pack(side="left", padx=(0, 5))
        self.check(tools, "单独设置", self.custom, self.scope, side="right")
        self.edit_buttons = self.controls[first_editor:]
        self.canvas = tk.Canvas(main, bg=SOFT, width=1, height=1, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", self.render)
        self.canvas.bind("<Button-1>", self.click)
        self.canvas.bind("<Motion>", self.hover)
        self.canvas.bind("<B1-Motion>", self.drag_shape)
        self.canvas.bind("<ButtonRelease-1>", self.release)
        self.canvas.bind("<Button-3>", lambda e: self.undo())
        self.canvas.bind("<Escape>", self.cancel_drag)
        self.canvas.bind("<FocusOut>", self.cancel_drag)
        self.canvas.bind("<Control-z>", lambda e: self.undo())
        self.import_folder = self.button(self.canvas, "选择文件夹", self.choose_folder)
        self.import_folder.configure(style="Go.TButton", width=13)
        self.explain_controls()
        self.change_count_mode()
        self.use_model(last_model(), remember=False)

    def header(self, root):
        from app_menu import SettingsMenu
        header = ttk.Frame(root)
        header.pack(fill="x", padx=18, pady=10)
        self.brand = ttk.Label(header, image=self.logo)
        self.brand.pack(side="left", padx=(0, 9))
        ttk.Label(header, text="Flow26", font=(FONT, -22, "bold")).pack(side="left")
        divider(header, True, 14)
        ttk.Label(header, text="客流工作台", font=(FONT, -16, "bold")).pack(side="left")
        self.learning = self.button(header, "学习中心", self.open_learning)
        self.learning.configure(width=0, style="Go.TButton")
        self.learning.pack(side="right", padx=(12, 0))
        self.help = SettingsMenu(header, self)
        self.help.pack(side="right", padx=(5, 0))
        for label, command in (("合并旧表", self.merge), ("男女模型", self.open_attributes),
                               ("视频训练", self.open_trainer), ("一键训练", self.quick_train)):
            btn = self.button(header, label, command)
            btn.configure(width=0, style="Nav.TButton")
            btn.pack(side="right", padx=(5, 0))
        self.current_model = ttk.Label(header, width=4,
                                       font=(FONT, -13), foreground=MUTED)
        self.current_model.pack(side="left", expand=True, fill="x", padx=12)
        divider(root)

    def open_learning(self):
        from learning_ui import open_learning
        open_learning(self)

    def metrics(self, root):
        overview = ttk.Frame(root)
        overview.pack(fill="x", pady=(7, 6), padx=18)
        overview.columnconfigure(0, weight=10, uniform="band")
        overview.columnconfigure(2, weight=11, uniform="band")
        strip = ttk.Frame(overview)
        strip.grid(row=0, column=0, sticky="nsew")
        self.shares = ttk.Label(overview, foreground=MUTED, font=(FONT, -13))
        self.shares.grid(row=1, column=0, sticky="ew", pady=(3, 0))
        tk.Frame(overview, width=1, bg=LINE).grid(row=0, column=1, rowspan=2, sticky="ns", pady=5)
        base = ttk.Frame(overview)
        base.grid(row=0, column=2, rowspan=2, sticky="ew")
        self.counts, self.tiles = {}, {}
        for label in ("总人数", "总人次", "男", "女", "背面", "未判定"):
            tile = self.tiles[label] = ttk.Frame(strip)
            caption = {"总人数": "累计人数", "背面": "其中背面"}.get(label, label)
            ttk.Label(tile, text=caption, foreground=MUTED, font=(FONT, -13)).pack(anchor="w")
            number = self.counts[label] = ttk.Label(tile, font=(FONT, -26, "bold"))
            number.pack(anchor="w")
        self.split_panels, self.split_labels = {}, {}
        for key, title in LABELS.items():
            panel = self.split_panels[key] = ttk.Frame(base)
            heading = self.counts[title] = ttk.Label(panel, font=(FONT, -16, "bold"))
            heading.pack(pady=(3, 0))
            line = self.split_labels[key] = ttk.Label(panel, width=1, anchor="center",
                                                      foreground=MUTED, font=(FONT, -12))
            line.pack(fill="x", pady=(3, 0))
        self.set_counts(0, 0)
        divider(root)

    def footer(self, root):
        footer = ttk.Frame(root)
        footer.pack(side="bottom", fill="x", padx=18, pady=7)
        self.credit = ttk.Label(footer, text=CREDIT, foreground=MUTED, font=(FONT, -13))
        self.credit.pack(side="right", padx=(16, 0))
        self.question = question_button(footer)
        self.data_folder = ttk.Button(footer, text="数据目录", command=self.open_data_folder,
                                      width=0, style="Question.TButton")
        self.data_folder.pack(side="right")
        self.status = ttk.Label(footer, width=10, font=(FONT, -13), foreground=MUTED)
        self.status.pack(side="left", fill="x", expand=True)
        track = tk.Frame(root, bg=LINE, height=4)
        track.pack(side="bottom", fill="x")
        self.bar = ttk.Progressbar(track, maximum=100)
        self.bar.place(relwidth=1, relheight=1)

    def explain_controls(self):
        """Overlay short hints without overwriting task feedback or progress."""
        hints = {
            "一键训练": "用勾选的录像抽帧。确认行人框后，程序会训练并对比新旧模型。",
            "视频训练": "管理不同训练项目，手动调整样本、训练轮数和续训权重。",
            "男女模型": "导入和管理已确认的分类照片，训练或更换分类模型。",
            "合并旧表": "把多份已有报表合并成一份 Excel，无需重跑视频。",
            "学习中心": "查看新旧模型的验证结果，管理正在使用的行人模型。",
            "画面人数": "默认只计移动行人。每条轨迹只计一次，无需画线。",
            "只计移动行人": "固定 RGB 机位，至少 3 帧有效检测且有横向或纵向位移。停下不重计，未判定也计入。",
            "过线计数": "只统计穿越计数线的人次。一个人折返时可以再次计入。",
            "统计设置": "调整检测置信度、并行进程和连续确认帧数等参数。",
            "模型与机位": "选择 CPU 或 NVIDIA GPU，检测显卡，更换模型或保存机位设置。",
            "选择文件夹": "导入文件夹里的录像。勾选“含子目录”还会读取下级文件夹。",
            "选择视频": "导入单段或多段录像。按住 Ctrl 或 Shift 可多选。",
            "含子目录": "在下次选择文件夹时生效。取消勾选则只读取当前目录。",
            "仅失败": "选中本批出错的视频，再点“开始统计”即可重试。请先保存已完成的结果。",
            "有效区": "在画面上点击至少三个点。只有区域内的目标才参与统计。",
            "排除区": "在画面上点击至少三个点，圈出不应计入的反光、橱窗或其他区域。",
            "计数线": "依次点击两点或多点画线。绿色箭头指向正向，橙色指向反向。",
            "单独设置": "只为当前预览片段调整机位。取消勾选将还原整批共享设置。",
            "撤销": "回退上一次绘制、拖动或清除。也可以在预览上单击鼠标右键。",
            "清除": "清空正在编辑的区域或计数线，其他设置保持不变。",
            "全画面": "清除有效区和排除区，恢复统计整幅画面。",
            "右侧橱窗": "套用右侧橱窗排除示例。请根据实际画面调整红框。",
            "中线": "在画面中央放置一条水平计数线。",
            "换向": "反转当前计数线的正向和反向。",
            "复核与修正": "统计完成后可回看记录，筛选未判定、修正分类或补录。",
            "保存报表": "统计完成后可将本批结果保存为 Excel。",
            "结果目录": "保存报表后，打开最近一次保存报表的文件夹。",
            "数据目录": "打开安装目录下的 Flow26Data，查看训练样本、报表和设置。",
        }
        tip = ttk.Label(self.status, font=(FONT, -13), foreground=INK, anchor="w")

        def explain(widget, text):
            if self.running:
                return
            if widget in self.edit_buttons and not self.video:
                text = "请先选择视频或文件夹，再在预览中调整机位。"
            tip.configure(text=text)
            tip.place(x=0, y=0, relwidth=1, relheight=1)

        targets = {self.axis: "按行人框中心从起点到终点的位移分组，与脸朝哪边无关。选向下时，下为正、上为反。横穿或折返回原处可能方向未定。",
                   self.help: "调整统计与模型设置，按 F1 查看说明，或检查软件更新。",
                   self.action: "勾选录像后开始批量统计。全部处理结束后统一保存报表。"}
        for widget in [*self.controls, self.data_folder, self.review, self.export, self.folder]:
            if widget.winfo_toplevel() is self.root and "text" in widget.keys():
                label = widget.cget("text")
                if label in hints:
                    targets[widget] = hints[label]
        for widget, text in targets.items():
            for event in ("<Enter>", "<FocusIn>"):
                widget.bind(event, lambda e, text=text: explain(e.widget, text), add="+")
            for event in ("<Leave>", "<FocusOut>", "<Button-1>", "<KeyPress>"):
                widget.bind(event, lambda e: tip.place_forget(), add="+")

    def queue_widgets(self, panel):
        header = ttk.Frame(panel)
        header.pack(fill="x", pady=(0, 9))
        ttk.Label(header, text="待测列表", font=(FONT, -17, "bold")).pack(side="left")
        self.queue_total = ttk.Label(header, text="已选 0 / 0", width=1, foreground=MUTED, font=(FONT, -13))
        for title, fn in (("选择文件夹", self.choose_folder), ("选择视频", self.choose_video)):
            btn = self.button(header, title, fn)
            btn.configure(style="Small.TButton", width=0)
            btn.pack(side="right", padx=(6, 0))
        self.queue_total.pack(side="left", expand=True, fill="x", padx=(9, 0))
        marks = ttk.Frame(panel)
        marks.pack(fill="x", pady=(0, 8))
        chk = ttk.Checkbutton(marks, variable=self.recursive, text="含子目录")
        chk.pack(side="right")
        self.controls.append(chk)
        self.mark_buttons = []
        for label, mode in (("全选", "all"), ("全不选", "none"), ("反选", "invert")):
            b = self.button(marks, label, lambda op=mode: self.mark_all(op))
            self.mark_buttons.append(b)
            b.configure(width=0, style="Flat.TButton")
            b.pack(side="left")
        self.failed_filter = self.button(marks, "仅失败", lambda: self.mark_all("failed"))
        self.failed_filter.configure(width=0, style="Flat.TButton")
        self.failed_filter.pack(side="left")
        self.row_info = ttk.Label(panel, text="勾选后参与统计，双击文件名预览", width=10,
                                  font=(FONT, -13), foreground=MUTED)
        self.row_info.pack(side="bottom", fill="x", pady=(2, 10))
        self.queue_counter = ttk.Label(panel, foreground=INK, font=(FONT, -13),
                                       text="导入后自动勾选全部录像")
        self.queue_counter.pack(side="bottom", fill="x", pady=(10, 2))
        listing = ttk.Frame(panel)
        listing.pack(fill="both", expand=True)
        self.empty_queue = ttk.Label(listing, text="尚未导入录像", foreground=MUTED, font=(FONT, -14))
        self.icons = {}
        for value in (True, False):
            im = Image.new("RGBA", (19, 19))
            draw = ImageDraw.Draw(im)
            color = INK if value else "#9ca3ac"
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
        style.map("Queue.Treeview", background=[("selected", "#e9edf2")], foreground=[("selected", INK)])
        self.table = ttk.Treeview(listing, columns=("clip","state","all","male","female","back","unknown"),
                                  style="Queue.Treeview", height=5, selectmode="browse")
        self.table.column("#0", width=32, minwidth=32, stretch=False, anchor="center")
        self.table.heading("#0", text="选", command=self.flip_all)
        scroll = ttk.Scrollbar(listing, orient="vertical", command=self.table.yview,
                               style="Queue.Vertical.TScrollbar")
        scroll.pack(side="right", fill="y")
        self.table.configure(yscrollcommand=scroll.set)
        for col, title, size in zip(self.table["columns"], ("录像文件","状态","人数","男","女","其中背面","未判"),
                                     (88, 70, 42, 34, 34, 62, 42)):
            self.table.heading(col, text=title)
            self.table.column(col, width=size, minwidth=size,
                              stretch=col=="clip", anchor="w" if col=="clip" else "center")
        self.table.pack(fill="both", expand=True)
        self.empty_queue.place(relx=0.5, rely=0.55, anchor="center")
        self.empty_queue.lift()
        self.table.bind("<Button-1>", self.queue_click)
        self.table.bind("<Double-1>", self.queue_double)
        self.table.bind("<Return>", self.select_row)
        self.table.bind("<space>", self.queue_space)
        self.table.bind("<Control-a>", lambda e: self.mark_all("all"))
        self.root.bind("<Control-a>", lambda e: self.mark_all("all"))
        self.table.bind("<<TreeviewSelect>>", self.row_details)
        for tag, color in (("error", "#bd403a"), ("done", "#147454"), ("running", "#2157a4"), ("skip", "#788899")):
            self.table.tag_configure(tag, foreground=color)

    @staticmethod
    def panel_width(width):
        return max(350, min(540, int(width*0.385)))

    def resize_layout(self, event):
        if event.widget is not self.root:
            return
        width = self.panel_width(event.width)
        self.queue_panel.configure(width=width)
        self.configure_columns(width)

    def configure_columns(self, width):
        cols = ["clip", "state", "all", "male", "female", "unknown"]
        if self.screen and width >= 450:
            cols.append("back")
        if tuple(cols) != self.table["displaycolumns"]:
            # Tk may retain the old stretched filename width when a column reappears.
            self.table.column("clip", width=self.table.column("clip", "minwidth"))
            self.table.configure(displaycolumns=cols)
            self.row_details()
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
        self.motion_check.pack_forget()
        if self.screen:
            self.axis_bar.pack(side="left")
            self.motion_check.pack(side="left", before=self.rule, padx=(0, 12))
        self.example_btn.configure(text="加载右侧橱窗排除示例" if self.screen else "加载商场通道示例")
        for tile in self.tiles.values():
            tile.pack_forget()
        for key, panel in self.split_panels.items():
            panel.pack_forget()
            if key != "unknown" or self.screen:
                panel.pack(side="left", fill="x", expand=True, padx=(1 if key != "forward" else 0, 0))
        names = (("总人数", "男", "女", "未判定", "背面") if self.screen else
                 ("总人次", "男", "女", "未判定"))
        for key in names:
            self.tiles[key].pack(side="left", expand=True, fill="x")
        self.configure_columns(self.queue_panel.winfo_width())
        self.reset_editor()
        self.mode.set(self.default_mode())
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
        self.record_edit()
        src = Path(__file__).resolve().parent / "presets/shop-window.json"
        mask = json.loads(src.read_text(encoding="utf8"))
        self.exclusion = rescale(mask["exclude_roi"], mask["reference_size"], self.first.size)
        self.mode.set("排除区")
        self.save_gate()
        self.switch_mode()
        self.status.configure(text="拖动红框内部移动排除区，拖动圆点调整边界。右键撤销。")

    def full_frame(self):
        if self.region or self.exclusion:
            self.record_edit()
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

    def count_choice(self):
        return next(key for key, label in COUNT_DEVICES.items() if label == self.device.get())

    def select_device(self, event=None):
        try:
            path = storage.ensure_settings() / "count_device.json"
            if path.resolve() != path:
                raise ValueError("请勿使用链接文件保存计数设备。")
            _save_json(path, {"device": self.count_choice()})
        except (OSError, ValueError, RuntimeError) as exc:
            messagebox.showwarning("仅本次生效", f"无法保存计数设备。{exc}", parent=self.options_window)
        self.inspect_device()

    def inspect_device(self):
        if self.tabs.index("current") != 1:
            return
        if self.count_choice() != "cpu" and self.device_result is None and WINDOWS_COUNT:
            self.check_device()
        else:
            self.show_device()

    def show_device(self):
        choice, result = self.count_choice(), self.device_result
        if self.device_check is not None:
            text = "正在试运行当前模型，首次可能需要几分钟…"
        elif choice == "cpu":
            text = "已选 CPU"
            if result:
                text += "。可用显卡 " + result["name"] if result["device"] == "cuda" else "。" + result["reason"]
        elif result is None:
            text = "开始前试运行当前模型。" if WINDOWS_COUNT else "默认使用 CPU。可点击重新检测。"
        elif result["device"] == "cuda":
            text = "CUDA 可用 · " + result["name"]
        else:
            text = ("自动使用 CPU。" if choice == "auto" else "GPU 不可用。") + result["reason"]
        # Bound long driver errors to two lines at minimum window size.
        if len(text) > 32 and result and result["device"] != "cuda":
            self.device_status.configure(text=text[:22] + "… 查看详情", cursor="hand2", foreground="#2157a4")
            self.device_status.bind("<Button-1>", lambda e: messagebox.showinfo(
                "计数设备", text, parent=self.options_window))
        else:
            self.device_status.unbind("<Button-1>")
            self.device_status.configure(text=text, cursor="",
                                         foreground="#147454" if text.startswith("CUDA 可用") else MUTED)

    def check_device(self, force=False):
        if self.device_check is not None:
            return
        if not force and not WINDOWS_COUNT:
            if self.device_result is None:
                self.device_result = dict(device="cpu", name="CPU", reason="当前平台未自动试算 GPU。")
            self.device_ready()
            return
        results = self.device_check = Queue()
        self.probe_button.state(["disabled"])
        self.show_device()
        threading.Thread(target=_detect_device, args=(self.weights, results), daemon=True).start()

        def poll_probe():
            if self.device_check is not results:
                return
            try:
                self.device_result = results.get_nowait()
            except Empty:
                self.root.after(70, poll_probe)
                return
            self.device_check = None
            self.device_ready()
        self.root.after(50, poll_probe)

    def device_ready(self):
        self.show_device()
        if not self.running:
            self.probe_button.state(["!disabled"])
        if self.pending_batch is None:
            return
        options = self.pending_batch
        self.pending_batch = None
        self.running = False
        self.enable_controls()
        result = self.device_result
        self.status.configure(text="已检测 " + result["name"] if result["device"] == "cuda"
                              else "显卡未通过试算。" + result["reason"])
        if self.count_choice() == "cuda" and result["device"] != "cuda":
            messagebox.showerror("无法使用 NVIDIA GPU", result["reason"] +
                                 "\n请在“模型与机位”中重新检测，或选择自动、CPU。", parent=self.root)
            return
        options["device"] = result["device"]
        if self.may_replace_results():
            self.launch(options)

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
        rear = f"    其中背面 {x['back']}" if self.screen else ""
        stats = f"男 {x['male']}    女 {x['female']}    未判定 {x['unknown']}{rear}"
        if x["all"] == "—":
            stats = "双击预览"
        data = self.progress.get(int(row), {})
        matrix = data.get("motion" if self.screen else "breakdown", {})
        if matrix:
            stats = "\n".join(f"{LABELS[key]} {sum(c.values())}    ·    {split_text(c)}"
                              for key, c in matrix.items())
            if self.screen and "back" not in self.table["displaycolumns"]:
                stats = f"其中背面 {x['back']} 人\n" + stats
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
        # A previous model's late CUDA test cannot approve this one.
        self.device_result = self.device_check = None
        self.probe_button.state(["!disabled"])
        self.weights = path
        name = detector_name(path)
        if path:
            p = Path(path)
            if p.name == "best.onnx" and len(p.parents) > 2:
                name = f"训练版 · {p.parents[2].name[:15]}"
        self.model.configure(text=f"行人检测 · {name}")
        self.current_model.configure(text=name)
        self.show_device()
        if self.pending_batch is not None:
            self.toggle()
        self.inspect_device()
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
        open_attributes(self.root, project_home(), self.use_model, self.weights)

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
        self.status.configure(text=f"已保存{'复核表' if review else '报表'}    {self.batch_summary()}    ·    {path.name}")
        self.enable_controls()

    def batch_summary(self):
        bad = sum(bool(r.get("error")) for r in self.results)
        stitched = sum(r.get("stitched_count", 0) for r in self.results)
        checked = any("stitched_count" in r for r in self.results)
        suffix = f"，跨段去重 {stitched} 条" if checked else ""
        device = self.run_device + " · " if self.run_device else ""
        return f"{device}成功 {len(self.results)-bad} 段，失败 {bad} 段{suffix}"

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
        if self.videos and self.stitch_mode.get() == "已确认连续":
            self.stitch_mode.set("自动判断")
        self.report_dialog = self.original_output = None
        self.videos, self.results, self.progress, self.output = files, [], {}, None
        self.run_indices, self.run_videos = [], []
        self.checked = set(range(len(files)))
        self.first, self.video = first, p
        self.overrides.clear()
        self.custom.set(False)
        self.run_axis = None
        self.run_mode = None
        self.mode.set("有效区" if self.screen else "计数线")
        self.reset_editor()
        self.region, self.exclusion = [], []
        self.empty_queue.place_forget()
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
        self.points = []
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
        self.reset_editor()
        self.mode.set(self.default_mode())
        self.switch_mode()

    def default_mode(self):
        if not self.screen:
            return "计数线"
        return "排除区" if self.exclusion else "有效区"

    def switch_mode(self):
        self.fresh = True
        self.preview = None
        self.drag = self.drag_preview = None
        self.edit_tip()
        self.render()
        self.enable_controls()

    def edit_tip(self):
        who = "仅本片" if self.custom.get() else "整批共享"
        kind = self.mode.get()
        if not self.video:
            self.status.configure(text="本地处理    ·    录像与训练数据保存在这台电脑上")
            return
        if len(self.editing()) >= (2 if kind == "计数线" else 3):
            tip = f"拖动{kind}移位，拖圆点调整。右键撤销，点“清除”重画。"
        elif kind == "计数线":
            tip = "沿入口依次点击至少两点，右键撤销。绿色箭头表示正向。"
        elif kind == "排除区":
            tip = "拖出矩形，或点击至少 3 个点画多边形。红框内的目标不计入。"
        elif self.screen and not self.region:
            tip = "默认统计全画面。可拖出矩形或点击至少 3 个点限定有效区。"
        else:
            tip = "沿有效区点击至少 3 个点，自动闭合。清除后可以拖出矩形。"
        self.status.configure(text=f"{who}  ·  {tip}")

    def scope(self):
        if not self.video:
            self.custom.set(False)
            return
        if self.custom.get():
            self.save_gate()
        else:
            self.overrides.pop(str(self.video), None)
            self.display_gate(self.default_gate)
        self.reset_editor()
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
                self.record_edit()
                self.display_gate(obj)
                self.mode.set(self.default_mode())
                self.switch_mode()
                self.save_gate()
                if example:
                    if not self.screen:
                        self.anchor.set("脚点")
                    self.hide_options()
                    self.status.configure(text="拖动红框移动排除区，拖动圆点调整边界。" if self.screen else
                                          "商场通道示例 · 已按脚点设线，请对照入口调整。朝镜头为正向。")
        except Exception as exc:
            messagebox.showerror("机位设置错误", str(exc), parent=self.root)

    def center_line(self):
        if self.first:
            if not self.screen:
                self.record_edit()
            w, h = self.first.size
            self.points = [(0, h//2), (w-1, h//2)]
            self.mode.set("有效区" if self.screen else "计数线")
            self.fresh = True
            self.save_gate()

    def swap(self):
        if len(self.points) < 2:
            return
        self.record_edit()
        self.points.reverse()
        self.save_gate()

    def editing(self):
        return {"有效区": self.region, "排除区": self.exclusion, "计数线": self.points}[self.mode.get()]

    def record_edit(self):
        self.changes.append((self.mode.get(), self.fresh, self.current_gate()))

    def reset_editor(self):
        self.drag = self.drag_preview = None
        self.changes.clear()

    def clear(self):
        if self.editing():
            self.record_edit()
            self.editing().clear()
            self.fresh = False
            self.save_gate()
            self.edit_tip()

    def undo(self):
        if self.running:
            return
        if self.drag:
            self.cancel_drag()
        elif self.changes:
            mode, self.fresh, gate = self.changes.pop()
            self.mode.set(mode)
            self.display_gate(gate)
            self.save_gate()
            self.edit_tip()

    def target_at(self, mouse):
        coords = view_points(self.editing(), self.first.size, self.rect)
        return hit_test(coords, mouse, self.mode.get() != "计数线")

    def hover(self, event):
        if not self.video or self.running or self.drag:
            return
        target = self.target_at((event.x, event.y))
        cursor = "crosshair" if target is None else ("fleur" if target == "move" else "hand2")
        self.canvas.configure(cursor=cursor)

    def click(self, event):
        if self.running:
            return
        if not self.video:
            self.choose_folder()
            return
        mouse = (event.x, event.y)
        x, y, w, h = self.rect
        target = self.target_at(mouse)
        if getattr(event, "state", 0) & 1:
            target = None  # Shift+click allows concave polygons inside the current outline.
        if target is None and not (x <= event.x < x+w and y <= event.y < y+h):
            return
        self.canvas.focus_set()
        if not self.editing() and self.mode.get() != "计数线":
            target = "rectangle"
        self.drag = Drag(mouse, target, list(self.editing()), self.rect)

    def cancel_drag(self, event=None):
        if self.drag:
            self.drag = self.drag_preview = None
            self.render()
            self.edit_tip()

    def drag_shape(self, event):
        if not self.drag or self.drag.target is None:
            return
        self.drag_preview = self.drag.preview((event.x, event.y), self.first.size)
        self.status.configure(text="松开鼠标应用调整，按 Esc 取消。")
        self.render()

    def release(self, event):
        if not self.drag or self.running:
            return
        drag = self.drag
        self.drag = self.drag_preview = None
        candidate = drag.preview((event.x, event.y), self.first.size)
        if drag.target in (None, "rectangle") and not drag.moving:
            x, y, w, h = drag.rect
            pt = rescale([(drag.origin[0]-x, drag.origin[1]-y)], (w, h), self.first.size)[0]
            if self.fresh and self.mode.get() == "计数线":
                candidate = []
            candidate.append(pt)
        if candidate == drag.points:
            self.edit_tip()
            self.render()
            return
        try:
            check_shape(candidate, self.mode.get() != "计数线")
        except ValueError as exc:
            self.render()
            self.status.configure(text=f"已保留原形状。{exc}")
            return
        self.record_edit()
        self.editing()[:] = candidate
        self.fresh = False
        self.save_gate()
        self.edit_tip()
        self.hover(event)

    def effective_stitch_mode(self):
        return STITCH_MODES[self.stitch_mode.get()] if self.screen and self.moving_only.get() else "off"

    def enable_controls(self):
        for widget in self.controls:
            widget.state(["disabled" if self.running else "!disabled"])
        if self.device_check is not None:
            self.probe_button.state(["disabled"])
        for button in self.edit_buttons:
            button.state(["disabled" if self.running or not self.video else "!disabled"])
        if self.video and not self.running:
            for button in self.edit_buttons:
                disabled = {"撤销": not self.changes, "清除": not self.editing(),
                            "换向": len(self.points) < 2}.get(button.cget("text"))
                if disabled:
                    button.state(["disabled"])
        for button in self.mark_buttons:
            button.state(["disabled" if self.running or not self.videos else "!disabled"])
        can_retry = any(v["state"] == "error" for v in self.progress.values())
        self.failed_filter.state(["!disabled" if can_retry and not self.running else "disabled"])
        self.action.state(["!disabled" if self.running or self.checked else "disabled"])
        if not self.running:
            self.action.configure(text=(f"开始统计   ·   已选 {len(self.checked)} 段"
                                        if self.checked else "开始统计"))
        self.folder.state(["!disabled" if self.output and self.output.exists() and not self.running else "disabled"])
        for widget in (self.review, self.export):
            widget.state(["!disabled" if self.results and not self.running else "disabled"])
        self.export.configure(style="Go.TButton" if self.results and not self.output else "TButton")
        stitch = self.effective_stitch_mode()
        if self.screen and self.moving_only.get():
            self.stitch_options.pack(before=self.stitch_hint, fill="x", pady=3)
            self.stitch_box.state(["disabled" if self.running else "!disabled"])
            self.stitch_hint.configure(text=STITCH_HINTS[stitch])
        else:
            self.stitch_options.pack_forget()
            self.stitch_box.state(["disabled"])
            self.stitch_hint.configure(text="每段分别统计。勾选“只计移动行人”可设置跨段去重。")
        screen_run = self.screen and self.run_mode == "screen"
        motion_changed = screen_run and self.run_moving_only != self.moving_only.get()
        stitch_changed = screen_run and self.run_stitch_mode is not None and self.run_stitch_mode != stitch
        direction = AXES[self.axis.get()]
        axis_changed = screen_run and self.run_axis is not None and direction != self.run_axis
        directions = {"down": "向下为正，向上为反", "up": "向上为正，向下为反",
                      "right": "向右为正，向左为反", "left": "向左为正，向右为反"}
        if axis_changed:
            self.rule.configure(text=directions[direction] + "，需重新统计。", foreground=INK)
        elif motion_changed:
            scope = "仅移动行人" if self.run_moving_only else "含静止行人"
            self.rule.configure(text=f"上次{scope}，改动需重新统计。", foreground=INK)
        elif stitch_changed:
            self.rule.configure(text="跨段去重已更改，需重新统计。", foreground=INK)
        else:
            self.rule.configure(text=directions[direction] + "，按起终点判断。" if self.screen else
                                "未判定计入总数，可在“复核与修正”中筛选。", foreground=MUTED)
        previous = self.results and (self.run_mode != self.count_mode.get() or motion_changed or stitch_changed or axis_changed)
        self.review.configure(text="复核上次结果" if previous else "复核与修正")
        self.canvas.configure(cursor="arrow" if self.running else ("crosshair" if self.video else "hand2"))

    def set_counts(self, forward, reverse, male=0, female=0, unknown=0, back=0, *, reset=True):
        if reset:
            self.directions = empty_motion()
        values = {"总人数": male+female+unknown, "总人次": forward+reverse, "正向": forward,
                  "反向": reverse, "男": male, "女": female, "背面": back, "未判定": unknown}
        self.shares.configure(text=appearance_text(male, female, values["总人数" if self.screen else "总人次"]))
        for label, widget in self.counts.items():
            if label in LABELS.values():
                continue
            number = f"{values[label]:,}"
            size = 26 if len(number) <= 5 else 20 if len(number) <= 7 else 15
            widget.configure(text=number, font=(FONT, -size, "bold"))
        for key, counts in self.directions.items():
            title = LABELS[key]
            self.counts[title].configure(text=f"{title}  {sum(counts.values()):,}")
            text = split_text(counts)
            self.split_labels[key].configure(text=text, font=(FONT, -11 if len(text) > 18 else -12))

    def render(self, event=None):
        canvas = self.canvas
        cw, ch = canvas.winfo_width(), canvas.winfo_height()
        canvas.delete("all")
        if self.first is None:
            canvas.configure(bg="#f6f7f8")
            canvas.create_text(cw/2, ch/2-54, text="导入录像", font=(FONT, -21, "bold"), fill=INK)
            canvas.create_text(cw/2, ch/2-19, text="批量导入整个文件夹，或在右侧选择单段视频",
                               font=(FONT, -14), fill=MUTED)
            canvas.create_window(cw/2, ch/2+25, window=self.import_folder)
            canvas.create_text(cw/2, ch/2+70, text="MP4   ·   AVI   ·   MOV   ·   MKV   ·   更多格式",
                               font=(FONT, -12), fill=MUTED)
            return
        canvas.configure(bg=INK)
        image = self.preview if self.preview is not None else self.first
        x, y, w, h = self.rect = fit(*image.size, cw, ch)
        if (self.preview is not None or self.frame_cache is not image
                or (self.photo.width(), self.photo.height()) != (w, h)):
            self.photo = ImageTk.PhotoImage(image.resize((w, h), Image.Resampling.BILINEAR))
            self.frame_cache = image if self.preview is None else None
        canvas.create_image(x, y, image=self.photo, anchor="nw")
        if self.preview is not None:
            return
        if self.drag and self.rect != self.drag.rect:
            self.drag = self.drag_preview = None
            self.edit_tip()
        overlays = ((self.region, True, GREEN), (self.exclusion, True, "#ff7267")) if self.screen else (
            (self.region, True, ORANGE), (self.points, False, GREEN))
        line_coords = []
        for pts, closed, color in sorted(overlays, key=lambda part: part[0] is self.editing()):
            active = pts is self.editing()
            if active and self.drag_preview is not None:
                pts = self.drag_preview
            coords = view_points(pts, self.first.size, self.rect)
            if not closed:
                line_coords = coords
            if len(coords) >= 2:
                path = coords + ([coords[0]] if closed and len(coords)>2 else [])
                canvas.create_line(*path, fill=INK, width=5)
                canvas.create_line(*path, fill=color, width=3, dash=(7, 3) if closed else ())
            for px, py in coords:
                if active:
                    canvas.create_oval(px-7, py-7, px+7, py+7, fill=PAPER, outline=INK, width=2)
                    canvas.create_oval(px-3, py-3, px+3, py+3, fill=color, outline="")
                else:
                    canvas.create_oval(px-3, py-3, px+3, py+3, fill=color, outline=INK, width=1)
        coords = line_coords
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
        indices = [i for i in range(len(self.videos)) if i in self.checked]
        selected = [self.videos[i] for i in indices]
        if not selected:
            raise ValueError("请在右侧待测列表中勾选视频。")
        # Breaks are offsets in the selected list, not row numbers in the original queue.
        breaks = [i for i in range(1, len(indices)) if indices[i] != indices[i-1] + 1]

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
                    moving_only=self.screen and self.moving_only.get(),
                    stitch_mode=self.effective_stitch_mode(), stitch_breaks=breaks,
                    overrides=custom, weights=self.weights, screen_direction=AXES[self.axis.get()],
                    workers=workers, device=self.count_choice(),
                    confidence=confidence, skip_frames=stride, margin=margin, confirm_frames=confirm,
                    rearm_seconds=rearm, anchor="foot" if not self.screen and self.anchor.get()=="脚点" else "center",
                    classify=self.classify.get(), attribute_model=str(model), attribute_threshold=threshold)

    def toggle(self):
        if self.pending_batch is not None:
            self.pending_batch = None
            self.running = False
            if self.closing:
                self.root.destroy()
                return
            self.enable_controls()
            self.status.configure(text="已取消启动。")
            return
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
        if options["device"] != "cpu":
            self.pending_batch = options
            self.running = True
            self.enable_controls()
            self.action.configure(text="取消启动")
            self.status.configure(text="正在检测 NVIDIA GPU，首次试算可能需要几分钟…")
            self.check_device()
        elif self.may_replace_results():
            self.launch(options)

    def launch(self, options):
        self.draft = self.draft.next_batch()
        self.report_dialog = self.original_output = None
        self.run_axis = options.get("screen_direction")
        self.run_mode = options["count_mode"]
        self.run_moving_only = options["moving_only"]
        self.run_stitch_mode = options["stitch_mode"]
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
        self.run_device = "CUDA" if options["device"] == "cuda" else "CPU"
        if options["device"] == "cpu" and self.count_choice() == "auto":
            self.run_device = "CPU（自动回退）"
        self.status.configure(text=f"{self.run_device} · 启动 {self.parallel} 个进程…")
        self.last_preview = self.last_rotate = 0.
        self.preview_index = -1
        options["stop"] = self.stop
        threading.Thread(target=_run, args=(options, self.messages), daemon=True).start()
        self.root.after(50, self.poll)

    def on_progress(self, data):
        i = self.run_indices[data["index"]]
        pic = data.pop("preview", None)
        if self.screen:
            data = {**data, **screen_counts(data)}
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
        self.status.configure(text=f"{self.run_device} · {self.parallel} 个进程    已处理 {data['completed']} / {len(self.run_videos)}    {data['video']}")
        now = time.monotonic()
        if pic is not None and now-self.last_preview >= .10:
            if self.preview_index != i:
                if now-self.last_rotate < 2.0 and self.progress.get(self.preview_index, {}).get("state")=="running":
                    return
                self.last_rotate = now
                self.preview_index = i
            self.last_preview = now
            self.preview = Image.fromarray(cv2.cvtColor(pic, cv2.COLOR_BGR2RGB))
            heading = preview_text(data.get("visible"))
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
            self.bar["value"] = 100
            self.status.configure(text=f"检测完成    {self.batch_summary()}    ·    尚未保存")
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
        fresh = not storage.settings_dir().exists()
        storage.prepare_desktop()
    except (OSError, ValueError) as exc:
        window.withdraw()
        messagebox.showerror("无法写入安装目录",
                             f"无法使用 {storage.DATA_ROOT}。\n{exc}\n"
                             "请检查安装目录的写入权限和可用空间，或将 Flow26 安装在有写入权限的目录。",
                             parent=window)
        window.destroy()
        sys.exit(1)
    if fresh:
        import attributes
        if attributes.BALANCED.is_file() and not attributes.ACTIVE.exists():
            try:
                attributes._set_active(attributes.BALANCED)
            except Exception as exc:
                messagebox.showwarning("无法启用轮廓辅助", f"将使用内置 0230。请在男女模型中检查版本。\n{exc}", parent=window)
    App(window)
    from app_update import check_on_start
    check_on_start(window)
    window.mainloop()
