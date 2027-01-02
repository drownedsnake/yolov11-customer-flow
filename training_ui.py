"""Local video import, person-box review and YOLO training in one Tk window."""

import threading
from collections import Counter
import tkinter as tk
from pathlib import Path, PureWindowsPath
from queue import Empty, Queue
from tkinter import filedialog, messagebox, simpledialog, ttk

from PIL import Image, ImageTk

from local_app import CREDIT, FONT, GREEN, INK, MUTED, ORANGE, PAPER, fit, question_button
from storage import ensure_project, legacy_project, projects_dir, training_project
from video_dataset import extract_videos, list_samples, save_labels

AUTO_DEVICE = "行人检测训练 · 优先 NVIDIA，自动切换 CPU"
TAG_TEXT = {"male": "男", "female": "女", "unknown": "未判定"}


def named_project(name):
    """The field is a single Windows folder name, never a source or destination path."""
    if (not name or name != name.strip() or name.endswith(".") or PureWindowsPath(name).is_reserved()
            or any(ord(c) < 32 or c in '<>:"/\\|?*' for c in name)):
        raise ValueError("请输入有效的项目名称。不能使用路径、保留名称或末尾的空格和点。")
    return ensure_project(projects_dir() / name)


class _ProjectDialog(simpledialog.Dialog):
    def __init__(self, parent, current, names):
        self.current, self.names = current, names
        super().__init__(parent, title="本地训练项目")

    def body(self, panel):
        ttk.Label(panel, text="选择已有项目，或输入新名称创建项目。").pack(anchor="w", padx=12, pady=(12, 6))
        self.name = ttk.Combobox(panel, values=self.names, width=40)
        self.name.set(self.current)
        self.name.selection_range(0, "end")
        self.name.pack(fill="x", padx=12, ipady=4)
        ttk.Label(panel, text="一键训练使用 Default 项目。所有项目保存在安装目录下。\n" + str(projects_dir()),
                  wraplength=420, foreground=MUTED).pack(anchor="w", padx=12, pady=(10, 0))
        return self.name

    def buttonbox(self):
        bar = ttk.Frame(self)
        bar.pack(fill="x", padx=16, pady=12)
        ttk.Button(bar, text="打开", command=self.ok, style="Go.TButton").pack(side="right")
        ttk.Button(bar, text="取消", command=self.cancel).pack(side="right", padx=6)
        self.bind("<Return>", self.ok)
        self.bind("<Escape>", self.cancel)

    def validate(self):
        try:
            self.result = named_project(self.name.get())
            return True
        except (OSError, ValueError) as exc:
            messagebox.showerror("无法打开项目", str(exc), parent=self)
            return False


def choose_local_project(parent, current):
    former = parent.grab_current()
    try:
        default = ensure_project(training_project())
        names = sorted((p.name for p in projects_dir().iterdir() if p.is_dir() and p.resolve() == p),
                       key=str.casefold)
        return _ProjectDialog(parent, Path(current or default).name, names).result
    except (OSError, ValueError) as exc:
        messagebox.showerror("无法读取安装目录中的项目", str(exc), parent=parent)
    finally:
        if former and former.winfo_exists():
            former.grab_set()


def choose_history(parent, yolo=False):
    old = legacy_project()
    title = "合入往期 Flow26 项目" + (" 或 YOLO 数据集" if yolo else "和分类照片")
    selected = filedialog.askdirectory(parent=parent, title=title + "（只读取原文件）", mustexist=True,
                                       initialdir=str(old if old.is_dir() else projects_dir()))
    if not selected:
        return None
    folder = Path(selected)
    if folder.name == "attribute_photos":
        return folder.parent
    # All three import dialogs can start at an older installation or its data directory.
    for name in ("Flow26Data", "Training"):
        if any((folder / d).is_dir() for d in ("samples", "attribute_photos")):
            return folder
        if (folder / name).is_dir():
            folder /= name
    if folder.name == "Training" and not any((folder / d).is_dir() for d in ("samples", "attribute_photos")):
        return filedialog.askdirectory(parent=parent, title="选择要合入的项目，例如 Default",
                                       initialdir=str(folder), mustexist=True)
    return folder


def merge_history(project, folder, progress, stop):
    """Read an older project without using it as a destination for any new data."""
    from attributes import TAGS, import_photos
    from dataset_import import import_dataset

    project = ensure_project(project)
    folder = Path(folder).resolve()
    if folder.name == "samples" and not (folder / "samples").is_dir() and not (folder / "attribute_photos").is_dir():
        folder = folder.parent
    if folder == project:
        raise ValueError("当前项目已自动包含，无需再次合入。")
    frames, photos = folder / "samples", folder / "attribute_photos"
    if not frames.is_dir() and not photos.is_dir():
        raise ValueError("请选择包含 samples 或 attribute_photos 的 Flow26 训练项目。")
    if any(p.resolve() != p for p in (frames, photos, *(photos / tag for tag in TAGS))):
        raise ValueError("往期项目内的样本和分类照片目录不能是链接。")
    rows = import_dataset(project, frames, progress=progress, stop=stop) if frames.is_dir() else list_samples(project)
    for label in TAGS:
        if (photos / label).is_dir():
            n, duplicates, invalid = import_photos(project, photos / label, label, progress=progress, stop=stop)
            progress(f"已合入 {n} 张分类照片，重复 {duplicates} 张，无效 {invalid} 张。")
    return rows


def open_training(root, on_ready, weights=None, *, project=None):
    existing = getattr(root, "training_window", None)
    if existing and existing.winfo_exists():
        existing.lift()
        return existing
    window = tk.Toplevel(root)
    root.training_window = window
    window.transient(root)
    Training(window, on_ready, weights, project=project)
    window.wait_visibility()
    window.grab_set()
    return window


def run_task(task, project, options, stop, events):
    """Only this worker reads whole projects, extracts frames or runs training."""
    def log(text):
        events.put(("log", str(text)))

    try:
        project = ensure_project(project)
        if task == "train":
            # Manual and quick training must pass the same activation criteria.
            from quick_training import _train_detector

            result = {"activate": False}
            _train_detector(project, options.pop("weights", None), log, stop, result, **options)
            events.put(("model", result))
            return
        if task == "attributes":
            from attributes import sample_inventory, train_attributes
            from attributes_ui import needed

            info = sample_inventory(project, stop=stop)
            if info["conflicts"] or min(info["male"], info["female"]) < 4:
                raise ValueError(needed(info) + " 请在“照片导入 / 分类模型管理”查看有效样本。")
            path = train_attributes(project, progress=log, stop=stop)
            events.put(("attributes", str(path)))
            return
        if task in {"extract", "merge", "history", "folder", "suggest"}:
            try:
                if task == "history":
                    fn = merge_history
                elif task == "merge":
                    from dataset_import import import_dataset
                    fn = import_dataset
                elif task == "suggest":
                    from video_dataset import suggest_existing
                    fn = suggest_existing
                else:
                    fn = extract_videos
                    if task == "folder":
                        from batch_flow import list_videos
                        options["videos"] = list_videos(options.pop("folder"), recursive=True)
                samples = fn(project, **options, progress=log, stop=stop)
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


def training_styles(window):
    """Keep labels and focus rings usable in the small Windows dialogs."""
    style = ttk.Style(window)
    for base in ("Go", "Stop", "Small"):
        style.configure(f"Edit.{base}.TButton", padding=(10, 6))
    style.configure("Edit.TNotebook.Tab", padding=(8, 5))


class Training:
    def __init__(self, window, on_ready, weights, *, quick=False, project=None):
        self.win, self.on_ready, self.weights = window, on_ready, weights
        window.sample_editor = self
        self.project = self.image = self.drag = self.task = None
        self.samples, self.boxes, self.history = [], [], []
        self.tags, self.hints, self.selected = [], [], -1
        self.checkpoint = None
        self.index = self.reviewed = 0
        self.any_boxes = self.reviewed_boxes = False
        self.events = Queue()
        self.closing = False
        self.controls = []
        self.quick = quick
        window.title("Flow26    |    视频训练")
        window.geometry(f"{min(1180, window.winfo_screenwidth()-36)}x{min(760, window.winfo_screenheight()-84)}")
        window.minsize(900, 580)
        window.configure(bg=PAPER)
        window.protocol("WM_DELETE_WINDOW", self.close)

        from app_help import help_button
        training_styles(window)
        header = ttk.Frame(window)
        header.pack(fill="x", padx=18, pady=(12, 10))
        ttk.Label(header, text="一键训练" if quick else "视频训练", font=(FONT, -21, "bold")).pack(side="left")
        self.credit = ttk.Label(header, text=CREDIT, foreground=MUTED, font=(FONT, -13))
        self.credit.pack(side="left", padx=(12, 0))
        self.question = question_button(header)
        self.help = help_button(header, "训练与标注")
        self.help.configure(style="Edit.Small.TButton")
        self.help.pack(side="right", padx=(8, 0))
        if quick:
            self.button(header, "合入往期项目", self.merge_history).pack(side="right")
        else:
            self.button(header, "新建 / 打开项目", self.choose_project).pack(side="right")
        self.path = tk.StringVar(window, value=str(training_project()))
        self.project_name = tk.StringVar(window, value="项目  ·  Default")
        self.path.trace_add("write", lambda *_: self.project_name.set("项目  ·  " + Path(self.path.get()).name))
        ttk.Label(header, textvariable=self.project_name, width=1, foreground=MUTED).pack(
            side="left", fill="x", expand=True, padx=16)
        ttk.Separator(window).pack(fill="x", pady=(0, 12))
        self.settings(window)
        self.editor(window)
        model = Path(weights).name if weights else "YOLO26n"
        self.refresh()
        if not quick:
            self.log(f"预标注模型 · {model}    默认与一键训练共用样本。旧项目请点“合并往期项目”。")
            self.start("open", project or training_project())

    def button(self, parent, title, command, **kwargs):
        kwargs.setdefault("style", "Edit.Small.TButton")
        button = ttk.Button(parent, text=title, command=command, **kwargs)
        self.controls.append(button)
        return button

    def field(self, panel, label, default):
        row = ttk.Frame(panel)
        row.pack(fill="x", pady=3)
        ttk.Label(row, text=label).pack(side="left")
        value = tk.StringVar(value=default)
        entry = ttk.Entry(row, width=10, textvariable=value)
        entry.pack(side="right", ipady=2)
        self.controls.append(entry)
        return value

    def settings(self, window):
        panel = self.sidebar(window)
        self.device_status = tk.StringVar(window, value=AUTO_DEVICE)
        self.readiness = tk.StringVar(window)
        self.action = ttk.Button(panel, style="Go.TButton", command=self.toggle)
        self.action.pack(side="bottom", fill="x")
        ttk.Label(panel, textvariable=self.device_status, foreground=MUTED, font=(FONT, -13),
                  wraplength=284).pack(side="bottom", anchor="w", pady=(3, 8))
        ttk.Label(panel, textvariable=self.readiness, wraplength=284, font=(FONT, -14, "bold")).pack(
            side="bottom", anchor="w", pady=(8, 1))
        tabs = self.tabs = ttk.Notebook(panel, style="Edit.TNotebook")
        tabs.pack(fill="both", expand=True)
        samples, settings, labels = (ttk.Frame(tabs, padding=(8, 7)) for _ in range(3))
        for page, title in ((samples, "导入样本"), (settings, "行人检测"), (labels, "男女分类")):
            tabs.add(page, text=title)

        def note(container, text):
            ttk.Label(container, text=text, foreground=MUTED, wraplength=258, justify="left",
                      font=(FONT, -13)).pack(anchor="w", pady=(3, 6))

        ttk.Label(samples, text="从录像抽帧", font=(FONT, -16, "bold")).pack(anchor="w")
        note(samples, "均匀抽帧并预标行人，包含子目录。")
        self.limit = self.field(samples, "每段抽帧上限（张）", "300")
        imports = ttk.Frame(samples)
        imports.pack(fill="x", pady=(4, 8))
        self.button(imports, "选录像", self.import_videos, width=0).pack(side="left", fill="x", expand=True)
        self.button(imports, "录像文件夹", lambda: self.import_videos(True),
                    width=0).pack(side="left", fill="x", expand=True, padx=(6, 0))
        ttk.Separator(samples).pack(fill="x", pady=8)
        ttk.Label(samples, text="已有标注", font=(FONT, -16, "bold")).pack(anchor="w")
        note(samples, "复制样本和标注，保留原文件。")
        self.button(samples, "合并往期项目 / YOLO 数据集", self.import_old).pack(fill="x", pady=(0, 8))
        ttk.Label(samples, text="项目保存位置", foreground=MUTED, font=(FONT, -13)).pack(anchor="w")
        ttk.Entry(samples, textvariable=self.path, state="readonly").pack(fill="x", ipady=2, pady=(2, 0))

        self.epochs = self.field(settings, "训练轮数", "30")
        self.imgsz = self.field(settings, "图像尺寸（像素）", "640")
        self.batch = self.field(settings, "每批图片数", "4")
        note(settings, "尺寸为 160 至 1536 之间的 32 倍数。显存不足时先减小每批图片数。")
        ttk.Label(settings, text="从哪个模型开始", font=(FONT, -14, "bold")).pack(anchor="w", pady=(6, 0))
        self.mode = ttk.Combobox(settings, state="readonly", values=(
            "优先续训本项目当前版本", "从初始权重训练", "续训当前检测模型", "选择往期权重…"))
        self.mode.current(0)
        self.mode.pack(fill="x", pady=(5, 6), ipady=2)
        self.mode.bind("<<ComboboxSelected>>", self.select_checkpoint)
        self.controls.append(self.mode)
        self.include = tk.BooleanVar(window, value=False)
        check = ttk.Checkbutton(settings, text="同时使用未审核的行人框", variable=self.include,
                                command=self.refresh)
        check.pack(anchor="w", pady=(3, 1))
        self.controls.append(check)
        note(settings, "默认只用已确认画面。含未审核样本的版本只保存为候选，不自动启用。")
        self.tag_status = tk.StringVar(window, value="请选择训练项目")
        ttk.Label(labels, textvariable=self.tag_status, wraplength=258, font=(FONT, -14, "bold")).pack(anchor="w")
        note(labels, "选中行人后按 1 标男、2 标女、3 标未判定。只使用已确认的男、女标签。")
        self.suggest_button = self.button(labels, "为未判定框生成建议", self.suggest_tags)
        self.suggest_button.pack(fill="x", pady=(4, 0))
        note(labels, "请核对建议，采纳后再确认本帧。")
        ttk.Separator(labels).pack(fill="x", pady=8)
        self.button(labels, "照片导入 / 分类模型管理", self.manage_attributes).pack(fill="x", pady=3)
        note(labels, "男女各需至少 4 张有效样本。\n可在分类模型管理中检查数量和补充照片。")
        tabs.bind("<<NotebookTabChanged>>", lambda _: self.refresh())

    @staticmethod
    def sidebar(window):
        panel = ttk.Frame(window, width=292)
        panel.pack(side="right", fill="y", padx=(0, 18), pady=(0, 14))
        panel.pack_propagate(False)
        return panel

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
        self.output = tk.Text(logbox, height=3, width=1, bg="#f3f4f5", fg=INK, font=(FONT, -13),
                              relief="flat", padx=7, pady=5, state="disabled", wrap="char")
        scroll = ttk.Scrollbar(logbox, command=self.output.yview)
        scroll.pack(side="right", fill="y")
        self.output.configure(yscrollcommand=scroll.set)
        self.output.pack(fill="x", expand=True)
        nav = ttk.Frame(left)
        nav.pack(side="bottom", fill="x")
        actions = [
            ("上一帧", lambda: self.move(-1)), ("下一帧", lambda: self.move(1)),
            ("下一待审帧", self.next_pending), ("撤销", self.undo), ("清空本帧", lambda: self.edit([])),
            ("确认并下一帧", self.confirm),
        ]
        self.buttons = []
        style = ttk.Style(window)
        style.configure("Review.TButton", padding=(6, 7))
        style.configure("Review.Go.TButton", padding=(5, 7))
        for i, (label, func) in enumerate(actions):
            button = self.button(nav, label, func, style="Review.Go.TButton" if i == 5 else "Review.TButton",
                                 width=0)
            button.pack(side="left", expand=True, fill="x", padx=(0 if not i else 4, 0))
            self.buttons.append(button)
        assistance = ttk.Frame(left)
        assistance.pack(side="bottom", fill="x", pady=3)
        self.show_hints = tk.BooleanVar(window, value=True)
        hint_switch = ttk.Checkbutton(assistance, text="显示建议", variable=self.show_hints,
                                      command=self.toggle_hints)
        hint_switch.pack(side="right")
        self.controls.append(hint_switch)
        self.annotation_tip = ttk.Label(assistance, width=1, foreground=MUTED, font=(FONT, -13))
        self.annotation_tip.pack(side="left", fill="x", expand=True)
        labels = ttk.Frame(left)
        labels.pack(side="bottom", fill="x", pady=(6, 0))
        self.selection = tk.StringVar(value="单击选择行人")
        ttk.Label(labels, textvariable=self.selection, foreground=INK, width=15).pack(side="left")
        self.tag_buttons = []
        for n, tag in enumerate(TAG_TEXT, 1):
            button = self.button(labels, f"{TAG_TEXT[tag]}  {n}", lambda t=tag: self.set_tag(t),
                                 style="Review.TButton", width=0)
            button.pack(side="left", fill="x", expand=True, padx=(0, 4))
            self.tag_buttons.append(button)
        self.accept = self.button(labels, "采纳本帧建议", self.accept_hints, style="Review.TButton", width=0)
        self.accept.pack(side="right")
        self.canvas = tk.Canvas(left, width=1, height=1, highlightthickness=0, bg="#191c20")
        self.canvas.pack(fill="both", expand=True)
        for event, fn in (("<Configure>", self.draw), ("<Button-1>", self.press),
                          ("<B1-Motion>", self.motion), ("<ButtonRelease-1>", self.release),
                          ("<Button-3>", self.remove)):
            self.canvas.bind(event, fn)
        self.canvas.bind("<Tab>", self.cycle)
        for i, button in enumerate(self.tag_buttons, 1):
            self.canvas.bind(str(i), lambda event, b=button: b.invoke())
        for key, button in zip(("Left", "Right", "u", "Control-z", "Return"), self.buttons[:4] + self.buttons[-1:]):
            self.canvas.bind(f"<{key}>", lambda event, b=button: b.invoke())
        # Delete removes only the selection. Clearing the frame requires a deliberate click.
        self.canvas.bind("<Delete>", lambda event: self.delete_box(self.selected))

    def log(self, message):
        message = message.strip()
        if not message:
            return
        # Keep the worker's actual choice visible as the epoch log scrolls.
        if self.task in ("train", "attributes") and message.startswith("训练设备 · "):
            self.device_status.set(" · ".join(message.split(" · ", 2)[:2])[:32])
        at_end = self.output.yview()[1] >= 0.999
        self.output.configure(state="normal")
        self.output.insert("end", message + "\n")
        if self.task in {"folder", "extract", "merge", "history", "suggest", "quick"}:
            self.output.delete("1.0", "end-400lines linestart")
        if at_end:
            self.output.see("end")
        self.output.configure(state="disabled")

    def refresh(self):
        busy, count = bool(self.task), len(self.samples)
        for control in self.controls:
            control.state(["disabled" if busy else "!disabled"])
        if not busy:
            here_unreviewed = bool(count and not self.samples[self.index]["reviewed"])
            more_pending = count - self.reviewed > int(here_unreviewed)
            if not self.quick:
                next_frame = more_pending or self.index + 1 < count
                self.buttons[-1].configure(text="确认并下一帧" if next_frame else "确认本帧")
            ready = (self.index > 0, self.index + 1 < count, more_pending,
                     self.history, self.boxes, self.image)
            for button, enabled in zip(self.buttons, ready):
                if not enabled:
                    button.state(["disabled"])
        if busy or self.selected < 0:
            for button in self.tag_buttons:
                button.state(["disabled"])
        self.selection.set(f"已选 #{self.selected+1} · {TAG_TEXT[self.tags[self.selected]]}"
                           if self.selected >= 0 else "单击选择行人")
        suggestions = Counter(h for h, t in zip(self.hints, self.tags) if h != "unknown" and t == "unknown")
        if busy or not self.show_hints.get() or not suggestions:
            self.accept.state(["disabled"])
        male, female = suggestions["male"], suggestions["female"]
        if self.show_hints.get() and male + female >= 4 and max(male, female) > 2 * min(male, female):
            self.annotation_tip.configure(text=f"本帧建议  男 {male}  女 {female}，请逐人核对，也可关闭建议。", foreground="#9e5210")
        else:
            self.annotation_tip.configure(text="左键拖框  ·  右键删除  ·  Tab 换人  ·  ← → 切帧  ·  回车确认", foreground=MUTED)
        if (busy or not count) and hasattr(self, "suggest_button"):
            self.suggest_button.state(["disabled"])
        self.action.configure(text="停止任务" if busy else "训练行人检测",
                              style="Edit.Stop.TButton" if busy else "Edit.Go.TButton")
        if busy:
            stopping = self.stop.is_set()
            if stopping:
                self.action.configure(text="正在停止…")
            self.action.state(["disabled" if stopping else "!disabled"])
        elif not self.quick and self.tabs.index("current") == 2:
            self.action.configure(text="训练男女分类")
            self.action.state(["!disabled" if self.project else "disabled"])
            self.readiness.set("使用已分类的行人框和独立照片")
            self.device_status.set("分类训练优先使用 NVIDIA 显卡，其次使用 CPU")
        elif not self.quick:
            self.device_status.set(AUTO_DEVICE)
            available = count if self.include.get() else self.reviewed
            positive = self.any_boxes if self.include.get() else self.reviewed_boxes
            self.action.state(["!disabled" if available >= 4 and positive else "disabled"])
            if available < 4:
                self.readiness.set(f"还需 {4 - available} 张{'画面' if self.include.get() else '已确认画面'}才可训练检测模型")
            elif not positive:
                self.readiness.set("缺少行人框，请至少确认一张含行人的画面")
            elif self.include.get() and self.reviewed < count:
                self.readiness.set(f"含 {count - self.reviewed} 张未审核画面，仅保存候选")
            else:
                self.readiness.set(f"使用 {available} 张已确认画面，验证改善后启用")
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
        if not self.image:
            return False
        sample = self.samples[self.index]
        return (self.boxes != sample["boxes"] or self.tags != sample["attributes"]
                or self.hints != sample["attribute_hints"])

    def update_tag_stats(self):
        counts = Counter(tag for s in self.samples if s["reviewed"] for tag in s["attributes"])
        self.any_boxes = any(s["boxes"] for s in self.samples)
        self.reviewed_boxes = any(s["boxes"] and s["reviewed"] for s in self.samples)
        self.tag_status.set(f"已标框 · 男 {counts['male']}    女 {counts['female']}    未判定 {counts['unknown']}")

    def select_box(self, index):
        if not self.task:
            self.selected = index
            self.refresh()
            self.draw()
            self.canvas.focus_set()

    def cycle(self, event=None):
        if self.boxes:
            self.select_box((self.selected + 1) % len(self.boxes))
        return "break"

    def set_tag(self, tag):
        i = self.selected
        if self.task or i < 0:
            return
        tags, hints = self.tags.copy(), self.hints.copy()
        tags[i], hints[i] = tag, "unknown"
        self.edit(self.boxes, tags, hints, i)
        self.cycle()

    def toggle_hints(self):
        # Hide unreviewed suggestions without discarding work or altering true labels.
        self.refresh()
        self.draw()
        self.canvas.focus_set()

    def accept_hints(self):
        tags = [hint if label == "unknown" else label for label, hint in zip(self.tags, self.hints)]
        self.edit(self.boxes, tags, ["unknown"] * len(tags), self.selected)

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
        self.tags, self.hints, self.selected = [], [], -1
        if self.samples:
            sample = self.samples[index]
            try:
                with Image.open(sample["image"]) as image:
                    self.image = image.convert("RGB")
                self.boxes = list(sample["boxes"])
                self.tags, self.hints = list(sample["attributes"]), list(sample["attribute_hints"])
                self.selected = 0 if self.boxes else -1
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
            saved = save_labels(ensure_project(self.project), sample["id"], self.boxes, self.tags, self.hints)
        except Exception as exc:
            messagebox.showerror("未能保存标注", str(exc), parent=self.win)
            return False
        self.reviewed += int(not sample["reviewed"])
        sample.update(saved)
        self.update_tag_stats()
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
            if self.task:
                text, hint = "正在处理样本", "进度会显示在下方记录中"
            elif self.samples:
                text, hint = "无法显示样本", "请检查图片文件，或切换到下一帧"
            elif self.quick:
                text, hint = "等待导入样本", "选择录像或合入往期项目，再逐帧确认行人框"
            else:
                text, hint = "还没有训练画面", "在右侧选择录像，或合并已有的标注"
            c.create_text(w/2, h/2 - 13, text=text, font=(FONT, -19, "bold"), fill="white")
            c.create_text(w/2, h/2 + 18, text=hint, font=(FONT, -14), fill="#c1c7ce")
            return
        x, y, width, height = self.rect = fit(*self.image.size, w, h)
        self.photo = ImageTk.PhotoImage(self.image.resize((width, height), Image.Resampling.BILINEAR))
        c.create_image(x, y, image=self.photo, anchor="nw")
        color = GREEN if self.samples[self.index]["reviewed"] and not self.dirty else ORANGE
        for i in sorted(range(len(self.boxes)), key=lambda n: n == self.selected):
            a, b, d, e = self.boxes[i]
            l, top = self.screen(a, b)
            chosen = self.selected == i
            edge = "#ffffff" if chosen else color
            c.create_rectangle(l, top, *self.screen(d, e), outline=edge, width=3 if chosen else 2)
            label = TAG_TEXT[self.tags[i]]
            if self.tags[i] == "unknown":
                label = ("建议" + TAG_TEXT[self.hints[i]]
                         if self.show_hints.get() and self.hints[i] != "unknown" else "?")
            text = c.create_text(min(l+2, max(0, w-78)), max(1, top-19), anchor="nw",
                                 text=f"#{i+1} {label}", font=(FONT, -12, "bold"), fill=INK)
            c.create_rectangle(*c.bbox(text), fill=edge, outline=edge)
            c.tag_raise(text)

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

    def hit(self, x, y):
        hits = [((r-l)*(b-t), i) for i, (l, t, r, b) in enumerate(self.boxes) if l <= x <= r and t <= y <= b]
        return min(hits)[1] if hits else -1

    def release(self, event):
        if self.drag is not None:
            x, y = self.drag
            a, b = self.point(event, True)
            self.drag = None
            self.canvas.delete("draft")
            if min(abs(event.x-self.screen(x, y)[0]), abs(event.y-self.screen(x, y)[1])) < 4:
                self.select_box(self.hit(x, y))
            elif min(abs(x-a), abs(y-b)) >= 2:
                self.edit(self.boxes + [[min(x, a), min(y, b), max(x, a), max(y, b)]],
                          self.tags + ["unknown"], self.hints + ["unknown"], len(self.boxes))

    def remove(self, event):
        point = self.point(event)
        if point:
            index = self.hit(*point)
            self.delete_box(index)

    def delete_box(self, index):
        if self.task or not 0 <= index < len(self.boxes):
            return

        def without(values):
            return values[:index] + values[index+1:]
        self.edit(without(self.boxes), without(self.tags), without(self.hints),
                  min(index, len(self.boxes)-2))

    def edit(self, boxes, tags=None, hints=None, selected=-1):
        self.history.append((self.boxes, self.tags, self.hints, self.selected))
        self.boxes, self.tags, self.hints = boxes, tags or [], hints or []
        self.select_box(selected)

    def undo(self):
        if self.history:
            self.boxes, self.tags, self.hints, previous = self.history.pop()
            self.select_box(previous)

    def choose_project(self):
        if not self.may_leave():
            return
        path = choose_local_project(self.win, self.project)
        if path:
            self.start("open", path)

    def import_videos(self, all_files=False):
        try:
            limit = int(self.limit.get())
            if limit < 1:
                raise ValueError
        except ValueError:
            messagebox.showerror("检查抽帧设置", "每段上限应为正整数。", parent=self.win)
            return
        path = self.project or training_project()
        if all_files:
            source = filedialog.askdirectory(parent=self.win, title="导入目录和子目录下的所有录像")
            if source and self.may_leave():
                self.start("folder", path, folder=source, limit=limit, weights=self.weights, suggest=True)
            return
        videos = filedialog.askopenfilenames(parent=self.win, title="选择一个或多个视频",
                                             filetypes=[("视频", "*.mp4 *.mkv *.mov *.avi *.m4v"), ("所有文件", "*.*")])
        if videos and self.may_leave():
            self.start("extract", path, videos=videos, interval=None, limit=limit, weights=self.weights, suggest=True)

    def import_old(self):
        path = self.project or training_project()
        src = choose_history(self.win, yolo=True)
        if not src or not self.may_leave():
            return
        folder = Path(src)
        if folder.name == "samples" or any((folder / name).is_dir() for name in ("samples", "attribute_photos")):
            self.start("history", path, folder=src)
            return
        if not messagebox.askyesno(
                "导入 YOLO 检测框", "此数据集已有对应的人工标注吗？导入的标注会视为已审核，"
                "空标注视为无人。缺少标签文件的图片会跳过。", parent=self.win, default="no"):
            return
        self.start("merge", path, source=src)

    def suggest_tags(self):
        if self.project and self.may_leave():
            self.start("suggest", self.project)

    def reload_samples(self, rows):
        """A history import in the nested classification dialog can add video frames."""
        self.samples = rows
        self.reviewed = sum(s["reviewed"] for s in rows)
        self.update_tag_stats()
        if self.quick:
            self.pending = {s["id"] for s in rows if not s["reviewed"]}
        self.show(next((i for i, s in enumerate(rows) if not s["reviewed"]), 0))
        self.log(f"已载入 {len(rows)} 张样本，待审核 {len(rows) - self.reviewed} 张。")

    def manage_attributes(self):
        if self.may_leave():
            from attributes_ui import open_attributes
            open_attributes(self.win, self.project)

    def train_attributes(self):
        if not self.project:
            messagebox.showinfo("请选择项目", "请先打开含男女标注的训练项目。", parent=self.win)
        elif self.may_leave():
            self.start("attributes", self.project)

    def select_checkpoint(self, event=None):
        if self.mode.current() != 3:
            return
        file = filedialog.askopenfilename(parent=self.win, title="选择 Flow26 已保存的权重",
                                          initialdir=self.project or training_project(),
                                          filetypes=[("行人模型", "*.npz *.pt")])
        if file:
            self.checkpoint = Path(file)
            self.log(f"将从所选权重继续训练 · {file}")
        else:
            self.mode.current(0)

    def initial_model(self):
        from training_state import digest

        choice = self.mode.current()
        if choice == 1:
            return "base", None
        if choice == 0:
            return "auto", None
        if choice == 2:
            if not self.weights:
                return "base", None
            onnx = Path(self.weights)
            state = onnx.with_name("person_state.npz")
            selected = state if onnx.name == "best.onnx" and state.is_file() else onnx.with_suffix(".pt")
        else:
            selected = self.checkpoint
        if not selected or not selected.is_file():
            raise ValueError("只有 ONNX 无法继续训练。请选同一版本的 person_state.npz 或自己训练的 best.pt。")
        if selected.suffix.lower() == ".pt":
            if not messagebox.askyesno(
                    "确认旧权重来源", f"只加载自己训练并妥善保存的 Flow26 行人模型。来源不明的 .pt 可能执行代码。\n"
                    f"{selected}\n\n这是你自己生成的权重，确认继续吗？",
                    parent=self.win, default="no"):
                return None, None
            return str(selected), digest(selected)
        return str(selected), None

    def toggle(self):
        if self.task:
            self.stop.set()
            self.action.configure(text="正在停止…")
            self.action.state(["disabled"])
            return
        if self.tabs.index("current") == 2:
            return self.train_attributes()
        try:
            epochs, imgsz, batch = int(self.epochs.get()), int(self.imgsz.get()), int(self.batch.get())
            if min(epochs, imgsz, batch) < 1:
                raise ValueError
        except ValueError:
            messagebox.showerror("检查训练设置", "轮数、图像尺寸和批大小应为正整数。", parent=self.win)
            return
        if not 160 <= imgsz <= 1536 or imgsz % 32:
            messagebox.showerror("检查图像尺寸", "请填写 160 至 1536 之间的 32 倍数，例如 640。", parent=self.win)
            self.tabs.select(1)
            return
        if not self.may_leave():
            return
        include = self.include.get() and self.reviewed < len(self.samples)
        pending = len(self.samples) - self.reviewed
        if (len(self.samples) if include else self.reviewed) < 4:
            messagebox.showinfo("样本不足", "请至少准备 4 张不同画面，默认只统计已确认帧。", parent=self.win)
            return
        if include and pending and not messagebox.askyesno(
            "包含未审核样本", f"本次将额外使用 {pending} 张未审核的预标注。\n误检或漏检可能降低模型质量，继续训练吗？",
            parent=self.win, default="no"
        ):
            return
        try:
            initial, trusted = self.initial_model()
        except Exception as exc:
            messagebox.showerror("检查续训权重", str(exc), parent=self.win)
            return
        if initial is not None:
            self.start("train", self.project, weights=self.weights, epochs=epochs, imgsz=imgsz, batch=batch, initial=initial,
                       trusted_digest=trusted, device="auto", include_unreviewed=include)

    def start(self, task, project, **options):
        self.task, self.target, self.stop = task, project, threading.Event()
        self.drag = None
        self.device_status.set("男女分类 · 使用已确认标注" if task == "attributes" else AUTO_DEVICE)
        self.readiness.set("处理中，停止后将保留已保存的数据")
        self.output.see("end")
        self.refresh()
        self.draw()
        self.log({"train": "正在准备训练…", "extract": "正在导入视频…", "open": "正在读取项目…",
                  "merge": "正在合并 YOLO 数据集…", "history": "正在合入往期项目和分类照片…",
                  "folder": "正在读取录像目录…",
                  "suggest": "正在生成男女建议…", "attributes": "正在训练男女分类器…"}[task])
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
                    if self.project != self.target:
                        self.mode.current(0)
                        self.checkpoint = None
                    self.project = self.target
                    self.path.set(self.project)
                    self.include.set(False)
                    self.reload_samples(data)
                continue
            self.task = None
            if self.closing:
                self.destroy()
                return
            self.refresh()
            self.draw()
            if kind == "error":
                self.log(data)
                messagebox.showerror("任务失败", data, parent=self.win)
            elif kind == "attributes":
                from attributes import active_model
                state = ("已启用新模型。" if active_model() == Path(data) else
                         "未达到自动启用条件，保留原模型。可在模型版本中查看原因。")
                self.log(f"男女分类模型已保存 · {state} {data}")
                messagebox.showinfo("训练完成", f"{state}\n{data}", parent=self.win)
            elif kind == "model":
                validation = data["validation"]
                accepted = data["activate"] and validation["activate"]
                self.log(validation["message"])
                data = str(data["detector"])
                if self.stop.is_set():
                    self.log(f"训练已结束，保留当前模型。新模型位于 {data}")
                    return
                if not accepted:
                    self.log(f"候选已保存 · {data}")
                    messagebox.showinfo("保留当前行人模型", f"{validation['message']}\n候选已保存到 {data}", parent=self.win)
                    return
                try:
                    self.on_ready(data)
                except Exception as exc:
                    messagebox.showerror("已保存模型，自动启用失败", f"{data}\n{exc}", parent=self.win)
                    return
                messagebox.showinfo("训练完成", f"已启用新模型，可直接进行客流检测。\n{data}", parent=self.win)
                self.weights = data
                self.mode.current(0)
                self.checkpoint = None
                self.log(f"已切换行人模型 · {data}")
            elif data:
                self.log(data)
            return
        self.win.after(50, self.poll)

    def destroy(self):
        self.win.sample_editor = None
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
