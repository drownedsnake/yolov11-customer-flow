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
    return filedialog.askdirectory(parent=parent, title=title + "（只读取原文件）", mustexist=True,
                                   initialdir=str(old if old.is_dir() else projects_dir()))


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
        project = ensure_project(project)
        if task == "train":
            from train_local import train_project

            path = train_project(project, **options, progress=log, stop=stop)
            events.put(("model", str(path)))
            return
        if task == "attributes":
            from attributes import train_attributes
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


class Training:
    def __init__(self, window, on_ready, weights, *, quick=False):
        self.win, self.on_ready, self.weights = window, on_ready, weights
        self.project = self.image = self.drag = self.task = None
        self.samples, self.boxes, self.history = [], [], []
        self.tags, self.hints, self.selected = [], [], -1
        self.checkpoint = None
        self.index = self.reviewed = 0
        self.events = Queue()
        self.closing = False
        self.controls = []
        window.title("客流计数  ·  本地模型训练")
        window.geometry(f"{min(1180, window.winfo_screenwidth()-36)}x{min(760, window.winfo_screenheight()-84)}")
        window.minsize(920, 620)
        window.configure(bg=PAPER)
        window.protocol("WM_DELETE_WINDOW", self.close)

        header = ttk.Frame(window)
        header.pack(fill="x", padx=16, pady=12)
        ttk.Label(header, text="一键训练" if quick else "本地模型训练", font=(FONT, -21, "bold")).pack(side="left")
        self.credit = ttk.Label(header, text=CREDIT, foreground=MUTED, font=(FONT, -13))
        self.credit.pack(side="left", padx=(12, 0))
        if quick:
            self.button(header, "合入往期项目", self.merge_history).pack(side="right")
        else:
            self.button(header, "新建 / 打开项目", self.choose_project).pack(side="right")
        self.question = question_button(header)
        self.path = tk.StringVar(value=str(training_project()))
        ttk.Entry(header, textvariable=self.path, state="readonly").pack(side="left", fill="x", expand=True, padx=16)
        self.settings(window)
        self.editor(window)
        model = Path(weights).name if weights else "Flow26n"
        self.refresh()
        if not quick:
            self.log(f"预标注模型 · {model}    默认与一键训练共用样本。旧项目请点“合并往期项目”。")
            self.start("open", training_project())

    def button(self, parent, title, command, **kwargs):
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
        panel = ttk.Frame(window, width=264)
        panel.pack(side="right", fill="y", padx=(0, 16), pady=(0, 14))
        panel.pack_propagate(False)
        self.action = ttk.Button(panel, text="训练行人检测", style="Go.TButton", command=self.toggle)
        self.action.pack(side="bottom", fill="x")
        self.attr_action = self.button(panel, "训练男女分类", self.train_attributes)
        self.attr_action.pack(side="bottom", fill="x", pady=(6, 7))
        self.device_status = tk.StringVar(value=AUTO_DEVICE)
        ttk.Label(panel, textvariable=self.device_status, foreground=MUTED,
                  wraplength=256).pack(side="bottom", anchor="w", pady=(5, 0))

        ttk.Label(panel, text="数据集", font=(FONT, -17, "bold")).pack(anchor="w")
        self.limit = self.field(panel, "每段抽帧上限（张）", "300")
        imports = ttk.Frame(panel)
        imports.pack(fill="x", pady=(3, 5))
        self.button(imports, "选录像", self.import_videos, width=0).pack(side="left", fill="x", expand=True)
        self.button(imports, "录像文件夹", lambda: self.import_videos(True),
                    width=0).pack(side="left", fill="x", expand=True, padx=(5, 0))
        self.button(panel, "合并往期项目 / YOLO 数据集", self.import_old).pack(fill="x", pady=(0, 9))

        tabs = ttk.Notebook(panel)
        tabs.pack(fill="both", expand=True)
        settings, labels = (ttk.Frame(tabs, padding=(8, 7)) for _ in range(2))
        tabs.add(settings, text=" 行人检测 ")
        tabs.add(labels, text=" 男女分类 ")
        self.epochs = self.field(settings, "训练轮数", "30")
        self.imgsz = self.field(settings, "图像尺寸", "640")
        self.batch = self.field(settings, "批大小", "4")
        self.mode = ttk.Combobox(settings, state="readonly", values=(
            "自动续训本项目", "从初始权重训练", "续训当前检测模型", "选择往期权重…"))
        self.mode.current(0)
        self.mode.pack(fill="x", pady=(5, 4))
        self.mode.bind("<<ComboboxSelected>>", self.select_checkpoint)
        self.controls.append(self.mode)
        self.include = tk.BooleanVar(value=False)
        check = ttk.Checkbutton(settings, text="同时使用未审核的行人框", variable=self.include)
        check.pack(anchor="w", pady=(3, 5))
        self.controls.append(check)
        ttk.Label(settings, text="每轮会回放已合并的历史数据。默认只用已确认的画面，至少 4 张。", foreground=MUTED,
                  wraplength=225).pack(anchor="w")
        self.tag_status = tk.StringVar(value="请选择训练项目")
        ttk.Label(labels, textvariable=self.tag_status, wraplength=225, font=(FONT, -14, "bold")).pack(anchor="w")
        self.suggest_button = self.button(labels, "为未判定框生成建议", self.suggest_tags)
        self.suggest_button.pack(fill="x", pady=(8, 4))
        self.button(labels, "照片导入 / 分类模型管理", self.manage_attributes).pack(fill="x", pady=4)
        ttk.Label(labels, text="按外观标注。选中行人后点男或女，无法判断时保留未判定。建议仅在采纳并保存后参与训练。男女各至少 4 张，未判定不参与。",
                  wraplength=224, foreground=MUTED).pack(anchor="w", pady=(5, 0))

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
        ttk.Label(left, text="单击选人 · Tab 换人 · 左键拖框 · 右键删框 · 回车保存 · ← → 切帧",
                  foreground=MUTED, font=(FONT, -13)).pack(side="bottom", pady=5, anchor="w")
        labels = ttk.Frame(left)
        labels.pack(side="bottom", fill="x", pady=(6, 0))
        self.selection = tk.StringVar(value="单击选择行人")
        ttk.Label(labels, textvariable=self.selection, foreground=INK, width=18).pack(side="left")
        self.tag_buttons = []
        for n, tag in enumerate(TAG_TEXT, 1):
            button = self.button(labels, f"{TAG_TEXT[tag]}  {n}", lambda t=tag: self.set_tag(t),
                                 style="Review.TButton", width=0)
            button.pack(side="left", fill="x", expand=True, padx=(0, 4))
            self.tag_buttons.append(button)
        self.accept = self.button(labels, "采纳本帧建议", self.accept_hints, style="Review.TButton", width=0)
        self.accept.pack(side="right")
        self.canvas = tk.Canvas(left, width=1, height=1, highlightthickness=0, bg="#0d1625")
        self.canvas.pack(fill="both", expand=True)
        for event, fn in (("<Configure>", self.draw), ("<Button-1>", self.press),
                          ("<B1-Motion>", self.motion), ("<ButtonRelease-1>", self.release),
                          ("<Button-3>", self.remove)):
            self.canvas.bind(event, fn)
        self.canvas.bind("<Tab>", self.cycle)
        for i, button in enumerate(self.tag_buttons, 1):
            self.canvas.bind(str(i), lambda event, b=button: b.invoke())
        for key, button in zip(("Left", "Right", "u", "Control-z", "Delete", "Return"), self.buttons):
            self.canvas.bind(f"<{key}>", lambda event, b=button: b.invoke())

    def log(self, message):
        message = message.strip()
        if not message:
            return
        # Keep the worker's actual choice visible as the epoch log scrolls.
        if self.task in ("train", "attributes") and message.startswith("训练设备 · "):
            self.device_status.set(" · ".join(message.split(" · ", 2)[:2]))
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
            ready = (self.index > 0, self.index + 1 < count, self.reviewed < count,
                     self.history, self.boxes, self.image)
            for button, enabled in zip(self.buttons, ready):
                if not enabled:
                    button.state(["disabled"])
        if busy or self.selected < 0:
            for button in self.tag_buttons:
                button.state(["disabled"])
        self.selection.set(f"已选 #{self.selected+1} · {TAG_TEXT[self.tags[self.selected]]}"
                           if self.selected >= 0 else "单击选择行人")
        if busy or not any(h != "unknown" and t == "unknown" for h, t in zip(self.hints, self.tags)):
            self.accept.state(["disabled"])
        if (busy or not count) and hasattr(self, "suggest_button"):
            self.suggest_button.state(["disabled"])
        if (busy or not self.project) and hasattr(self, "attr_action"):
            self.attr_action.state(["disabled"])
        self.action.configure(text="停止任务" if busy else "训练行人检测",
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
        if not self.image:
            return False
        sample = self.samples[self.index]
        return (self.boxes != sample["boxes"] or self.tags != sample["attributes"]
                or self.hints != sample["attribute_hints"])

    def update_tag_stats(self):
        counts = Counter(tag for s in self.samples if s["reviewed"] for tag in s["attributes"])
        self.tag_status.set(f"已确认 · 男 {counts['male']}    女 {counts['female']}    未判定 {counts['unknown']}")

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
            text = "无法显示样本" if self.samples else "导入视频，开始审核行人框"
            c.create_text(w/2, h/2, text=text, font=(FONT, -19, "bold"), fill="white")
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
                label = "建议" + TAG_TEXT[self.hints[i]] if self.hints[i] != "unknown" else "?"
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
            if index >= 0:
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
        from training_state import digest, latest_checkpoint

        choice = self.mode.current()
        if choice == 1:
            return "base", None
        if choice == 0:
            selected = latest_checkpoint(self.project)
            if not selected:
                return "base", None
        elif choice == 2:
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
        try:
            initial, trusted = self.initial_model()
        except Exception as exc:
            messagebox.showerror("检查续训权重", str(exc), parent=self.win)
            return
        if initial is not None:
            self.start("train", self.project, epochs=epochs, imgsz=imgsz, batch=batch, initial=initial,
                       trusted_digest=trusted, device="auto", include_unreviewed=include)

    def start(self, task, project, **options):
        self.task, self.target, self.stop = task, project, threading.Event()
        self.drag = None
        self.device_status.set("男女分类 · 使用已确认标注" if task == "attributes" else AUTO_DEVICE)
        self.output.see("end")
        self.refresh()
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
                    self.project, self.samples = self.target, data
                    self.update_tag_stats()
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
            elif kind == "attributes":
                from attributes import active_model
                state = ("已启用新模型。" if active_model() == Path(data) else
                         "验证结果未改善，已保留原模型。新版本仍可在模型管理中查看。")
                self.log(f"男女分类模型已保存 · {state} {data}")
                messagebox.showinfo("训练完成", f"{state}\n{data}", parent=self.win)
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
                self.weights = data
                self.mode.current(0)
                self.checkpoint = None
                self.log(f"已切换行人模型 · {data}")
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
