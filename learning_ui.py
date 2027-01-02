"""Local, paired detector comparisons. History is explanatory, never permission to switch."""
from datetime import datetime
import json
from pathlib import Path
from queue import SimpleQueue
from threading import Event, Thread
import tkinter as tk
from tkinter import ttk

from app_help import help_button
from detector import DEFAULT_MODEL, LIGHT_MODEL, detector_name, get_detector
from local_app import CREDIT, FONT, INK, MUTED, PAPER
import quick_training as quick
import storage
from training_state import digest
from video_dataset import _atomic, _check


BUILTINS = {DEFAULT_MODEL: f"{detector_name()}  ·  默认", LIGHT_MODEL: f"{detector_name(LIGHT_MODEL)}  ·  轻量"}


def model_name(path):
    if path in BUILTINS:
        return BUILTINS[path]
    if path.name == "best.onnx" and len(path.parents) > 4:
        return run_name(path.parents[2])
    return path.name


def run_name(run):
    return f"{run.parent.parent.name}  /  {run.name}"


def local_file(path):
    return path.is_file() and path.resolve() == path


def record(path):
    if not local_file(path) or path.stat().st_size > 4*1024*1024:
        raise ValueError("记录缺失或路径无效：" + str(path))
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("无法读取记录：" + str(path))
    return data


def reviewed(run):
    root = storage.projects_dir()
    return (run.parent.name == "training" and run.parents[2] == root and run.resolve() == run
            and record(run / "config.json").get("include_unreviewed") is False)


def catalog():
    """Discover only the installation's detector projects, never attribute weights."""
    runs, models = [], list(BUILTINS)
    for run in sorted(storage.projects_dir().glob("*/training/*"), key=lambda r: r.name, reverse=True):
        try:
            if not reviewed(run):
                continue
            images = run / "dataset/images/val"
            if images.resolve() == images and next(images.glob("*.jpg"), None):
                runs.append(run)
            path = run / "run/weights/best.onnx"
            if local_file(path) and any(local_file(run / name) for name in ("verified.json", "quick_candidate.json")):
                models.append(path)
        except (OSError, ValueError, RuntimeError):
            continue
    return runs, models


def history(run):
    if run is None:
        return []
    return [p for p in [run / "quick_validation.json", *sorted((run / "learning").glob("*.json"), reverse=True)]
            if local_file(p)]


def log_name(path):
    if path.name == "quick_validation.json":
        return "本批次训练时的对比"
    try:
        stamp = datetime.strptime(path.stem, "%Y%m%d-%H%M%S-%f")
        return stamp.strftime("手动对比   %Y-%m-%d   %H:%M:%S")
    except ValueError:
        return path.stem


def check_export(path):
    if not local_file(path):
        raise ValueError(f"找不到模型或路径无效。请检查 {path}")
    if path in BUILTINS:
        return
    run = quick._training_run(path)
    if not run or not reviewed(run):
        raise ValueError("只可选择内置模型或使用已确认标注的行人检测模型。")
    marker = run / "verified.json"
    if not marker.exists():
        marker = run / "quick_candidate.json"
    if record(marker).get("sha256") != digest(path):
        raise ValueError("训练模型和导出记录不一致，已中止。")
    return marker


def compare_pair(run, current, candidate, report, stop):
    _check(stop)
    if not reviewed(run) or (run / "dataset").resolve() != run / "dataset":
        raise ValueError("仅支持已确认标注的本地验证集。")
    check_export(candidate)
    detail = quick.check_detector(dataset=run / "dataset", model=candidate, weights=current,
                                  progress=report, stop=stop)
    _check(stop)
    detail.update(baseline=model_name(current), candidate=model_name(candidate),
                  old_path=str(current), new_path=str(candidate), dataset=str(run / "dataset"))
    folder = run / "learning"
    if folder.resolve() != folder:
        raise ValueError("对比记录目录不能是链接。")
    folder.mkdir(exist_ok=True)
    log = folder / datetime.now().strftime("%Y%m%d-%H%M%S-%f.json")
    _atomic(log, json.dumps(detail, ensure_ascii=False, allow_nan=False, indent=2).encode("utf-8"))
    return detail, log


def ready_to_use(current, candidate, approval, stop, rollback=False):
    """Only a current in-memory verdict can promote a trained candidate."""
    _check(stop)
    if candidate == current:
        raise ValueError("这个模型已经在使用中。")
    marker = None
    if not rollback:
        marker = check_export(candidate)
        if marker is not None and (not approval or approval.get("activate") is not True):
            raise ValueError("训练模型需要先通过本次对比。")
    if candidate.suffix.lower() != ".onnx" or not local_file(candidate):
        raise ValueError("所选模型已不存在或路径无效。")
    expected = digest(candidate)
    if approval and not rollback:
        if (approval.get("new_sha256") != expected or approval.get("old_sha256") != digest(current)):
            raise ValueError("模型文件已变化，请重新对比。")
    get_detector(candidate)
    _check(stop)
    if expected != digest(candidate):
        raise ValueError("加载时模型被更改，未切换。")
    return marker


def metric_values(detail, prefix):
    values = []
    for name, fmt in (("f1", ".3f"), ("recall", ".1%"), ("mae", ".3f"),
                      ("fn", "d"), ("fp", "d"), ("seconds", ".2f")):
        value = detail.get(prefix + "_" + name)
        values.append(format(value, fmt) if isinstance(value, (int, float)) and
                      (fmt != "d" or isinstance(value, int)) else "—")
    return values


def open_learning(app):
    active = getattr(app, "learning_center", None)
    if active and active.win.winfo_exists():
        active.win.deiconify()
        active.win.lift()
        return active
    app.learning_center = LearningCenter(app)
    return app.learning_center


class LearningCenter:
    def __init__(self, app):
        self.app = app
        self.win = tk.Toplevel(app.root, bg=PAPER)
        win = self.win
        win.title("Flow26   |   学习中心")
        win.transient(app.root)
        win.geometry(f"{min(960, win.winfo_screenwidth()-40)}x{min(670, win.winfo_screenheight()-78)}")
        win.minsize(800, 560)
        win.protocol("WM_DELETE_WINDOW", self.close)
        win.bind("<Escape>", self.close)
        self.queue = SimpleQueue()
        self.stop = self.approval = None
        self.closing = False
        outer = ttk.Frame(win, padding=(20, 16))
        outer.pack(fill="both", expand=True)
        header = ttk.Frame(outer)
        header.pack(fill="x")
        ttk.Label(header, text="学习中心", font=(FONT, -22, "bold")).pack(side="left")
        self.active = ttk.Label(header, width=1, foreground=MUTED, font=(FONT, -14))
        help_button(header, "学习中心").pack(side="right")
        self.refresh_button = ttk.Button(header, text="刷新", width=6, command=self.refresh)
        self.refresh_button.pack(side="right", padx=8)
        self.active.pack(side="left", fill="x", expand=True, padx=18)
        ttk.Label(outer, text="这里只管理行人检测。要调整男、女、未判定的分类，请在工作台打开“男女模型”。",
                  foreground=MUTED, font=(FONT, -13)).pack(anchor="w", pady=(6, 12))

        controls = ttk.Frame(outer)
        controls.pack(fill="x")
        controls.columnconfigure(1, weight=1)
        controls.columnconfigure(3, weight=1)
        self.models_box = self.select(controls, "候选模型", 0, 0, self.reset_selection)
        self.run_box = self.select(controls, "验证批次", 0, 2, self.reset_selection)
        self.run_box.grid_configure(padx=(8, 0))
        self.actions = ttk.Frame(outer)
        self.actions.pack(fill="x", pady=(12, 14))
        self.compare = ttk.Button(self.actions, text="对比模型", style="Go.TButton", width=11, command=self.compare_or_stop)
        self.compare.pack(side="left")
        self.apply = ttk.Button(self.actions, command=self.switch)
        self.apply.pack(side="left", padx=7)
        self.back = ttk.Button(self.actions, text="恢复上一版本", command=lambda: self.switch(True))
        self.back.pack(side="left")
        self.logs = ttk.Button(self.actions, text="打开批次目录", command=self.show_run)
        self.logs.pack(side="right")

        bottom = ttk.Frame(outer)
        bottom.pack(side="bottom", fill="x", pady=(10, 0))
        ttk.Label(bottom, text=CREDIT, font=(FONT, -13), foreground=MUTED).pack(side="right")
        self.status = ttk.Label(bottom, width=1, wraplength=530, foreground=INK, font=(FONT, -13))
        self.status.pack(side="left", fill="x", expand=True)
        bottom.bind("<Configure>", lambda e: self.status.configure(wraplength=max(320, e.width-200)))

        area = ttk.Frame(outer)
        area.pack(fill="x", pady=(0, 8))
        area.columnconfigure(1, weight=1)
        self.history_box = self.select(area, "对比记录", 0, 0, self.show_history)
        self.history_box.grid_configure(padx=(8, 0))
        self.table = ttk.Treeview(outer, show="headings", height=2, selectmode="none",
                                  columns=("model", "f1", "recall", "mae", "miss", "false", "time"))
        for col, caption, width in zip(self.table["columns"], ("记录中的模型", "F1", "召回率", "人数误差 / 帧",
                                                              "漏检", "误检", "耗时（秒）"),
                                       (200, 68, 82, 114, 62, 62, 95)):
            self.table.heading(col, text=caption)
            self.table.column(col, width=width, stretch=col == "model", anchor="w" if col == "model" else "center")
        self.table.pack(fill="x")
        ttk.Label(outer, text="F1 和召回率越高越好，人数误差越低越好。对比使用单帧标注，无法代替整段客流复核。",
                  font=(FONT, -13), foreground=MUTED).pack(anchor="w", pady=(7, 9))
        detail = ttk.Frame(outer)
        detail.pack(fill="both", expand=True)
        self.text = tk.Text(detail, background="#f5f6f7", foreground=INK, font=(FONT, -14), wrap="char",
                            height=2, width=1, highlightthickness=0, relief="flat", padx=14, pady=10,
                            spacing2=4, spacing3=6)
        scroll = ttk.Scrollbar(detail, command=self.text.yview)
        self.text.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.text.pack(side="left", fill="both", expand=True)
        self.refresh()
        self.poll()

    def select(self, panel, label, row, column, fn):
        ttk.Label(panel, text=label).grid(row=row, column=column, sticky="w")
        box = ttk.Combobox(panel, state="readonly", width=1)
        box.grid(row=row, column=column+1, sticky="ew", ipady=4, padx=(8, 15))
        box.bind("<<ComboboxSelected>>", fn)
        return box

    def current(self):
        return Path(self.app.weights or DEFAULT_MODEL)

    def refresh(self):
        self.runs, self.models = catalog()
        self.baseline = self.current()
        self.active.configure(text="当前检测    " + model_name(self.baseline))
        self.models_box.configure(values=[model_name(m) for m in self.models])
        self.models_box.current(1 if self.baseline == DEFAULT_MODEL else 0)
        self.run_box.configure(values=[run_name(run) for run in self.runs] or ["暂无已确认批次"])
        self.run_box.current(0)
        self.reset_selection()

    def reset_selection(self, event=None):
        self.approval = None
        self.candidate = self.models[self.models_box.current()]
        self.run = self.runs[self.run_box.current()] if self.runs else None
        self.update_history()
        self.status.configure(text=("选择候选模型和同一批已确认画面，再点“对比模型”。" if self.run else
                                    "先通过“一键训练”或“视频训练”生成已确认的验证批次。也可直接切换内置模型。"))
        self.controls()

    def update_history(self, selected=None):
        self.records = history(self.run)
        self.history_box.configure(values=[log_name(log) for log in self.records] or ["暂无对比记录"])
        self.history_box.current(self.records.index(selected) if selected in self.records else 0)
        self.show_history()

    def show_history(self, event=None):
        if event is not None:
            self.approval = None
            self.status.configure(text="历史记录仅供查看。启用训练模型前，请重新对比。")
            self.controls()
        self.table.delete(*self.table.get_children())
        lines = ["仅在本机对比，原录像保持不变。", "至少需要 3 张含行人的已确认验证图。训练模型须通过本次对比才能在这里启用。",
                 "更换模型只影响接下来的统计与预标注，不会改写已保存的报表。"]
        if self.records:
            path = self.records[self.history_box.current()]
            try:
                row = record(path)
                lines = [str(row.get("message", "本批次未记录结论。")),
                         f"验证图片 {row.get('images', '—')} 张    ·    含行人 {row.get('positives', '—')} 张",
                         f"记录文件    {path}"]
                for prefix, key, name in (("old", "baseline", "原模型"), ("new", "candidate", "候选模型")):
                    title = str(row.get(key) or name)
                    self.table.insert("", "end", values=(title, *metric_values(row, prefix)))
                    lines.append(f"{name}    {row.get(prefix+'_path') or title}    ·    SHA-256 前 16 位    "
                                 f"{str(row.get(prefix+'_sha256') or '—')[:16]}")
                cases = row.get("hard_cases")
                if isinstance(cases, list) and cases:
                    lines.append("优先复核的验证图片（最多 20 张）")
                    for case in cases[:20]:
                        if isinstance(case, dict):
                            lines.append(f"{case.get('image')}    漏检 {case.get('new_fn')}    误检 {case.get('new_fp')}")
            except (ValueError, OSError, RuntimeError, OverflowError) as exc:
                lines = [f"记录无法读取。{exc}"]
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        self.text.insert("1.0", "\n".join(lines))
        self.text.configure(state="disabled")

    def show_run(self):
        if self.run and self.run.resolve() == self.run and self.run.is_dir():
            self.app.show_directory(self.run)
        else:
            self.status.configure(text="训练批次已移动，请刷新。")

    def controls(self):
        busy = self.stop is not None
        same = self.candidate == self.baseline
        builtin = self.candidate in BUILTINS
        locked = busy or self.app.running
        self.apply.configure(text="手动启用内置模型" if builtin else "启用通过的模型")
        self.compare.configure(text="停止" if busy else "对比模型", style="Stop.TButton" if busy else "Go.TButton")
        for widget, allowed in ((self.models_box, not busy), (self.run_box, self.runs and not busy),
                                (self.history_box, self.records and not busy), (self.logs, self.run),
                                (self.refresh_button, not busy), (self.back, not locked),
                                (self.compare, not self.stop.is_set() if busy else self.run and not same and not locked),
                                (self.apply, not locked and not same and (builtin or self.approval))):
            widget.state(["!disabled" if allowed else "disabled"])
        self.was_running = self.app.running

    def compare_or_stop(self):
        if self.stop:
            self.stop.set()
            self.status.configure(text="正在停止，本次不会切换模型。")
            self.controls()
            return
        self.approval = None
        self.start("compare")

    def switch(self, rollback=False):
        self.start("back" if rollback else "switch")

    def start(self, operation):
        if self.stop or self.app.running:
            return
        if self.baseline != self.current():
            self.refresh()
            self.status.configure(text="当前模型已变化，请重新选择。")
            return
        stop = self.stop = Event()
        self.status.configure(text="正在检查验证集和模型…" if operation == "compare" else "正在校验并加载检测模型…")
        self.controls()
        baseline, candidate, run, approval = self.baseline, self.candidate, self.run, self.approval
        events = self.queue

        def work():
            try:
                if operation == "compare":
                    result = compare_pair(run, baseline, candidate, lambda msg: events.put(("text", msg)), stop)
                else:
                    target = candidate
                    if operation == "back":
                        from local_app import previous_model
                        available, path = previous_model()
                        if not available:
                            raise ValueError("没有可恢复的上一版本。")
                        target = Path(path or DEFAULT_MODEL)
                    marker = ready_to_use(baseline, target, approval, stop, rollback=operation == "back")
                    result = target, marker
                events.put((operation, result))
            except InterruptedError:
                events.put(("stopped", None))
            except Exception as exc:
                events.put(("error", str(exc) or type(exc).__name__))

        Thread(target=work, daemon=True).start()

    def poll(self):
        if not self.stop and (self.baseline != self.current() or self.was_running != self.app.running):
            self.refresh()
        while not self.queue.empty():
            kind, result = self.queue.get()
            if kind == "text":
                if self.stop and not self.stop.is_set():
                    self.status.configure(text=result)
                continue
            cancelled = self.stop.is_set()
            self.stop = None
            if self.closing:
                self.win.destroy()
                return
            try:
                if cancelled or kind == "stopped":
                    self.status.configure(text="已停止，当前模型未更改。")
                elif kind == "error":
                    self.status.configure(text=result)
                elif self.current() != self.baseline or self.app.running:
                    self.refresh()
                    self.status.configure(text="工作台状态已变化，未切换模型。")
                elif kind == "compare":
                    data, path = result
                    self.approval = data if data.get("activate") else None
                    self.update_history(path)
                    self.status.configure(text="对比已保存。可点“打开批次目录”查看记录，本次未自动切换。")
                else:
                    target, marker = result
                    if marker is not None and marker.name == "quick_candidate.json":
                        marker.rename(marker.with_name("verified.json"))
                    self.app.use_model(None if target == DEFAULT_MODEL else str(target))
                    self.refresh()
                    self.status.configure(text="已切换行人检测模型，下次统计生效。")
            except (OSError, ValueError, RuntimeError) as exc:
                self.status.configure(text=str(exc))
            self.controls()
        self.win.after(100, self.poll)

    def close(self, event=None):
        if self.stop:
            self.closing = True
            self.compare_or_stop()
        else:
            self.win.destroy()
