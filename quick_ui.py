"""Compact review loop for the workbench's checked videos and one persistent project."""
import os
from pathlib import Path
from queue import Empty
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from local_app import FONT, MUTED
from training_ui import Training


def project_home():
    base = os.environ.get("LOCALAPPDATA") or Path.home() / ".local" / "share"
    return Path(base) / "Flow26" / "Training"


def open_quick(root, on_ready, weights, videos):
    existing = getattr(root, "training_window", None)
    if existing and existing.winfo_exists():
        existing.lift()
        return existing
    win = tk.Toplevel(root)
    root.training_window = win
    win.transient(root)
    panel = QuickTraining(win, on_ready, weights, videos, project_home())
    win.wait_visibility()
    win.grab_set()
    panel.begin(videos)
    return win


def merge_history(project, folder, log, stop):
    from attributes import TAGS, import_photos
    from dataset_import import import_dataset

    folder = Path(folder).resolve()
    if folder.name == "samples":
        folder = folder.parent
    if folder == Path(project).resolve():
        raise ValueError("当前项目已自动包含，无需再次合入。")
    frames = (folder / "samples").is_dir()
    photos = folder / "attribute_photos"
    if not frames and not photos.is_dir():
        raise ValueError("请选择包含 samples 或 attribute_photos 的 Flow26 训练项目。")
    if frames:
        import_dataset(project, folder, progress=log, stop=stop)
    for label in TAGS:
        if (photos / label).is_dir():
            n, duplicates, invalid = import_photos(project, photos / label, label, progress=log, stop=stop)
            log(f"已合入 {n} 张分类照片，重复 {duplicates} 张，无效 {invalid} 张。")


class QuickTraining(Training):
    def __init__(self, window, on_ready, weights, videos, project):
        self.pending = set()
        self.video_count = len(videos)
        super().__init__(window, on_ready, weights, quick=True)
        self.project = Path(project)
        self.path.set(str(self.project))
        window.title("Flow26    |    一键训练")
        self.accept.configure(text="采纳并确认")
        self.buttons[-1].configure(text="确认本帧")
        self.log(f"本批 {self.video_count} 段。自动合并历史样本，仅使用已确认的标注训练。")

    def settings(self, window):
        panel = ttk.Frame(window, width=260)
        panel.pack(side="right", fill="y", padx=(0, 16), pady=(0, 14))
        panel.pack_propagate(False)
        self.action = ttk.Button(panel, style="Go.TButton", command=self.toggle)
        self.action.pack(side="bottom", fill="x")
        self.device_status = tk.StringVar(window, value="训练时自动选择 NVIDIA 或 CPU")
        ttk.Label(panel, textvariable=self.device_status, foreground=MUTED, wraplength=246).pack(
            side="bottom", anchor="w", pady=9)
        self.phase = tk.StringVar(window, value="准备样本")
        self.summary = tk.StringVar(window)
        self.tag_status = tk.StringVar(window)
        ttk.Label(panel, textvariable=self.phase, font=(FONT, -19, "bold"), foreground="#076451",
                  wraplength=248).pack(anchor="w", pady=(4, 10))
        ttk.Label(panel, textvariable=self.summary, wraplength=245, justify="left").pack(anchor="w")
        ttk.Label(panel, textvariable=self.tag_status, wraplength=245, foreground="#076451").pack(
            anchor="w", pady=(5, 10))
        ttk.Separator(panel).pack(fill="x", pady=6)
        for line in ("先检查框。漏人用左键拖框，误框用右键删除。",
                     "建议正确可点“采纳并确认”。不确定的保留未判定，用“确认本帧”保存。",
                     "确认完本批自动训练。也可随时用已确认样本开始训练，其他帧留到下次。",
                     "行人检测至少 4 帧。男女分类至少各 4 张不同的有效行人图。"):
            ttk.Label(panel, text=line, wraplength=242, foreground=MUTED, justify="left").pack(
                anchor="w", pady=6)
        self.button(panel, "补充已分类照片", self.manage_attributes).pack(fill="x", pady=6)

    def refresh(self):
        super().refresh()
        self.summary.set(f"已确认 {self.reviewed} 帧    ·    本批待审 {len(self.pending)} 帧")
        if not self.task:
            self.action.configure(text="用已确认样本训练")
            self.action.state(["!disabled"])
        if self.task and not self.image:
            self.canvas.configure(cursor="watch")

    def accept_hints(self):
        super().accept_hints()
        self.confirm()

    def confirm(self):
        if self.task or not self.image:
            return
        key = self.samples[self.index]["id"]
        pending = key in self.pending
        if not self.save():
            return
        self.pending.discard(key)
        self.refresh()
        if pending and not self.pending:
            self.begin()
        elif self.pending:
            self.next_pending()
        elif self.index + 1 < len(self.samples):
            self.move(1)

    def next_pending(self):
        if not self.pending:
            return super().next_pending()
        if self.may_leave():
            n = len(self.samples)
            for step in range(1, n+1):
                i = (self.index + step) % n
                if self.samples[i]["id"] in self.pending:
                    self.show(i)
                    return

    def save(self):
        saved = super().save()
        if saved:
            self.pending.discard(self.samples[self.index]["id"])
            self.refresh()
        return saved

    def toggle(self):
        if self.task:
            return super().toggle()
        if self.dirty and not self.save():
            return
        self.begin()

    def merge_history(self):
        if not self.may_leave():
            return
        old = filedialog.askdirectory(parent=self.win, title="合入以前的 Flow26 项目和分类照片")
        if old:
            self.begin(source=old)

    def begin(self, videos=(), source=None):
        if self.task:
            return
        self.task = "quick"
        self.stop = threading.Event()
        self.drag = None
        self.phase.set("抽帧与预标注" if videos else "合并样本与训练")
        self.refresh()
        self.draw()

        def log(message):
            self.events.put(("log", str(message)))

        def work():
            try:
                from quick_training import run_quick
                if source:
                    merge_history(self.project, source, log, self.stop)
                info = run_quick(self.project, videos, weights=self.weights, progress=log, stop=self.stop)
                self.events.put(("result", info))
            except InterruptedError:
                self.events.put(("stopped", "已停止，已确认的标注保留。"))
            except Exception as exc:
                self.events.put(("error", str(exc) or type(exc).__name__))

        threading.Thread(target=work, daemon=True).start()
        self.win.after(65, self.poll)

    def poll(self):
        for _ in range(80):
            try:
                key, value = self.events.get_nowait()
            except Empty:
                break
            if key == "log":
                self.log(value)
                self.output.see("end")
                if value.startswith("训练设备 · "):
                    self.device_status.set(value)
                    self.phase.set("正在训练")
                continue
            self.task = None
            if self.closing:
                self.destroy()
                return
            if key == "result":
                self.present(value)
            else:
                self.phase.set("已停止" if key == "stopped" else "请检查训练数据")
                self.log(value)
                self.refresh()
                if key == "error":
                    messagebox.showerror("训练未完成", value, parent=self.win)
            return
        self.win.after(65, self.poll)

    def present(self, info):
        self.samples = list(info["samples"])
        priority = {key: i for i, key in enumerate(info["pending"])}
        self.samples.sort(key=lambda s: (priority.get(s["id"], len(priority)), s["reviewed"]))
        self.pending = set(priority)
        self.reviewed = sum(s["reviewed"] for s in self.samples)
        self.update_tag_stats()
        self.show(0)
        phase = {"review": "请确认标注", "done": "训练完成", "unchanged": "数据没有变化",
                 "partial": "部分训练完成", "insufficient": "还需要一些标注", "error": "请检查训练数据"}
        self.phase.set(phase.get(info["status"], "处理完成"))
        if info.get("detector") and info.get("activate") and not self.stop.is_set():
            try:
                self.on_ready(str(info["detector"]))
                self.weights = str(info["detector"])
                self.log("已通过验证并启用新行人模型。")
            except Exception as exc:
                messagebox.showerror("模型已保存，启用失败", str(exc), parent=self.win)
        self.output.see("end")
