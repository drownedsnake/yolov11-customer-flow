"""Compact review loop for the workbench's checked videos and one persistent project."""
from pathlib import Path
from queue import Empty
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from local_app import FONT, MUTED
from storage import ensure_project, training_project
from training_ui import Training, choose_history, merge_history


def project_home():
    return training_project()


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
        panel = self.sidebar(window)
        self.action = ttk.Button(panel, style="Go.TButton", command=self.toggle)
        self.action.pack(side="bottom", fill="x")
        self.device_status = tk.StringVar(window, value="训练时优先使用 NVIDIA 显卡，其次使用 CPU")
        ttk.Label(panel, textvariable=self.device_status, foreground=MUTED, wraplength=284,
                  font=(FONT, -13)).pack(side="bottom", anchor="w", pady=8)
        self.phase = tk.StringVar(window, value="准备样本")
        self.summary = tk.StringVar(window)
        self.tag_status = tk.StringVar(window)
        ttk.Label(panel, textvariable=self.phase, font=(FONT, -19, "bold"), wraplength=284).pack(
            anchor="w", pady=(2, 8))
        ttk.Label(panel, textvariable=self.summary, wraplength=284).pack(anchor="w")
        ttk.Label(panel, textvariable=self.tag_status, wraplength=284, foreground=MUTED).pack(
            anchor="w", pady=(3, 6))
        ttk.Separator(panel).pack(fill="x", pady=(4, 6))
        for heading, detail in (
            ("1   检查行人框", "左键拖框补人，右键删掉误框。单击选人，按 1 标男、2 标女、3 标未判定。"),
            ("2   确认这一帧", "建议都正确时点“采纳并确认”。想保留未判定时，直接点“确认本帧”。"),
            ("3   验证模型", "确认完本批即训练。可提前使用已确认样本。行人检测需 4 帧，分类需男女各 4 张。"),
        ):
            ttk.Label(panel, text=heading, font=(FONT, -14, "bold")).pack(anchor="w", pady=(4, 2))
            ttk.Label(panel, text=detail, wraplength=284, foreground=MUTED, font=(FONT, -13)).pack(
                anchor="w", pady=(0, 4))
        row = ttk.Frame(panel)
        row.pack(fill="x", pady=7)
        self.button(row, "选择录像", self.add_videos, width=0).pack(side="left", fill="x", expand=True)
        self.button(row, "补充已分类照片", self.manage_attributes, width=0).pack(
            side="left", fill="x", expand=True, padx=(6, 0))

    def add_videos(self):
        videos = filedialog.askopenfilenames(parent=self.win, title="选择用于一键训练的录像",
                    filetypes=[("视频", "*.mp4 *.mkv *.mov *.avi *.m4v *.wmv *.webm *.mpg *.mpeg *.ts"),
                               ("所有文件", "*.*")])
        if videos and self.may_leave():
            self.begin(videos)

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
        old = choose_history(self.win)
        if old:
            self.begin(source=old)

    def begin(self, videos=(), source=None):
        if self.task:
            return
        self.task = "quick"
        self.stop = threading.Event()
        self.drag = None
        self.phase.set("抽帧与预标注" if videos else "合并样本与训练")
        self.device_status.set("训练时优先使用 NVIDIA 显卡，其次使用 CPU")
        self.refresh()
        self.draw()

        def log(message):
            self.events.put(("log", str(message)))

        def work():
            try:
                from quick_training import run_quick
                project = ensure_project(self.project)
                if source:
                    merge_history(project, source, log, self.stop)
                info = run_quick(project, videos, weights=self.weights, progress=log, stop=self.stop)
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
                self.draw()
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
        if not self.samples and not info["male"] and not info["female"] and not info["errors"]:
            self.phase.set("等待导入样本")
            self.log("点右侧“选择录像”开始抽帧，或点“合入往期项目”读取原标注和分类照片。")
        if info.get("detector") and info.get("validation") and not info.get("activate"):
            self.phase.set("已保留原行人模型")
            self.log(info["validation"].get("message", "候选模型未通过验证。"))
        if info.get("detector") and info.get("activate") and not self.stop.is_set():
            try:
                self.on_ready(str(info["detector"]))
                self.weights = str(info["detector"])
                self.phase.set("已启用新行人模型")
                self.log("已通过验证并启用新行人模型。")
            except Exception as exc:
                messagebox.showerror("模型已保存，启用失败", str(exc), parent=self.win)
        self.output.see("end")
