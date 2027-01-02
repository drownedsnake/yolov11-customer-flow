"""Offline appearance samples and models, with a live preflight for the selected project."""
import json
import tkinter as tk
from queue import Queue, Empty
from threading import Event, Thread
from tkinter import ttk, filedialog, messagebox

import attributes
from local_app import CREDIT, FONT, INK, MUTED, PAPER
from storage import ensure_project, training_project
from training_ui import choose_history, choose_local_project, merge_history, open_training, training_styles


def open_attributes(parent, project=None, on_ready=None, weights=None):
    try:
        project = ensure_project(project or training_project())
    except (OSError, ValueError) as exc:
        messagebox.showerror("无法打开安装目录中的训练项目", str(exc), parent=parent)
        return
    return AttributeWindow(parent, project, on_ready, weights).win


def needed(info):
    """Explain the actual reason training is unavailable, after exclusions."""
    if info["conflicts"]:
        return f"存在 {info['conflicts']} 处标签冲突，请更正后重新检查。"
    missing = [f"{name} {4 - info[key]} 张" for key, name in (("male", "男"), ("female", "女"))
               if info[key] < 4]
    if missing:
        return "还需补充有效样本  ·  " + "，".join(missing)
    return f"可训练  ·  男 {info['male']} 张，女 {info['female']} 张"


def balance_advice(info):
    male, female = info["male"], info["female"]
    if max(male, female) <= 2 * min(male, female):
        return ""
    minority = "男" if male < female else "女"
    return f"样本不均衡，建议优先补充{minority}样本。"


def version_detail(info):
    """Render new checks without requiring that older runs include them."""
    parts = []
    for tag, title in (("male", "男"), ("female", "女")):
        try:
            before = info["before"][tag]["recall"]
            after = info["after"][tag]["recall"]
            parts.append(f"{title}召回率 {before:.1%} → {after:.1%}")
        except (KeyError, ValueError, TypeError):
            continue
    reason = info.get("reason") or ""
    return "\n".join(filter(None, ("    ".join(parts), str(reason)))) or "此版本未记录分组验证结果。"


def load_versions(project):
    """Verify and read models in the worker, never the Tk event loop."""
    current = attributes.active_model()
    rows = []
    for path in attributes.versions(project):
        info = json.loads((path.parent / "verified.json").read_text(encoding="utf8"))
        metric = f"{info['loss']:.4f}" if "loss" in info else "—"
        state = ("使用中" if path == current else "已导入" if info.get("imported") else
                 "验证改善" if info.get("improved") else "未改善")
        values = (path.parent.name[:15], info.get("male", "—"), info.get("female", "—"),
                  info.get("val", "—"), metric, state)
        rows.append((path, values, version_detail(info)))
    return current, rows


def process(job, folder, source, stop, messages):
    """Serialize work so each scan reflects the data from the completed import."""
    def report(text):
        messages.put(("log", str(text)))

    try:
        folder = ensure_project(folder)
        if job == "train":
            attributes.train_attributes(folder, progress=report, stop=stop)
        elif job == "model":
            attributes.import_model(folder, source)
            report("已导入并启用分类模型。")
        elif job == "use":
            built_in = (None, attributes.EXTRA, attributes.BALANCED)
            if source not in built_in and source not in attributes.versions(folder):
                raise ValueError("版本已变化，请重新检查并选择有效模型。")
            attributes._set_active(source)
            report("已启用选中版本。" if source else "已恢复内置分类模型 0230。")
        elif job == "history":
            messages.put(("merged", merge_history(folder, source, report, stop)))
            report("已合入往期项目，正在核对有效样本。")
        elif job in ("male", "female"):
            n, dup, bad = attributes.import_photos(folder, source, job, stop=stop, progress=report)
            report(f"已导入 {n} 张，跳过重复或已归类 {dup} 张，无效 {bad} 张。")
    except InterruptedError:
        report("已停止。已保存的样本仍保留。")
    except Exception as exc:
        messages.put(("error", str(exc) or type(exc).__name__))
    # Reload model history even if the source data has a problem, and vice versa.
    try:
        messages.put(("models", load_versions(folder)))
    except Exception as exc:
        messages.put(("error", f"无法读取版本记录。{exc}"))
    try:
        if job == "scan" or not stop.is_set():
            messages.put(("inventory", attributes.sample_inventory(folder, stop=stop)))
    except InterruptedError:
        report("检查已停止。点击“重新检查”可重试。")
    except Exception as exc:
        messages.put(("error", f"样本检查失败。{exc}"))
    finally:
        messages.put(("done", None))


class AttributeWindow:
    def __init__(self, parent, project, on_ready, weights):
        from app_help import help_button
        self.parent, self.project = parent, project
        self.on_ready, self.weights = on_ready, weights
        self.former = parent.grab_current()
        self.buttons, self.paths, self.details = [], {}, {}
        self.job = self.current = self.inventory = None
        self.closing = False
        self.poll_id = None
        self.stop, self.messages = Event(), Queue()
        w = self.win = tk.Toplevel(parent, bg=PAPER)
        training_styles(w)
        w.transient(parent)
        w.title("Flow26    |    男女分类 · 样本与模型")
        w.geometry(f"{min(834, w.winfo_screenwidth()-36)}x{min(610, w.winfo_screenheight()-84)}")
        w.minsize(690, 520)
        w.grab_set()
        w.protocol("WM_DELETE_WINDOW", self.close)
        w.bind("<Destroy>", self.prevent_late_callback)
        outer = ttk.Frame(w, padding=(16, 10, 16, 12))
        outer.pack(fill="both", expand=True)
        bar = ttk.Frame(outer)
        bar.pack(fill="x", pady=(0, 8))
        ttk.Label(bar, text="男女分类", font=(FONT, -20, "bold")).pack(side="left")
        ttk.Label(bar, text=CREDIT, font=(FONT, -12), foreground=MUTED).pack(side="left", padx=10)
        self.help = help_button(bar, "属性分类")
        self.help.configure(style="Edit.Small.TButton")
        self.help.pack(side="right", padx=(6, 0))
        if not hasattr(parent, "sample_editor"):
            self.button(bar, "新建 / 打开项目", self.choose).pack(side="right")
        self.location = tk.StringVar(w, value=str(project))
        self.folder = ttk.Entry(outer, textvariable=self.location, state="readonly")
        self.folder.pack(fill="x", ipady=2, pady=(0, 7))
        self.folder.xview_moveto(1)
        # Reserve footer space before laying out any tab, even at 690 × 520.
        bottom = ttk.Frame(outer)
        bottom.pack(fill="x", side="bottom", pady=(8, 0))
        self.train = self.button(bottom, "增量训练", lambda: self.start("train"), style="Edit.Go.TButton")
        self.train.pack(side="right", padx=(6, 0))
        self.cancel = ttk.Button(bottom, style="Edit.Small.TButton", command=self.cancel_job, text="停止", width=0, state="disabled")
        self.cancel.pack(side="right")
        self.status = ttk.Label(bottom, foreground=INK, width=1, anchor="w", font=(FONT, -13))
        self.status.pack(side="left", expand=True, fill="x", padx=(0, 6))
        tabs = self.tabs = ttk.Notebook(outer, style="Edit.TNotebook")
        tabs.pack(fill="both", expand=True)
        self.samples, self.models, log = [ttk.Frame(tabs, padding=(12, 8)) for _ in range(3)]
        for page, name in ((self.samples, "训练样本"), (self.models, "模型版本"), (log, "任务记录")):
            tabs.add(page, text=name)
        self.build_samples()
        self.build_models()
        self.output = tk.Text(log, width=1, height=1, font=(FONT, -13), state="disabled",
                              wrap="char", bg=PAPER, fg=INK, relief="flat")
        scroll = ttk.Scrollbar(log, command=self.output.yview)
        scroll.pack(side="right", fill="y")
        self.output.configure(yscrollcommand=scroll.set)
        self.output.pack(fill="both", expand=True)
        self.start("scan")

    def button(self, parent, title, command, style="Edit.Small.TButton"):
        b = ttk.Button(parent, text=title, width=0, command=command, style=style)
        self.buttons.append(b)
        return b

    def build_samples(self):
        page = self.samples
        bar = ttk.Frame(page)
        bar.pack(fill="x")
        self.summary = ttk.Label(bar, font=(FONT, -15, "bold"), width=1)
        self.summary.pack(side="left", expand=True, fill="x")
        self.button(bar, "重新检查", lambda: self.start("scan")).pack(side="right")
        grid = ttk.Frame(page)
        grid.pack(fill="x", pady=(4, 3))
        for i, text in enumerate(("类别", "录像人框", "独立照片", "有效合计")):
            grid.columnconfigure(i, weight=1)
            ttk.Label(grid, text=text, foreground=MUTED, font=(FONT, -13)).grid(row=0, column=i, sticky="w")
        self.numbers = {}
        for row, (tag, name) in enumerate((("male", "男"), ("female", "女")), 1):
            ttk.Label(grid, text=name, font=(FONT, -14, "bold")).grid(row=row, column=0, sticky="w")
            for col, key in enumerate(("video_" + tag, "photo_" + tag, tag), 1):
                label = self.numbers[key] = ttk.Label(grid, text="—", font=(FONT, -15, "bold" if col == 3 else "normal"))
                label.grid(row=row, column=col, sticky="w")
            self.button(grid, "选照片", lambda t=tag: self.photos(t, False)).grid(row=row, column=4, padx=5, pady=2)
            self.button(grid, "选文件夹", lambda t=tag: self.photos(t, True)).grid(row=row, column=5, pady=2)
        ttk.Label(page, text="只导入对应类别的单人全身照。文件夹包含子目录。两类各需至少 4 张有效样本。",
                  foreground=MUTED, font=(FONT, -13)).pack(anchor="w", pady=(0, 5))
        ttk.Separator(page).pack(fill="x", pady=(0, 4))
        self.pending = ttk.Label(page, font=(FONT, -13))
        self.pending.pack(anchor="w")
        self.excluded = ttk.Label(page, foreground=MUTED, font=(FONT, -13))
        self.excluded.pack(anchor="w")
        self.balance = ttk.Label(page, foreground="#9e5210", font=(FONT, -13, "bold"))
        self.balance.pack(anchor="w")
        actions = ttk.Frame(page)
        actions.pack(fill="x", pady=(6, 3))
        self.button(actions, "合入往期项目", self.history).pack(side="left")
        video = "标注录像" if self.on_ready else "返回标注"
        self.button(actions, video, self.label_video).pack(side="left", padx=6)
        ttk.Label(actions, text="外观估计仅供统计，无法确认个人性别。", foreground=MUTED,
                  font=(FONT, -12)).pack(side="right")

    def build_models(self):
        page = self.models
        self.active = ttk.Label(page, font=(FONT, -14, "bold"), width=1)
        self.active.pack(fill="x", pady=(0, 2))
        ttk.Label(page, text="切换版本对整个工作台生效。增量训练从当前模型继续，验证通过后自动启用。",
                  foreground=MUTED, font=(FONT, -13), wraplength=600).pack(anchor="w", pady=(0, 6))
        bar = ttk.Frame(page)
        bar.pack(side="bottom", fill="x", pady=(7, 0))
        self.apply = self.button(bar, "启用选中版本", self.use)
        self.apply.pack(side="left")
        self.reset = self.button(bar, "内置 0230", lambda: self.start("use"))
        self.reset.pack(side="left", padx=6)
        self.extra = self.button(bar, "内置 0238", lambda: self.start("use", attributes.EXTRA))
        self.extra.pack(side="left")
        self.balanced = None
        if attributes.BALANCED.is_file():
            self.balanced = self.button(bar, "轮廓辅助", lambda: self.start("use", attributes.BALANCED))
            self.balanced.pack(side="left", padx=6)
        self.button(bar, "导入属性模型", self.import_model).pack(side="right")
        ttk.Label(page, text="仅支持 Flow26 训练导出的 attributes.onnx。导入照片或录像请切回“训练样本”。",
                  foreground=MUTED, font=(FONT, -13)).pack(side="bottom", anchor="w", pady=(5, 0))
        self.detail = ttk.Label(page, text="选中版本可查看验证结果。", font=(FONT, -13), wraplength=600)
        self.detail.pack(side="bottom", anchor="w", pady=(4, 0))
        box = ttk.Frame(page)
        box.pack(fill="both", expand=True)
        self.tree = ttk.Treeview(box, columns=tuple("abcdef"), show="headings", height=2, selectmode="browse")
        for col, title, width in zip("abcdef", ("训练版本", "男", "女", "验证样本", "验证损失", "状态"),
                                     (158, 54, 54, 77, 80, 92)):
            self.tree.heading(col, text=title)
            self.tree.column(col, width=width, anchor="center")
        scroll = ttk.Scrollbar(box, command=self.tree.yview)
        scroll.pack(side="right", fill="y")
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.pack(fill="both", expand=True)
        self.tree.bind("<<TreeviewSelect>>", self.selection)
        self.empty = ttk.Label(self.tree, text="当前项目暂无分类版本，请先添加样本并训练。", foreground=MUTED)

    def selection(self, event=None):
        chosen = self.tree.selection()
        detail = self.details.get(chosen[0]) if chosen else None
        self.detail.configure(text=detail or "选中版本可查看验证结果。")
        enabled = not self.job and chosen and self.paths.get(chosen[0]) != self.current
        self.apply.state(["!disabled" if enabled else "disabled"])
        self.reset.state(["!disabled" if not self.job and self.current else "disabled"])
        self.extra.state(["!disabled" if not self.job and self.current != attributes.EXTRA else "disabled"])
        if self.balanced:
            self.balanced.state(["!disabled" if not self.job and self.current != attributes.BALANCED else "disabled"])

    def choose(self):
        folder = choose_local_project(self.win, self.project)
        if folder:
            self.project = folder
            self.location.set(str(folder))
            self.folder.xview_moveto(1)
            self.tabs.select(0)
            self.start("scan")

    def photos(self, tag, folder):
        name = "男" if tag == "male" else "女"
        if folder:
            src = filedialog.askdirectory(parent=self.win, title=f"只含{name}样本的全身照文件夹", mustexist=True)
        else:
            src = filedialog.askopenfilenames(parent=self.win, title=f"选择{name}样本，可多选",
                  filetypes=[("单人全身照", "*.jpg *.jpeg *.png *.webp *.bmp")])
        if not src:
            return
        count = "目录及子目录中的所有照片" if folder else f"选中的 {len(src)} 张照片"
        if messagebox.askokcancel("核对类别", f"将{count}标为“{name}”。请确认每张只含一人且有权使用。",
                                  parent=self.win):
            self.start(tag, src if folder else list(src))

    def history(self):
        source = choose_history(self.win)
        if source:
            self.start("history", source)

    def label_video(self):
        self.close()
        if self.on_ready:
            open_training(self.parent, self.on_ready, self.weights, project=self.project)

    def import_model(self):
        src = filedialog.askopenfilename(parent=self.win, title="导入 Flow26 训练导出的 attributes.onnx",
                                        filetypes=[("Flow26 分类模型", "*.onnx")])
        if src:
            self.start("model", src)

    def use(self):
        if self.tree.selection():
            self.start("use", self.paths[self.tree.selection()[0]])

    def show_versions(self, current, rows):
        self.current = current
        name = "Intel 0238" if current == attributes.EXTRA else (current.parent.name if current else "Intel 0230")
        if current == attributes.BALANCED:
            name = "轮廓辅助"
        self.active.configure(text="当前分类模型  ·  " + name)
        self.tree.delete(*self.tree.get_children())
        self.paths.clear()
        self.details.clear()
        for path, values, detail in rows:
            item = self.tree.insert("", "end", values=values)
            self.paths[item], self.details[item] = path, detail
        if rows:
            self.empty.place_forget()
            self.tree.selection_set(self.tree.get_children()[0])
        else:
            self.empty.place(relx=.5, rely=.62, anchor="center")

    def show_inventory(self, info):
        self.inventory = info
        for key, label in self.numbers.items():
            label.configure(text=str(info[key]))
        self.summary.configure(text=needed(info))
        self.balance.configure(text=balance_advice(info))
        self.pending.configure(text=f"待确认 {info['pending']} 帧    ·    已确认但未分类 {info['unknown']} 个框")
        self.excluded.configure(text=f"已排除    过小 {info['small']}    重复 {info['duplicates']}    "
                                     f"无效 {info['invalid']}    标签冲突 {info['conflicts']}")

    def can_train(self):
        return self.inventory and not self.inventory["conflicts"] and min(
            self.inventory["male"], self.inventory["female"]) >= 4

    def start(self, job, source=None):
        if self.job:
            return
        self.job, self.inventory = job, None
        self.stop.clear()
        self.summary.configure(text="正在增量训练…" if job == "train" else "正在核对有效样本…")
        self.pending.configure(text="检查已确认的录像人框和独立照片")
        self.excluded.configure(text=" ")
        self.balance.configure(text="")
        if job == "scan":
            self.show_versions(None, [])
            self.active.configure(text="正在读取当前模型…")
            for number in self.numbers.values():
                number.configure(text="—")
        for button in self.buttons:
            button.state(["disabled"])
        self.cancel.state(["!disabled" if job not in ("model", "use") else "disabled"])
        action = {"male": "导入男样本", "female": "导入女样本", "train": "训练分类模型",
                  "scan": "检查样本", "model": "导入模型", "use": "切换模型", "history": "合入往期项目"}
        self.last_error = None
        self.log(f"{self.project.name}  ·  {action[job]}…")
        Thread(target=process, args=(job, self.project, source, self.stop, self.messages), daemon=True).start()
        self.poll()

    def log(self, message):
        brief = message.splitlines()[0] if message else ""
        self.status.configure(text=brief if len(brief) <= 30 else brief[:26] + "… 见记录")
        self.output.configure(state="normal")
        self.output.insert("end", message + "\n")
        self.output.delete("1.0", "end-500lines linestart")
        self.output.see("end")
        self.output.configure(state="disabled")

    def poll(self):
        self.poll_id = None
        try:
            for _ in range(80):
                kind, payload = self.messages.get_nowait()
                if kind == "inventory":
                    self.show_inventory(payload)
                elif kind == "models":
                    self.show_versions(*payload)
                elif kind == "merged":
                    editor = getattr(self.parent, "sample_editor", None)
                    if editor and editor.project == self.project:
                        editor.reload_samples(payload)
                elif kind == "error":
                    self.last_error = payload
                    self.log(payload)
                elif kind == "log":
                    self.log(payload)
                elif kind == "done":
                    job, self.job = self.job, None
                    if self.closing:
                        self.close()
                        return
                    for button in self.buttons:
                        button.state(["!disabled"])
                    self.selection()
                    self.cancel.state(["disabled"])
                    if not self.can_train():
                        self.train.state(["disabled"])
                    if self.inventory is None:
                        self.summary.configure(text="未完成检查，请点击“重新检查”")
                        self.pending.configure(text="请在任务记录中查看原因。")
                        for number in self.numbers.values():
                            number.configure(text="—")
                    if self.last_error:
                        self.status.configure(text="操作未完成，请查看任务记录。")
                        self.tabs.select(2)
                        messagebox.showerror("操作未完成", self.last_error, parent=self.win)
                    elif job == "scan" and self.inventory:
                        if self.inventory["conflicts"]:
                            self.log("请到录像标注或照片库中修正矛盾类别。")
                        elif not self.can_train():
                            self.log("可添加单人全身照，或在录像中标注并确认。")
                        else:
                            self.log("样本检查完成，可点击“增量训练”。")
                    return
        except Empty:
            pass
        self.poll_id = self.win.after(65, self.poll)

    def prevent_late_callback(self, event):
        if event.widget == self.win:
            self.stop.set()
            if self.poll_id:
                self.win.after_cancel(self.poll_id)

    def cancel_job(self):
        self.stop.set()
        self.cancel.state(["disabled"])
        self.status.configure(text="正在停止…")

    def close(self):
        if self.job:
            self.closing = True
            self.cancel_job()
            return
        self.win.destroy()
        if self.former and self.former.winfo_exists():
            self.former.grab_set()
