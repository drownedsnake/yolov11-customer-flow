"""Offline appearance model library. Human-labelled crops only."""
from pathlib import Path
from queue import Queue, Empty
from threading import Event, Thread
import json
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

from attributes import active_model, _set_active, versions, import_model, import_photos, train_attributes
from local_app import FONT, MUTED
from storage import ensure_project, training_project
from training_ui import choose_local_project


def open_attributes(parent, project=None):
    try:
        project = ensure_project(project or training_project())
    except (OSError, ValueError) as exc:
        messagebox.showerror("无法打开安装目录中的训练项目", str(exc), parent=parent)
        return
    w = tk.Toplevel(parent)
    w.transient(parent)
    w.title("男女分类 · 样本与模型")
    w.geometry("780x570")
    w.minsize(690, 520)
    former = parent.grab_current()
    w.grab_set()
    area = ttk.Frame(w, padding=18)
    area.pack(fill="both", expand=True)
    ttk.Label(area, text="行人属性模型", font=(FONT, -20, "bold")).pack(anchor="w")
    ttk.Label(area, text="从已确认的全身行人框和分类照片学习。外观估计仅供客流统计，无法确认个人性别。",
              foreground=MUTED).pack(anchor="w", pady=(5, 12))
    location = tk.StringVar(value=str(project))
    bar = ttk.Frame(area)
    bar.pack(fill="x")
    ttk.Entry(bar, textvariable=location, state="readonly").pack(side="left", expand=True, fill="x", ipady=4)
    buttons = []
    paths = {}
    status = tk.StringVar()
    active = tk.StringVar()
    busy = False
    stop = Event()
    queue = Queue()

    def button(box, text, fn):
        b = ttk.Button(box, text=text, command=fn)
        b.pack(side="left", padx=(5, 0))
        buttons.append(b)
        return b

    def choose():
        folder = choose_local_project(w, location.get())
        if folder:
            location.set(str(folder))
            refresh()

    def refresh():
        cur = active_model()
        active.set(f"正在使用    {cur.parent.name}" if cur else "正在使用    Intel 行人属性基础模型")
        tree.delete(*tree.get_children())
        paths.clear()
        folder = Path(location.get())
        for path in versions(folder):
            data = json.loads((path.parent / "verified.json").read_text(encoding="utf-8"))
            metric = f"{data['loss']:.4f}" if 'loss' in data else "—"
            state = "使用中" if path == cur else ("导入" if data.get("imported") else
                     ("验证改善" if data.get("improved") else "沿用旧权重"))
            item = tree.insert("", "end", values=(path.parent.name[:15], data.get("male", "—"),
                               data.get("female", "—"), data.get("val", "—"), metric, state))
            paths[item] = path
        counts = [len(list((folder / "attribute_photos" / k).glob("*.jpg"))) for k in ("male", "female")]
        status.set(f"独立照片库 · 男 {counts[0]}，女 {counts[1]}。训练时会合并该项目中已确认的行人框。")

    def use(reset=False):
        if not reset and not tree.selection():
            return status.set("请先选中一行模型。")
        try:
            _set_active(None if reset else paths[tree.selection()[0]])
            refresh()
        except Exception as exc:
            messagebox.showerror("无法启用", str(exc), parent=w)

    def start(kind):
        nonlocal busy
        folder, src = Path(location.get()), None
        if kind == "model":
            src = filedialog.askopenfilename(parent=w, title="选择 Flow26 训练导出的 attributes.onnx",
                                              filetypes=[("行人属性模型", "*.onnx")])
        elif kind != "train":
            name = "男" if kind == "male" else "女"
            src = filedialog.askdirectory(parent=w, title=f"选择仅含“{name}”的单人全身照片文件夹")
            if src and not messagebox.askokcancel("确认样本类别",
                    f"将此目录及子目录中的所有照片标为“{name}”。请确保每张只含一名行人，且你有权使用。", parent=w):
                return
        if not src and kind != "train":
            return
        def work():
            def report(msg):
                queue.put(("log", msg))
            try:
                destination = ensure_project(folder)
                if kind == "train":
                    train_attributes(destination, progress=report, stop=stop)
                elif kind == "model":
                    import_model(destination, src)
                    report("已导入模型并设为本项目下次继续训练的起点。")
                else:
                    n, dup, bad = import_photos(destination, src, kind, stop=stop, progress=report)
                    report(f"导入 {n} 张，重复或已归类跳过 {dup} 张，无效 {bad} 张。")
                queue.put(("done", None))
            except Exception as exc:
                queue.put(("error", str(exc)))
        busy = True
        stop.clear()
        for b in buttons:
            b.state(["disabled"])
        cancel.state(["!disabled"])
        status.set("正在处理…")
        Thread(target=work, daemon=True).start()
        poll()

    def poll():
        nonlocal busy
        try:
            while True:
                kind, msg = queue.get_nowait()
                if kind == "log":
                    status.set(msg)
                else:
                    busy = False
                    for b in buttons:
                        b.state(["!disabled"])
                    cancel.state(["disabled"])
                    last = status.get()
                    refresh()
                    status.set(msg or last)
                    if kind == "error" and not stop.is_set():
                        messagebox.showerror("操作未完成", msg, parent=w)
                    return
        except Empty:
            w.after(120, poll)

    def close():
        if busy:
            stop.set()
            status.set("正在停止…")
            return
        w.destroy()
        if former and former.winfo_exists():
            former.grab_set()

    button(bar, "新建 / 打开项目", choose)
    ttk.Label(area, textvariable=active, foreground="#087859", font=(FONT, -14, "bold")).pack(anchor="w", pady=10)
    tree = ttk.Treeview(area, columns=tuple("abcdef"), show="headings", height=6)
    for col, title, width in zip("abcdef", ("训练版本", "男", "女", "验证样本", "验证损失", "状态"),
                                 (170, 60, 60, 80, 90, 110)):
        tree.heading(col, text=title)
        tree.column(col, width=width, anchor="center")
    tree.pack(fill="both", expand=True)
    row = ttk.Frame(area)
    row.pack(anchor="w", pady=8)
    for title, handle in (("启用选中版本", use), ("恢复基础模型", lambda: use(True)),
                          ("导入属性 ONNX", lambda: start("model"))):
        button(row, title, handle)
    ttk.Label(area, text="按类别导入已标注的全身照，或在视频训练窗口给行人框打标签。至少男女各 4 张。"
              "训练从本项目最新版本继续，回放新旧样本。验证损失降低才自动切换。", wraplength=640,
              foreground=MUTED).pack(anchor="w", pady=5)
    row = ttk.Frame(area)
    row.pack(anchor="w", pady=6)
    button(row, "添加男样本", lambda: start("male"))
    button(row, "添加女样本", lambda: start("female"))
    button(row, "增量训练", lambda: start("train")).configure(style="Go.TButton")
    cancel = ttk.Button(row, command=stop.set, text="停止", state="disabled")
    cancel.pack(side="left", padx=6)
    ttk.Label(area, textvariable=status, foreground=MUTED, wraplength=635).pack(anchor="w", pady=6)
    refresh()
    w.protocol("WM_DELETE_WINDOW", close)
    return w
