"""Desktop actions for importing old reports and reviewing this run's event ledger."""
import threading
import tkinter as tk
from datetime import timedelta
from pathlib import Path
from queue import Empty, Queue
from tkinter import filedialog, messagebox, ttk

from reporting import (DIRECTIONS, LABELS, SCREEN_LABELS, _date, _events, _label,
                       _screen_mode, merge_legacy, write_flow_report)


def _export(window, button, action, complete):
    """Write away from the Tk thread. The callback runs on Tk's main thread."""
    queue = Queue()

    def run():
        try:
            queue.put((True, action()))
        except Exception as exc:
            queue.put((False, str(exc)))

    def poll():
        try:
            ok, value = queue.get_nowait()
        except Empty:
            window.after(120, poll)
            return
        button.configure(state="normal", text=old)
        window.protocol("WM_DELETE_WINDOW", window.destroy)
        if ok:
            complete(value)
        else:
            messagebox.showerror("无法导出", value, parent=window)

    old = button.cget("text")
    button.configure(state="disabled", text="出表中…")
    window.protocol("WM_DELETE_WINDOW", lambda: None)
    threading.Thread(target=run, daemon=True).start()
    window.after(120, poll)


def open_merge(parent):
    files = filedialog.askopenfilenames(parent=parent, title="选择原始人流明细，可多选",
                                       filetypes=[("历史表格", "*.xlsx *.xls *.csv")])
    if not files:
        return
    win = tk.Toplevel(parent)
    win.title("合并历史报表")
    win.transient(parent)
    win.grab_set()
    panel = ttk.Frame(win, padding=20)
    panel.pack(fill="both", expand=True)
    ttk.Label(panel, text=f"已选 {len(files)} 份表格 · 原表保持不变").pack(anchor="w")
    fields = []
    for title in ("地点 / 商圈", "日期或日期范围（可选，仅作标题）"):
        ttk.Label(panel, text=title).pack(anchor="w", pady=(12, 5))
        entry = ttk.Entry(panel, width=46)
        entry.pack(fill="x")
        fields.append(entry)
    fields[0].focus_set()
    adjust = tk.BooleanVar(win, value=False)
    ttk.Checkbutton(panel, text="在原始列旁增加历史修正列", variable=adjust).pack(anchor="w", pady=(14, 4))
    ttk.Label(panel, foreground="#546b78", wraplength=405,
              text="按每行总人数处理，少于 80 不变，80–120 乘 3/4，超过 120 乘 2/3。以前已修正的表请勿勾选。").pack(anchor="w")

    def save():
        place, date = (f.get().strip() for f in fields)
        if not place:
            messagebox.showwarning("需要地点", "请输入商圈或门店名称。", parent=win)
            return
        path = filedialog.asksaveasfilename(parent=win, defaultextension=".xlsx",
                                            title="另存汇总，请使用新文件名",
                                            filetypes=[("Excel", "*.xlsx")], initialfile="出入流量数据汇总.xlsx")
        if path:
            enabled = adjust.get()
            _export(win, button, lambda: merge_legacy(files, path, place, date, enabled), done)

    def done(info):
        detail = f"已合并 {info['success_count']} 张明细表。\n{info['output_path']}"
        if info["errors"]:
            detail += "\n部分文件未合并，请查看工作簿中的异常记录。"
        messagebox.showinfo("导出完成", detail, parent=win)
        win.destroy()

    button = ttk.Button(panel, text="另存汇总", command=save)
    button.pack(anchor="e", pady=(14, 0))
    return win


def _snapshot(results):
    # Share immutable raw events, isolate only user edits from the previous export.
    return [dict(r, edits=dict(r.get("edits", {})), additions=list(r.get("additions", []))) for r in results]


def _manual(row, frame, direction, label):
    if not 1 <= frame <= row["decoded_frames"]:
        raise ValueError("帧号应在本段录像范围内。")
    if row.get("count_mode") == "screen":
        direction = "screen"
    seconds = (frame - 1) * row["video_seconds"] / row["decoded_frames"] if row.get("video_seconds") else None
    stamp = _date(row.get("start_time"))
    if stamp and seconds is not None:
        stamp = (stamp + timedelta(seconds=seconds)).isoformat(sep=" ", timespec="milliseconds")
    else:
        stamp = None
    return (row["video"], direction, None, frame, seconds, stamp, None, None, label, None)


def _source_file(sources, key):
    if not sources:
        return None
    if isinstance(sources, dict):
        return sources.get(key)
    base = Path(sources).resolve()
    path = (base / key).resolve()
    return path if path.is_relative_to(base) else None


def _preview(path, row, frame, point):
    import cv2
    from PIL import Image

    if not path or not Path(path).is_file():
        raise ValueError("未找到原视频，仍可根据事件清单复核。")
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened() or (frame > 1 and not cap.set(cv2.CAP_PROP_POS_FRAMES, frame - 1)):
            raise ValueError("无法定位该帧，请检查视频。")
        ok, img = cap.read()
        if not ok:
            raise ValueError("无法读取该帧。")
    finally:
        cap.release()
    scale = min(680 / img.shape[1], 430 / img.shape[0], 1)
    if scale < 1:
        img = cv2.resize(img, (max(1, round(img.shape[1] * scale)), max(1, round(img.shape[0] * scale))),
                         interpolation=cv2.INTER_AREA)
    screen_mode = row.get("count_mode") == "screen"
    paths = [("roi", (121, 193, 255)), ("exclude_roi", (83, 78, 251))] if screen_mode else [
        ("line", (55, 226, 185)), ("roi", (121, 193, 255))]
    for key, color in paths:
        values = row.get(key)
        if not isinstance(values, str) or not values:
            continue
        try:
            coords = [round(float(v)*scale) for v in values.split(",")]
            gate = list(zip(coords[::2], coords[1::2]))
            if key != "line" and len(gate) > 2:
                gate.append(gate[0])
            for a, b in zip(gate, gate[1:]):
                cv2.line(img, a, b, (30, 30, 30), 4, cv2.LINE_AA)
                cv2.line(img, a, b, color, 2, cv2.LINE_AA)
        except (ValueError, OverflowError):
            pass
    if point is not None and point[0] is not None:
        x, y = (round(v * scale) for v in point)
        cv2.circle(img, (x, y), 12, (190, 240, 92) if screen_mode else (0, 130, 255), 3, cv2.LINE_AA)
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))


class _Review:
    def __init__(self, win, results, output, options, sources):
        self.win = win
        self.rows = _snapshot(results)
        self.available = [r for r in self.rows if not r.get("error")]
        self.screen_mode = _screen_mode(self.rows)
        self.labels = SCREEN_LABELS if self.screen_mode else LABELS
        self.output = Path(output)
        self.options, self.sources = options, sources
        self.pending = False
        self.render_job = None
        self.selected = None
        self._layout()
        self.video.current(0)
        self.select_clip()

    def _layout(self):
        win = self.win
        win.title("画面人数复核与补录" if self.screen_mode else "过线复核与补录")
        win.geometry(f"{min(1170, win.winfo_screenwidth()-50)}x{min(760, win.winfo_screenheight()-90)}")
        win.minsize(850, 530)
        panel = ttk.Frame(win, padding=14)
        panel.pack(fill="both", expand=True)
        top = ttk.Frame(panel)
        top.pack(fill="x", pady=(0, 10))
        ttk.Label(top, text="复核录像").pack(side="left")
        self.video = ttk.Combobox(top, state="readonly", values=[r["video"] for r in self.available])
        self.video.pack(side="left", fill="x", expand=True, padx=10)
        self.video.bind("<<ComboboxSelected>>", self.select_clip)
        self.save_button = ttk.Button(top, text="另存复核表", command=self.save)
        self.save_button.pack(side="right")
        tools = ttk.Frame(panel)
        tools.pack(side="bottom", fill="x", pady=(10, 0))
        self.status = tk.StringVar(win)
        ttk.Label(panel, textvariable=self.status, foreground="#476474", wraplength=800).pack(
            side="bottom", anchor="w", pady=(8, 0))
        for title, command in (("保存修改", self.apply), ("剔除 / 撤销", self.undo), ("按帧补录", self.add)):
            ttk.Button(tools, text=title, command=command).pack(side="right", padx=3)
        self.frame = tk.StringVar(win)
        ttk.Label(tools, text="帧号").pack(side="left")
        entry = ttk.Entry(tools, textvariable=self.frame, width=9)
        entry.pack(side="left", padx=4)
        entry.bind("<Return>", self.show_frame)
        ttk.Button(tools, text="定位", command=self.show_frame).pack(side="left", padx=(0, 8))
        self.direction = None
        if not self.screen_mode:
            self.direction = ttk.Combobox(tools, values=list(DIRECTIONS.values()), width=7, state="readonly")
            self.direction.pack(side="left", padx=4)
        self.label = ttk.Combobox(tools, values=list(self.labels.values()), width=9, state="readonly")
        self.label.pack(side="left", padx=4)
        left = ttk.Frame(panel)
        left.pack(side="left", fill="y", padx=(0, 9))
        self.table = ttk.Treeview(left, columns=("frame", "track", "direction", "label", "status"),
                                  show="headings", height=10, selectmode="browse")
        if self.screen_mode:
            self.table.configure(displaycolumns=("frame", "track", "label", "status"))
        for col, title, width in zip(self.table["columns"], ("帧号", "轨迹", "方向", "外观", "状态"),
                                     (77, 58, 60, 74, 70)):
            self.table.heading(col, text=title)
            self.table.column(col, width=width, anchor="center", stretch=False)
        bar = ttk.Scrollbar(left, command=self.table.yview, orient="vertical")
        self.table.configure(yscrollcommand=bar.set)
        bar.pack(side="right", fill="y")
        self.table.pack(side="left", fill="both", expand=True)
        self.table.bind("<<TreeviewSelect>>", self.select)
        self.screen = tk.Label(panel, bg="#12232e", fg="#dbe7e9", width=1, height=1)
        self.screen.pack(fill="both", expand=True)
        self.screen.bind("<Configure>", self.rescale)
        self.image = None

    def select_clip(self, event=None):
        self.row = self.available[self.video.current()]
        self.refresh()

    def refresh(self, index=0):
        self.selected = None
        self.table.delete(*self.table.get_children())
        self.entries = list(_events(self.row))
        valid = 0
        counts = dict.fromkeys(self.labels, 0)
        for i, (event, direction, label, keep, status) in enumerate(self.entries):
            self.table.insert("", "end", iid=str(i), values=(event[3], event[2] or "—", DIRECTIONS.get(direction, ""),
                                                          self.labels[label], status))
            valid += int(keep)
            counts[label] += int(keep)
        if self.screen_mode:
            breakdown = "    ".join(f"{name} {counts[key]}" for key, name in self.labels.items())
            self.status.set(f"本段计入 {valid} 人    ·    {breakdown}    ·    共 {self.row.get('decoded_frames', 0)} 帧\n"
                            "绿色圆圈标出目标，橙线圈出有效区，红线圈出排除区。每条轨迹计一次，复核仅影响新表。")
        else:
            self.status.set(f"本段计入 {valid} 人次，共 {self.row.get('decoded_frames', 0)} 帧。"
                            "选中事件后修改方向或分类。定位到漏计帧后可补录。复核仅影响新表。")
        if self.entries:
            chosen = str(min(index, len(self.entries)-1))
            self.table.selection_set(chosen)
            self.table.see(chosen)
        else:
            if self.direction is not None:
                self.direction.current(0)
            self.label.set(self.labels["unknown"])
            self.frame.set("1")
            self.show_frame()

    def select(self, event=None):
        if not self.table.selection():
            return
        self.selected = int(self.table.selection()[0])
        entry, direction, label, _, _ = self.entries[self.selected]
        if self.direction is not None:
            self.direction.set(DIRECTIONS[direction])
        self.label.set(self.labels[label])
        self.frame.set(str(entry[3]))
        self.show_frame()

    def _frame_number(self):
        try:
            frame = int(self.frame.get())
            if 1 <= frame <= self.row.get("decoded_frames", 0):
                return frame
        except ValueError:
            pass
        messagebox.showwarning("帧号无效", "请输入本段录像中的有效帧号。", parent=self.win)
        return None

    def show_frame(self, event=None):
        frame = self._frame_number()
        if frame is None:
            return
        entry = self.entries[self.selected][0] if self.selected is not None else None
        point = entry[6:8] if entry and entry[3] == frame else None
        self.request = (self.row, frame, point)
        self.image = None
        self.screen.configure(image="", text="读取中…")
        if not self.pending:
            self._start_render()

    def _start_render(self):
        request = self.request
        row, frame, point = request
        self.pending = True
        queue = Queue()

        def run():
            try:
                queue.put(_preview(_source_file(self.sources, row["video"]), row, frame, point))
            except Exception as exc:
                queue.put(str(exc))

        def poll():
            try:
                value = queue.get_nowait()
            except Empty:
                self.win.after(65, poll)
                return
            self.pending = False
            if request is not self.request:
                self._start_render()
            elif isinstance(value, str):
                self.screen.configure(text=value, image="")
            else:
                self.image = value
                self.rescale()

        threading.Thread(target=run, daemon=True).start()
        self.win.after(65, poll)

    def rescale(self, event=None):
        if self.image is not None:
            from PIL import ImageTk

            img = self.image.copy()
            img.thumbnail((max(self.screen.winfo_width()-4, 1), max(self.screen.winfo_height()-4, 1)))
            self.photo = ImageTk.PhotoImage(img)
            self.screen.configure(image=self.photo, text="")

    def _choices(self):
        direction = "screen" if self.screen_mode else list(DIRECTIONS)[self.direction.current()]
        return direction, list(self.labels)[self.label.current()]

    def apply(self):
        if self.selected is None:
            return
        frame = self._frame_number()
        if frame != self.entries[self.selected][0][3]:
            messagebox.showwarning("帧号已变更", "保存修改仅更改选中事件。新帧请使用补录。", parent=self.win)
            return
        direction, label = self._choices()
        n = self.selected - len(self.row["events"])
        if n < 0:
            self.row["edits"][self.selected] = (direction, label, True)
        else:
            self.row["additions"][n] = _manual(self.row, frame, direction, label)
        self.refresh(self.selected)

    def undo(self):
        i = self.selected
        if i is None:
            return
        n = i - len(self.row["events"])
        if n >= 0:
            self.row["additions"].pop(n)
        elif i in self.row["edits"]:
            self.row["edits"].pop(i)
        else:
            entry = self.row["events"][i]
            self.row["edits"][i] = (entry[1], _label(entry), False)
        self.refresh(i)

    def add(self):
        frame = self._frame_number()
        if frame is not None:
            self.row["additions"].append(_manual(self.row, frame, *self._choices()))
            self.refresh(len(self.entries))

    def save(self):
        dest = filedialog.asksaveasfilename(parent=self.win, title="另存复核表", defaultextension=".xlsx",
                                            initialdir=str(self.output.parent),
                                            initialfile=self.output.stem + "_复核.xlsx",
                                            filetypes=[("Excel", "*.xlsx")])
        if not dest:
            return
        if Path(dest).resolve() == self.output.resolve():
            messagebox.showwarning("保留原表", "请选用新的文件名。", parent=self.win)
            return
        data = _snapshot(self.rows)
        _export(self.win, self.save_button, lambda: write_flow_report(data, dest, **self.options),
                lambda p: messagebox.showinfo("复核已保存", str(p), parent=self.win))


def open_review(parent, results, output, place="", date_label="", adjust=False, back_direction=None, sources=None):
    if not any(not r.get("error") for r in results):
        messagebox.showinfo("没有可复核的录像", "请先完成至少一段视频的分析。", parent=parent)
        return
    window = tk.Toplevel(parent)
    window.transient(parent)
    window.grab_set()
    options = dict(place=place, date_label=date_label, adjust=adjust, back_direction=back_direction)
    _Review(window, results, output, options, sources)
    return window
