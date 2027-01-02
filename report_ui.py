"""Desktop actions for importing old reports and reviewing this run's event ledger."""
from bisect import bisect_right
from collections import deque
import threading
import tkinter as tk
from datetime import datetime, timedelta
from pathlib import Path
from queue import Empty, Queue
from tkinter import filedialog, messagebox, ttk

from reporting import (DIRECTIONS, FACING, LABELS, MOVEMENT, _date, _events, _screen_details,
                       _screen_mode, merge_legacy)
from save_report import choose_workbook, workbook_path
from storage import monthly_reports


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
    ttk.Label(panel, text="汇总表保存在安装目录的 Flow26Data/Reports 下。", foreground="#546b78").pack(anchor="w")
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
        try:
            suggested = monthly_reports() / f"{datetime.now():%Y%m%d_%H%M%S}_合并汇总.xlsx"
            path = choose_workbook(win, suggested, "另存汇总，请在报表目录中使用新文件名")
        except (ValueError, OSError, RuntimeError) as exc:
            messagebox.showerror("无法保存汇总表", str(exc), parent=win)
            return
        if path:
            enabled = adjust.get()
            _export(win, button, lambda: merge_legacy(files, workbook_path(path), place, date, enabled), done)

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


def _unknown_ids(entries):
    """Original event indexes, excluding removed records and unrelated movement flags."""
    return [i for i, (_, _, label, keep, _) in enumerate(entries) if keep and label == "unknown"]


def _next_unknown(groups, clip, after):
    """Advance in recording order, wrapping at the end of the batch."""
    here = groups[clip]
    pos = bisect_right(here, after)
    if pos < len(here):
        return clip, here[pos]
    for offset in range(1, len(groups)):
        other = (clip + offset) % len(groups)
        if groups[other]:
            return other, groups[other][0]
    return (clip, here[0]) if here and here[0] != after else None


class _Review:
    def __init__(self, win, results, sources, save_review):
        self.win = win
        self.rows = _snapshot(results)
        self.available = [r for r in self.rows if not r.get("error")]
        self.screen_mode = _screen_mode(self.rows)
        self.labels = {key: LABELS[key] for key in ("male", "female", "unknown")}
        self.save_review, self.sources = save_review, sources
        self.draft = None
        self.pending = False
        self.history = deque(maxlen=100)
        self.unknown = [_unknown_ids(_events(row)) for row in self.available]
        self.selected = None
        self._layout()
        self.video.current(0)
        self.select_clip()

    def _layout(self):
        from app_help import help_button
        from local_app import FONT, MUTED, CREDIT

        win = self.win
        win.title("画面人数复核与补录" if self.screen_mode else "过线复核与补录")
        win.geometry(f"{min(1170, win.winfo_screenwidth()-50)}x{min(760, win.winfo_screenheight()-90)}")
        win.minsize(850, 530)
        panel = ttk.Frame(win, padding=14)
        panel.pack(fill="both", expand=True)
        top = ttk.Frame(panel)
        top.pack(fill="x", pady=(0, 10))
        ttk.Label(top, text="画面复核" if self.screen_mode else "过线复核",
                  font=(FONT, -19, "bold")).pack(side="left")
        self.video = ttk.Combobox(top, state="readonly", values=[r["video"] for r in self.available])
        self.video.pack(side="left", fill="x", expand=True, padx=10)
        self.video.bind("<<ComboboxSelected>>", self.select_clip)
        self.save_button = ttk.Button(top, text="另存复核表", style="Go.TButton", command=self.save)
        self.save_button.pack(side="right")
        help_button(top, "复核与报表").pack(side="right", padx=(0, 10))
        filters = ttk.Frame(panel)
        filters.pack(fill="x", pady=(0, 10))
        self.only_unknown = tk.BooleanVar(win)
        ttk.Checkbutton(filters, text="只看未判定", variable=self.only_unknown,
                        command=self.filter_changed).pack(side="left")
        self.next_button = ttk.Button(filters, text="下一条未判定", command=self.next_unknown, width=0)
        self.next_button.pack(side="left", padx=10)
        self.tally = tk.StringVar(win)
        ttk.Label(filters, textvariable=self.tally, foreground=MUTED).pack(side="left")
        self.undo_button = ttk.Button(filters, text="撤销上一步", command=self.undo, width=0)
        self.undo_button.pack(side="right")
        tools = ttk.Frame(panel)
        tools.pack(side="bottom", fill="x", pady=(10, 0))
        self.status = tk.StringVar(win)
        self.notice = tk.StringVar(win)
        info = ttk.Frame(panel)
        info.pack(side="bottom", fill="x", pady=(3, 0))
        ttk.Label(info, text=CREDIT, foreground=MUTED, font=(FONT, -12)).pack(side="right")
        ttk.Label(info, textvariable=self.notice, foreground=MUTED, wraplength=640).pack(side="left")
        ttk.Label(panel, textvariable=self.status, wraplength=810).pack(side="bottom", anchor="w", pady=(8, 0))
        self.apply_button = ttk.Button(tools, text="保存修改", command=self.apply, width=0)
        self.apply_button.pack(side="right")
        self.remove_button = ttk.Button(tools, text="剔除记录", command=self.remove, width=0)
        self.remove_button.pack(side="right", padx=6)
        ttk.Button(tools, text="按帧补录", command=self.add, width=0).pack(side="right")
        self.frame = tk.StringVar(win)
        ttk.Label(tools, text="帧号").pack(side="left")
        entry = ttk.Entry(tools, textvariable=self.frame, width=9)
        entry.pack(side="left", padx=4)
        entry.bind("<Return>", self.show_frame)
        ttk.Button(tools, text="定位", command=self.show_frame, width=0).pack(side="left", padx=(0, 8))
        self.direction = None
        if not self.screen_mode:
            ttk.Label(tools, text="方向").pack(side="left")
            self.direction = ttk.Combobox(tools, values=list(DIRECTIONS.values()), width=7, state="readonly")
            self.direction.pack(side="left", padx=4)
        ttk.Label(tools, text="外观").pack(side="left", padx=(6, 0))
        self.label = ttk.Combobox(tools, values=list(self.labels.values()), width=9, state="readonly")
        self.label.pack(side="left", padx=4)
        left = ttk.Frame(panel)
        left.pack(side="left", fill="y", padx=(0, 9))
        columns = [("frame", "帧号", 68), ("track", "轨迹", 58), ("direction", "方向", 80)]
        if self.screen_mode:
            columns.append(("facing", "朝向", 80))
        columns.extend([("label", "外观", 66), ("status", "状态", 65)])
        self.table = ttk.Treeview(left, columns=tuple(col for col, *_ in columns),
                                  show="headings", height=10, selectmode="browse")
        for col, title, width in columns:
            self.table.heading(col, text=title)
            self.table.column(col, width=width, anchor="center", stretch=False)
        bar = ttk.Scrollbar(left, command=self.table.yview, orient="vertical")
        self.table.configure(yscrollcommand=bar.set)
        bar.pack(side="right", fill="y")
        self.table.pack(side="left", fill="both", expand=True)
        self.table.bind("<<TreeviewSelect>>", self.select)
        self.table.bind("<Return>", self.reset_fields)
        self.table.bind("<Double-Button-1>", self.reset_fields)
        self.screen = tk.Label(panel, bg="#1b1d21", fg="#e8eaed", width=1, height=1)
        self.screen.pack(fill="both", expand=True)
        self.screen.bind("<Configure>", self.rescale)
        self.image = None

    def select_clip(self, event=None):
        if self._dirty():
            self.video.current(self.clip)
            self.notice.set("请先保存当前修改。双击原记录可放弃尚未保存的修改。")
            return
        self.clip = self.video.current()
        self.row = self.available[self.clip]
        self.refresh()

    def _dirty(self):
        if self.selected is None:
            return False
        event, direction, label, _, _ = self.entries[self.selected]
        return self.frame.get().strip() == str(event[3]) and (direction, label) != self._choices()

    def filter_changed(self):
        if self._dirty():
            self.only_unknown.set(not self.only_unknown.get())
            self.notice.set("当前分类或方向有变更，请先保存修改，再切换筛选。")
            return
        self.refresh(self.selected or 0)

    def next_unknown(self):
        if self._dirty():
            self.notice.set("请先保存当前修改，再查看下一条未判定。")
            return
        target = _next_unknown(self.unknown, self.clip, self.selected if self.selected is not None else -1)
        if target is None:
            self.notice.set("只剩当前这一条未判定。" if any(self.unknown) else "整批录像没有未判定记录。")
            return
        self.clip, index = target
        self.video.current(self.clip)
        self.row = self.available[self.clip]
        self.refresh(index)

    def refresh(self, index=0, action=""):
        self.selected = None
        self.table.delete(*self.table.get_children())
        self.entries = list(_events(self.row))
        # Keep full ledger indexes even when the table shows a subset.
        self.unknown[self.clip] = _unknown_ids(self.entries)
        total_unknown = sum(map(len, self.unknown))
        self.next_button.state(["!disabled" if total_unknown else "disabled"])
        self.undo_button.state(["!disabled" if self.history else "disabled"])
        self.tally.set(f"本段未判定 {len(self.unknown[self.clip])}    /    全批 {total_unknown}    ·    "
                       "未判定计入总人数，与行进方向分开统计。")
        counts = dict.fromkeys(self.labels, 0)
        rear_count = 0
        visible = []
        for i, (event, direction, label, keep, status) in enumerate(self.entries):
            counts[label] += int(keep)
            if self.screen_mode:
                movement, facing, _ = _screen_details(event, label)
                rear_count += int(keep and facing == "back")
                details = (MOVEMENT[movement], FACING[facing])
            else:
                details = (DIRECTIONS[direction],)
            if self.only_unknown.get() and (not keep or label != "unknown"):
                continue
            visible.append(i)
            self.table.insert("", "end", iid=str(i), values=(event[3], event[2] or "—", *details,
                                                             self.labels[label], status))
        breakdown = "    ".join(f"{name} {counts[key]}" for key, name in self.labels.items())
        if self.screen_mode:
            breakdown += f"    其中背面 {rear_count}"
        unit = "人" if self.screen_mode else "人次"
        self.status.set(f"本段计入 {sum(counts.values())} {unit}    ·    {breakdown}    ·    "
                        f"共 {self.row.get('decoded_frames', 0)} 帧    ·    筛选不影响导出范围")
        self.notice.set(action or "选择记录修改外观，定位到漏计帧可补录。另存复核表后保留修改。")
        self.apply_button.state(["!disabled" if visible else "disabled"])
        self.remove_button.state(["!disabled" if visible else "disabled"])
        if visible:
            chosen = str(next((i for i in visible if i >= index), visible[0]))
            self.table.selection_set(chosen)
            self.table.focus(chosen)
            self.table.see(chosen)
            self.select()
        else:
            if self.direction is not None:
                self.direction.current(0)
            self.label.set(self.labels["unknown"])
            self.frame.set("1")
            if self.only_unknown.get():
                self.notice.set(action + ("本段无未判定，点“下一条未判定”切换录像。" if total_unknown
                                          else "整批录像没有未判定记录，可取消筛选查看全部。"))
            elif not action:
                self.notice.set("本段暂无记录，输入帧号后可定位并补录。")
            if self.row.get("decoded_frames", 0):
                self.show_frame()
            else:
                self.request = None
                self.image = None
                self.screen.configure(image="", text="本段没有可定位的画面。")

    def select(self, event=None):
        current = self.table.selection()
        if not current or self.selected == int(current[0]):
            return
        if self._dirty():
            self.table.selection_set(str(self.selected))
            self.table.focus(str(self.selected))
            self.notice.set("请先保存当前修改。双击原记录可放弃尚未保存的修改。")
            return
        self.selected = int(current[0])
        self.reset_fields()

    def reset_fields(self, event=None):
        if self.selected is None:
            return
        if event is not None and event.num == 1 and self.table.identify_row(event.y) != str(self.selected):
            return
        entry, direction, label, keep, _ = self.entries[self.selected]
        self.remove_button.configure(text="剔除记录" if keep else "恢复计入")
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
            if self.request is None:
                return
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

    def _record(self, index, operation, old):
        self.history.append((self.clip, index, operation, old))

    def _edit(self, i, direction, label, keep):
        old = self.row["edits"].get(i)
        self._record(i, "edit", old)
        # Appearance and inclusion changes must not reset a saved pose. Older
        # reviews used the label "back" itself as the orientation override.
        pose = old[3:] if old else ()
        if old and old[1] == "back" and not pose:
            pose = ("back",)
        self.row["edits"][i] = (direction, label, keep, *pose)

    def _selected_frame(self):
        if self.selected is None:
            self.notice.set("请先选中一条记录，漏计的行人可按帧补录。")
            return None
        frame = self._frame_number()
        if frame is None:
            return None
        if frame != self.entries[self.selected][0][3]:
            self.notice.set("帧号已变更。双击选中记录可回到原帧，或点“按帧补录”添加新记录。")
            return None
        return frame

    def apply(self):
        frame = self._selected_frame()
        if frame is None:
            return
        direction, label = self._choices()
        i = self.selected
        n = i - len(self.row["events"])
        if n < 0:
            self._edit(i, direction, label, True)
        else:
            old = self.row["additions"][n]
            self._record(i, "replace", old)
            replacement = _manual(self.row, frame, direction, label)
            if self.screen_mode and (len(old) > 10 or old[8] == "back"):
                movement, facing, _ = _screen_details(old, label)
                replacement = (*replacement, facing, label, movement, *old[13:])
            self.row["additions"][n] = replacement
        self.refresh(i, f"第 {frame} 帧已保存为“{self.labels[label]}”。")

    def remove(self):
        frame = self._selected_frame()
        if frame is None:
            return
        i = self.selected
        n = i - len(self.row["events"])
        _, direction, label, keep, _ = self.entries[i]
        if n >= 0:
            self._record(i, "remove", self.row["additions"].pop(n))
        else:
            self._edit(i, direction, label, not keep)
        self.refresh(i, f"第 {frame} 帧的记录已{'剔除' if keep else '恢复计入'}。")

    def undo(self):
        if not self.history:
            self.notice.set("没有可撤销的修改。")
            return
        self.clip, i, operation, old = self.history.pop()
        self.video.current(self.clip)
        self.row = self.available[self.clip]
        n = i - len(self.row["events"])
        if operation == "edit":
            if old is None:
                self.row["edits"].pop(i)
            else:
                self.row["edits"][i] = old
        elif operation == "add":
            self.row["additions"].pop(n)
        elif operation == "remove":
            self.row["additions"].insert(n, old)
        else:
            self.row["additions"][n] = old
        self.refresh(i, "已撤销上一步修改。")

    def add(self):
        frame = self._frame_number()
        if frame is not None:
            direction, label = self._choices()
            i = len(self.entries)
            self.row["additions"].append(_manual(self.row, frame, direction, label))
            self._record(i, "add", None)
            hint = "取消筛选可查看。" if self.only_unknown.get() and label != "unknown" else ""
            self.refresh(i, f"已在第 {frame} 帧补录“{self.labels[label]}”。{hint}")

    def save(self):
        if self._dirty():
            self.notice.set("请先保存当前修改，再另存复核表。")
            return
        self.draft = self.save_review(self.win, _snapshot(self.rows), self.draft)


def open_review(parent, results, sources, save_review):
    if not any(not r.get("error") for r in results):
        messagebox.showinfo("没有可复核的录像", "请先完成至少一段视频的分析。", parent=parent)
        return
    window = tk.Toplevel(parent)
    window.transient(parent)
    window.grab_set()
    _Review(window, results, sources, save_review)
    return window
