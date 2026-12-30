"""One post-analysis form for the original batch and reviewed copies."""
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from queue import Empty, Queue
import re
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from batch_flow import retime_results
from reporting import _screen_mode, write_flow_report


@dataclass
class ReportDraft:
    place: str = ""
    date_label: str = ""
    start: str = ""
    back: str = "未设置"
    adjust: bool = False
    path: str = ""

    def next_batch(self):
        # Avoid reusing a previous date, time or destination on a new recording.
        return ReportDraft(place=self.place, adjust=self.adjust, back=self.back)


def first_timestamp(label, value):
    if not value:
        return None
    if re.fullmatch(r"\d{1,2}:\d\d(:\d\d)?", value):
        for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%Y%m%d", "%Y年%m月%d日"):
            try:
                value = datetime.strptime(label, fmt).date().isoformat() + " " + value
                break
            except ValueError:
                pass
        else:
            raise ValueError("报表日期含范围时，首段开始请填写完整日期和时间。")
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            return datetime.strptime(value.replace("/", "-").replace("T", " "), fmt)
        except ValueError:
            pass
    raise ValueError("首段开始请填写有效时间，如 08:30 或 2026-12-25 08:30:00。不连续请留空。")


def validate(draft, screen, protected=None):
    place, dates = draft.place.strip(), draft.date_label.strip()
    if not place:
        raise ValueError("请填写商圈或地点。")
    if not dates:
        raise ValueError("请填写报表日期或日期范围。")
    start = first_timestamp(dates, draft.start.strip())
    if not draft.path.strip():
        raise ValueError("请选择 Excel 保存位置。")
    path = Path(draft.path.strip())
    if not path.is_absolute() or path.is_dir():
        raise ValueError("请指定完整的保存位置和文件名。")
    if not path.suffix:
        path = path.with_suffix(".xlsx")
    if path.suffix.lower() != ".xlsx" or not path.parent.is_dir():
        raise ValueError("请选择已有文件夹，文件名应以 .xlsx 结尾。")
    if protected and path.resolve() == Path(protected).resolve():
        raise ValueError("复核表请另选文件名，以保留原表。")
    direction = None if screen else {"未设置": None, "正向": "forward", "反向": "reverse"}[draft.back]
    return path, start, dict(place=place, date_label=dates, adjust=draft.adjust, back_direction=direction)


class SaveDialog:
    def __init__(self, parent, rows, draft, suggested, on_saved, *, skipped=0, review=False, protected=None):
        self.rows, self.draft, self.suggested = rows, draft, suggested
        self.on_saved, self.protected = on_saved, protected
        self.screen = _screen_mode(rows)
        self.busy = False
        self.queue = Queue()
        self.previous = parent.grab_current()
        win = self.win = tk.Toplevel(parent)
        win.withdraw()
        win.title("另存复核表" if review else "保存客流报表")
        win.transient(parent)
        win.configure(background="#f2f5f9")
        win.protocol("WM_DELETE_WINDOW", self.cancel)
        win.bind("<Escape>", lambda event: self.cancel())
        box = ttk.Frame(win, padding=(20, 16))
        box.pack(fill="both", expand=True)
        box.columnconfigure(1, weight=1)
        bad = sum(bool(row.get("error")) for row in rows)
        kind = "画面人数" if self.screen else "过线计数"
        text = f"{kind}    ·    已完成 {len(rows)-bad} 段"
        if bad:
            text += f"    ·    失败 {bad} 段，原因见异常记录"
        if skipped:
            text += f"    ·    跳过 {skipped} 段"
        ttk.Label(box, text=text, foreground="#076451", wraplength=500).grid(
            row=0, column=0, columnspan=3, sticky="w", pady=(0, 12))
        self.fields = {}
        self.controls = []
        for i, (key, title) in enumerate((("place", "商圈 / 地点 *"), ("date_label", "报表日期 *"),
                                          ("start", "首段开始"), ("back", "背面方向"),
                                          ("path", "保存位置 *")), 1):
            if key == "back" and self.screen:
                continue
            index = 8 if key == "path" else (5 if key == "back" else i)
            ttk.Label(box, text=title).grid(row=index, column=0, sticky="w", padx=(0, 16))
            v = tk.StringVar(win, value=getattr(draft, key))
            self.fields[key] = v
            if key == "back":
                widget = ttk.Combobox(box, textvariable=v, values=("未设置", "正向", "反向"), state="readonly")
            else:
                widget = ttk.Entry(box, textvariable=v, width=32)
            widget.grid(row=index, column=1, columnspan=1 if key == "path" else 2,
                        sticky="ew", pady=4, ipady=3)
            self.controls.append(widget)
        self.path_entry = widget
        note = ("连续录像按实际片长累加，有间断请留空。\n"
                "可填 08:30 或 2026-12-25 08:30:00。")
        if skipped or bad:
            note += "本批有跳过或失败的录像，请核对时间是否连续。"
        ttk.Label(box, text=note, wraplength=495, foreground="#52647a").grid(
            row=4, column=0, columnspan=3, sticky="w", pady=(2, 8))
        self.adjust = tk.BooleanVar(win, value=draft.adjust)
        check = ttk.Checkbutton(box, text="附加旧表修正列", variable=self.adjust)
        check.grid(row=6, column=0, columnspan=3, sticky="w", pady=(7, 1))
        ttk.Label(box, text="保留原始人数，80–120 人按 75% 修正，超过 120 人按 2/3 修正。",
                  foreground="#52647a", wraplength=495).grid(row=7, column=0, columnspan=3,
                                                          sticky="w", pady=(1, 10))
        browse = ttk.Button(box, text="选择位置…", command=self.browse, width=10)
        browse.grid(row=8, column=2, padx=(8, 0))
        self.notice = ttk.Label(box, text="* 必填。汇总和明细将保存在同一份 Excel 中。", foreground="#52647a",
                                wraplength=495)
        self.notice.grid(row=9, column=0, columnspan=3, sticky="w", pady=(7, 14))
        actions = ttk.Frame(box)
        actions.grid(row=10, column=0, columnspan=3, sticky="ew")
        cancel = ttk.Button(actions, text="暂不保存", command=self.cancel)
        cancel.pack(side="left")
        self.save_button = ttk.Button(actions, text="保存 Excel", command=self.save, style="Go.TButton", width=18)
        self.save_button.pack(side="right")
        self.controls.extend((check, browse, cancel, self.save_button))
        win.update_idletasks()
        w = max(540, win.winfo_reqwidth())
        h = win.winfo_reqheight()
        x = max(0, min(win.winfo_screenwidth()-w, parent.winfo_rootx()+(parent.winfo_width()-w)//2))
        y = max(0, min(win.winfo_screenheight()-h-60, parent.winfo_rooty()+(parent.winfo_height()-h)//2))
        win.geometry(f"{w}x{h}+{x}+{y}")
        win.minsize(w, h)
        win.deiconify()
        win.grab_set()
        self.controls[0].focus_set()
        self.path_entry.xview_moveto(1)

    def browse(self):
        current = self.fields["path"].get().strip()
        suggested = Path(current) if current else self.suggested
        dest = filedialog.asksaveasfilename(parent=self.win, title="选择 Excel 保存位置",
                                            initialdir=str(suggested.parent), initialfile=suggested.name,
                                            defaultextension=".xlsx", filetypes=[("Excel", "*.xlsx")],
                                            confirmoverwrite=False)
        if dest:
            self.fields["path"].set(dest)
            self.path_entry.xview_moveto(1)

    def capture(self):
        for key, value in self.fields.items():
            setattr(self.draft, key, value.get().strip())
        self.draft.adjust = self.adjust.get()

    def cancel(self):
        if not self.busy:
            self.capture()
            self.dismiss()

    def dismiss(self):
        self.win.destroy()
        if self.previous is not None and self.previous.winfo_exists():
            self.previous.grab_set()

    def error(self, text):
        self.notice.configure(text=text, foreground="#a33524")
        self.win.update_idletasks()
        if self.win.winfo_reqheight() > self.win.winfo_height():
            self.win.geometry(f"{self.win.winfo_width()}x{self.win.winfo_reqheight()}")

    def save(self):
        if self.busy:
            return
        self.capture()
        try:
            dest, start, options = validate(self.draft, self.screen, self.protected)
            if dest.exists() and not messagebox.askyesno("确认覆盖", f"文件已存在，是否替换？\n{dest}",
                                                         default="no", parent=self.win):
                return
        except (ValueError, OSError, RuntimeError) as exc:
            self.error(str(exc))
            return
        self.fields["path"].set(str(dest))
        self.draft.path = str(dest)
        self.busy = True
        for widget in self.controls:
            widget.state(["disabled"])
        self.notice.configure(text="正在汇总并保存，请稍候…", foreground="#076451")
        self.save_button.configure(text="正在保存…")

        def write():
            try:
                data = retime_results(self.rows, start)
                path = write_flow_report(data, dest, **options)
                self.queue.put((path, None))
            except PermissionError:
                self.queue.put((None, "无法写入。请关闭已打开的 Excel 文件，或更换有写入权限的位置。"))
            except Exception as exc:
                self.queue.put((None, "保存失败，请重试。" + str(exc)))

        threading.Thread(target=write, daemon=True).start()
        self.win.after(80, self.poll)

    def poll(self):
        try:
            path, error = self.queue.get_nowait()
        except Empty:
            self.win.after(80, self.poll)
            return
        self.busy = False
        if error:
            for widget in self.controls:
                widget.state(["!disabled"])
            self.save_button.configure(text="保存 Excel")
            self.error(error)
            return
        self.dismiss()
        self.on_saved(path)
