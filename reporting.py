"""Local event ledger and Excel reports in the 商圈/出入流量 format."""
import csv
import io
import math
import os
import re
import tempfile
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from pathlib import Path
from statistics import median

from openpyxl import Workbook, load_workbook
from openpyxl.cell import WriteOnlyCell
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.utils.datetime import from_excel

LABELS = {"female": "女", "male": "男", "unknown": "未判定"}
SCREEN_LABELS = {"male": "男", "female": "女", "back": "背面", "unknown": "未判定"}
DIRECTIONS = {"forward": "正向", "reverse": "反向"}
MOVEMENT = {**DIRECTIONS, "unknown": "方向未定"}
AXES = {"down": "向下", "up": "向上", "left": "向左", "right": "向右"}
FACING = {"front": "正面", "side": "侧面", "back": "背面", "unknown": "朝向未定"}


def _columns(groups):
    return {(key, gender): text + LABELS[gender] for key, text in groups.items()
            for gender in ("male", "female", "unknown")}


CROSSING_COLUMNS = _columns(DIRECTIONS)
MOVEMENT_COLUMNS = _columns(MOVEMENT)
FACING_COLUMNS = _columns(FACING)
CROSSING_HEADERS = list(CROSSING_COLUMNS.values())
MOVEMENT_HEADERS = [*MOVEMENT_COLUMNS.values(), "正向定义"]
FACING_HEADERS = list(FACING_COLUMNS.values())
DETAIL = ["时间", "总人数", "背面人数", "女性人数", "男性人数"]
SUMMARY = ["序号", "地点", "日期", "时间段", "时间", *DETAIL[1:],
           "单位时间客流量（小时）", "单位时间客流量（分钟）", "单位时间女性客流量（分钟）",
           "未判定人数", "正向", "反向"]
ADJUSTED = ["修正总人数", "修正背面人数", "修正女性人数", "修正男性人数"]
ROLLUP = ["修正每小时客流", "修正每分钟客流", "修正每分钟女性客流"]
LIMIT = 1048576


def _check(stop):
    if stop is not None and stop.is_set():
        raise InterruptedError("已取消出表，原有文件未修改。")


def _label(event):
    labels = SCREEN_LABELS if event[1] == "screen" else LABELS
    return event[8] if len(event) > 8 and event[8] in labels else "unknown"


def _screen_mode(results):
    """A clip appearance and a crossing have incompatible totals and back counts."""
    modes = {r.get("count_mode", "crossing") for r in results if not r.get("error")}
    if len(modes) > 1:
        raise ValueError("画面出现和过线统计的口径不同，请分别出表。")
    if len({bool(r.get("moving_only")) for r in results
            if r.get("count_mode") == "screen" and not r.get("error")}) > 1:
        raise ValueError("移动行人和全部画面人数的口径不同，请分别出表。")
    return "screen" in modes if modes else any(r.get("count_mode") == "screen" for r in results)


def _date(value):
    if isinstance(value, datetime):
        return value
    if value:
        return datetime.fromisoformat(str(value))
    return None


@dataclass
class _Row:
    source: str
    start: datetime | None
    seconds: float
    total: int = 0
    back: int | None = None
    female: int = 0
    male: int = 0
    unknown: int = 0
    forward: int | None = None
    reverse: int | None = None
    breakdown: dict[str, int] = field(default_factory=dict)
    axis: str | None = None
    moving_only: bool = False

    def counts(self):
        return [self.total, self.back, self.female, self.male]

    def adjusted(self):
        # Like finalexceloutput.py, scale each field independently, ties to even.
        factor = 1 if self.total < 80 else (0.75 if self.total <= 120 else 2 / 3)
        return [None if n is None else round(n * factor) for n in self.counts()]


def _stamp(event, start):
    if event[5]:
        return _date(event[5])
    if start and event[4] is not None:
        return start + timedelta(seconds=float(event[4]))
    return None


def _appearance(event):
    """An old primary back/unknown label can have a usable whole-track estimate."""
    if len(event) > 11 and event[11] in LABELS:
        return event[11]
    raw = _label(event)
    return raw if raw in LABELS else "unknown"


def _facing(event):
    if len(event) > 10 and event[10] in FACING:
        return event[10]
    return "back" if _label(event) == "back" else "unknown"


def _events(result):
    """Resolve (direction, appearance, keep[, facing]) without mutating original events."""
    edits = result.get("edits", {})
    screen = result.get("count_mode") == "screen"
    directions = ("screen",) if screen else DIRECTIONS
    labels = SCREEN_LABELS if screen else LABELS
    for i, event in enumerate(result.get("events", [])):
        direction, label, keep, *pose = edits.get(i, (event[1], _appearance(event) if screen else _label(event), True))
        if event[1] not in directions or direction not in directions or label not in labels:
            raise ValueError("统计方式或分类无效。")
        if label == "back":  # legacy review action, only specifies orientation
            label = _appearance(event)
            pose = pose or ["back"]
        if pose:
            if not screen or len(pose) != 1 or pose[0] not in FACING:
                raise ValueError("复核朝向无效。")
            event = (*event[:10], *(None for _ in range(10 - len(event))), pose[0], *event[11:])
        yield event, direction, label, keep, ("剔除" if not keep else "已复核" if i in edits else "自动")
    for event in result.get("additions", []):
        if event[1] not in directions or event[8] not in labels:
            raise ValueError("补录记录的统计方式或分类无效。")
        yield event, event[1], _appearance(event) if screen else _label(event), True, "补录"


def _screen_details(event, label):
    """The label yielded by _events is authoritative, including an explicit abstention."""
    movement = event[12] if len(event) > 12 and event[12] in MOVEMENT else "unknown"
    return movement, _facing(event), label


def _split_video(result, back_direction, stop):
    """Split coverage at local midnight, including dates with no events."""
    screen = result.get("count_mode") == "screen"
    columns = [*MOVEMENT_COLUMNS.values(), *FACING_HEADERS] if screen else CROSSING_HEADERS
    axis = AXES.get(result.get("screen_direction"), "未记录") if screen else None
    start = _date(result.get("start_time"))
    seconds = float(result.get("video_seconds") or 0)
    if seconds < 0 or not math.isfinite(seconds):
        raise ValueError("录像时长无效。")
    rows = {}
    cursor = start
    finish = start + timedelta(seconds=seconds) if start else None
    while True:
        _check(stop)
        until = min(finish, datetime.combine(cursor.date() + timedelta(days=1), time.min,
                                               cursor.tzinfo)) if cursor else None
        segment = (until - cursor).total_seconds() if cursor else seconds
        rows[cursor.date() if cursor else None] = _Row(
            str(result["video"]), cursor, segment, back=0 if screen or back_direction else None,
            forward=None if screen else 0, reverse=None if screen else 0,
            breakdown=dict.fromkeys(columns, 0), axis=axis)
        if not cursor or until >= finish:
            break
        cursor = until
    for i, (event, direction, label, keep, _) in enumerate(_events(result)):
        if i % 512 == 0:
            _check(stop)
        if not keep:
            continue
        stamp = _stamp(event, start)
        key = stamp.date() if start and stamp else next(iter(rows))
        # Rounded timestamps at the last millisecond still belong to this recording.
        row = rows[key] if key in rows else rows[next(reversed(rows))]
        row.total += 1
        setattr(row, label, getattr(row, label) + 1)
        if screen:
            movement, facing, gender = _screen_details(event, label)
            row.back += int(facing == "back")
            row.breakdown[MOVEMENT_COLUMNS[movement, gender]] += 1
            row.breakdown[FACING_COLUMNS[facing, gender]] += 1
        else:
            row.breakdown[CROSSING_COLUMNS[direction, label]] += 1
            setattr(row, direction, getattr(row, direction) + 1)
            if direction == back_direction:
                row.back += 1
    return list(rows.values())


def _sum(values):
    items = list(values)
    return None if None in items else sum(items)


def _breakdown(rows, columns):
    """Keep missing legacy fields blank rather than inferring joint counts from totals."""
    if not columns:
        return []
    axes = {r.axis for r in rows}
    if None in axes and len(axes) > 1:  # A legacy merge may contain both counting modes.
        return [None] * len(columns)
    values = []
    for name in columns:
        if name == "正向定义":
            values.append(next(iter(axes)) if len(axes) == 1 else "多种，见明细")
        else:
            values.append(_sum(r.breakdown.get(name) for r in rows))
    return values


def appearance_rates(male, female, total):
    """Coverage uses all events. Each appearance share uses classified events only."""
    known = male + female
    return (known / total if total and known <= total else None,
            male / known if known else None, female / known if known else None)


def _rates(counts, minutes):
    if not minutes:
        return [None] * 3
    return [round(n / minutes, 2) for n in (60 * counts[0], counts[0], counts[2])]


def _rollup(rows, adjust, elapsed=None):
    duration = elapsed if elapsed is not None else sum(r.seconds for r in rows)
    minutes = duration / 60 if duration and all(r.seconds > 0 for r in rows) else None
    counts = [_sum(column) for column in zip(*(r.counts() for r in rows))]
    values = [minutes, *counts, *_rates(counts, minutes), sum(r.unknown for r in rows),
              _sum(r.forward for r in rows), _sum(r.reverse for r in rows)]
    if adjust:
        adjusted = [_sum(column) for column in zip(*(r.adjusted() for r in rows))]
        values.extend([*adjusted, *_rates(adjusted, minutes)])
    return values


def _clock(t, date_key):
    if not t:
        return ""
    if date_key and t.date() != date_key and t.time() == time.min:
        return "24:00:00"
    return t.strftime("%H:%M:%S")


def _period(rows, legacy):
    times = [r.start for r in rows if r.start]
    if not times:
        return "未设起始时间"
    a = min(times)
    b = max(times) if legacy else max(r.start + timedelta(seconds=r.seconds) for r in rows if r.start)
    return _clock(a, a.date()) + "–" + _clock(b, a.date())


def _sheet_name(book, name):
    name = re.sub(r"[\\/:?*\[\]]", "-", name).strip(" '")[:31] or "分时明细"
    keys = {key.casefold() for key in (*book.sheetnames, "汇总", "视频明细", "过线明细", "出现明细",
                                       "朝向统计", "男女比例", "异常记录", "统计说明")}
    unique = name
    i = 1
    while unique.casefold() in keys:
        i += 1
        unique = name[:31-len(str(i))-1] + "-" + str(i)
    return unique


_EDGE = Side(style="thin", color="DEE7EA")
_BORDER = Border(bottom=_EDGE, left=_EDGE, right=_EDGE)
_STYLES = {role: (Font(name="Microsoft YaHei", size=14 if role == "title" else 10,
                       color=ink, bold=role != "data"), PatternFill("solid", fgColor=paper))
           for role, ink, paper in (("title", "FFFFFF", "132D3D"), ("header", "FFFFFF", "137368"),
                                    ("total", "104C44", "D8F0E9"), ("data", "21394A", "FFFFFF"))}
_CENTER = Alignment(horizontal="center", vertical="center", wrap_text=True)


def _append(ws, values, role="data", formats=None):
    cells = []
    for index, value in enumerate(values):
        if value is not None and not isinstance(value, (int, float, datetime, time, date)):
            value = ILLEGAL_CHARACTERS_RE.sub("", str(value))[:32767]
        cell = WriteOnlyCell(ws, value=value)
        if isinstance(value, str):
            cell.data_type = "s"  # File paths and labels can begin with '='.
        cell.font, cell.fill = _STYLES[role]
        cell.alignment, cell.border = _CENTER, _BORDER
        if formats and index in formats:
            cell.number_format = formats[index]
        cells.append(cell)
    ws.append(cells)


def _sheet(book, name, title, headers, widths=(), hidden=()):
    ws = book.create_sheet(name)
    ws.freeze_panes = "B3"
    ws.sheet_view.showGridLines = False
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_setup.orientation = "landscape"
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0
    ws.print_title_rows = "1:2"
    ws.row_dimensions[1].height = 32
    ws.row_dimensions[2].height = 35
    for i in range(len(headers)):
        width = widths[i] if i < len(widths) else 16
        ws.column_dimensions[get_column_letter(i+1)].width = width
        if headers[i] in hidden:
            ws.column_dimensions[get_column_letter(i+1)].hidden = True
    ws.merged_cells.add(f"A1:{get_column_letter(len(headers))}1")
    _append(ws, [title], "title")
    _append(ws, headers, "header")
    return ws


def _summary(book, groups, place, date_label, adjust, by_video, stop, screen, moving=False):
    legacy = by_video is None
    extra = ADJUSTED + ROLLUP if adjust else []
    screen_title = ("移动行人数汇总" if moving else "画面出现人数汇总") + " · 男、女和未判定均含背面"
    title = " ".join(x for x in (place, date_label, screen_title if screen or moving else "出入流量数据汇总") if x)
    hidden = ("正向", "反向") if screen else ()
    all_rows = [row for _, rows in groups for row in rows]
    directions = MOVEMENT_HEADERS if screen else CROSSING_HEADERS
    facing = FACING_HEADERS if screen else []
    if legacy:
        directions = (MOVEMENT_HEADERS if any(r.axis for r in all_rows)
                      else CROSSING_HEADERS if any(r.breakdown for r in all_rows) else [])
        facing = FACING_HEADERS if any(FACING_HEADERS[0] in r.breakdown for r in all_rows) else []
    headers = [*SUMMARY, *extra, "明细表", *directions]
    summary = _sheet(book, "汇总", title, headers,
                     [8, 22, 22, 26, 13, 12, 13, 13, 13, 21, 21, 25, 14, 12, 12] + [18]*len(extra) + [28], hidden)
    for index, (name, rows) in enumerate(groups, start=1):
        _check(stop)
        detail_name = _sheet_name(book, name)
        columns = DETAIL + ["未判定人数", "正向", "反向", "时长（秒）", "来源"]
        # Keep orientation data available to the old-table importer without widening the visible sheet.
        columns += (ADJUSTED if adjust else []) + directions + facing + (["仅计移动行人"] if moving else [])
        kind = "画面出现人数明细 · 背面人数已计入各类" if screen else "人流数据明细"
        if moving:
            kind = "移动行人数明细 · 背面人数已计入各类"
        ws = _sheet(book, detail_name, f"{place} {name} {kind}", columns,
                    [27, 13, 13, 13, 13, 14, 11, 11, 16, 42], (*hidden, *facing))
        stats = _rollup(rows, adjust)
        splits = _breakdown(rows, directions)
        _append(summary, [index, place, name, _period(rows, legacy), *stats, detail_name, *splits],
                formats={4: "0.0000"})
        for row in rows:
            stamp = row.start.isoformat(sep=" ", timespec="milliseconds") if row.start else None
            if legacy and row.start and row.start.year <= 1900:
                stamp = row.start.time().isoformat(timespec="milliseconds")
            _append(ws, [stamp, *row.counts(), row.unknown, row.forward, row.reverse, row.seconds or None,
                         row.source, *(row.adjusted() if adjust else []), *_breakdown([row], directions + facing),
                         *(["是"] if moving else [])])
        _append(ws, ["合计", *stats[1:5], *stats[8:11], stats[0] * 60 if stats[0] else None, "",
                     *(stats[11:15] if adjust else []), *splits, *_breakdown(rows, facing)], "total")
        ws.auto_filter.ref = f"A2:{get_column_letter(len(columns))}{len(rows)+2}"
    if all_rows:
        _append(summary, ["合计", None, None, None, *_rollup(all_rows, adjust), None, *_breakdown(all_rows, directions)],
                "total", formats={4: "0.0000"})
    else:
        _append(summary, ["无有效数据，详见异常记录"], "total")
    if facing and all_rows:
        ws = _sheet(book, "朝向统计", "身体朝向与外观估计 · 各分组分别统计，同一轨迹只计一次",
                    ["分组", "日期或来源", "总人数", *facing], [13, 44, 12])
        for name, rows in groups:
            _append(ws, ["按日", name, sum(r.total for r in rows), *_breakdown(rows, facing)])
        _append(ws, ["合计", None, sum(r.total for r in all_rows), *_breakdown(all_rows, facing)], "total")
        if legacy:
            return
        for rows in by_video:
            _check(stop)
            if rows:
                _append(ws, ["按视频", rows[0].source, sum(r.total for r in rows), *_breakdown(rows, facing)])


def _appearance_sheet(book, groups, screen, legacy):
    rows = [row for _, group in groups for row in group]
    ws = _sheet(book, "男女比例", "男女占比按已判定计算   ·   判定覆盖率按总数计算",
                ["分组", "总数", "男", "女", "未判定", "已判定", "判定覆盖率", "男占比", "女占比"],
                [18, 12, 12, 12, 12, 12, 18, 14, 14])

    def append(group, total, male, female, unknown, role="data"):
        rates = appearance_rates(male, female, total)
        _append(ws, [group, total, male, female, unknown, male + female,
                     *("—" if rate is None else rate for rate in rates)], role,
                formats={6: "0.0%", 7: "0.0%", 8: "0.0%"})

    append("总体", sum(r.total for r in rows), sum(r.male for r in rows),
           sum(r.female for r in rows), sum(r.unknown for r in rows), "total")
    if not screen and not (legacy and rows):
        return
    # Merged workbooks may have incomplete or contradictory orientation columns.
    splits = _breakdown(rows, FACING_HEADERS)
    if None in splits or any(sum(splits[j::3]) != sum(getattr(r, k) for r in rows)
                             for j, k in enumerate(("male", "female", "unknown"))):
        return
    for i, caption in enumerate(FACING.values()):
        counts = splits[3*i:3*i+3]
        append(caption, sum(counts), *counts)


def _video_sheets(book, results, by_video, back_direction, stop, screen, moving=False):
    headers = ["视频", "状态", "开始时间", "录像秒数", "处理秒数", "解码帧", "分析帧", "总人数", "背面人数",
               "女性人数", "男性人数", "未判定人数"]
    widths = [44, 12, 27, 14, 14, 12, 12, 13, 13, 13, 13, 14]
    if screen:
        headers += ["行人模型", "分类模型", "朝向模型", "有效区域", "排除区域", "检测阈值", "分类阈值",
                    "帧间隔", "设备", "原始轨迹数"]
        widths += [28, 28, 28, 36, 36]
        keys = ["model", "attribute_model", "orientation_model", "roi", "exclude_roi", "confidence",
                "attribute_threshold", "skip_frames", "device"]
    else:
        headers += ["正向", "反向", "行人模型", "分类模型", "计数线", "有效区域",
                    "位置", "缓冲像素", "阈值", "帧间隔", "设备", "原始过线人次"]
        widths += [11, 11, 28, 28, 36, 36]
        keys = ["model", "attribute_model", "line", "roi", "anchor", "margin", "confidence", "skip_frames", "device"]
    directions = MOVEMENT_HEADERS if screen else CROSSING_HEADERS
    headers += directions
    title = "视频处理清单 · 失败文件不计入汇总" + (" · 背面人数已计入各类" if screen else "")
    if moving:
        title += " · 只计移动行人"
        headers += ["跨段去重数", "跨段去重模式"]
    ws = _sheet(book, "视频明细", title, headers, widths)
    for result, rows in zip(results, by_video):
        _check(stop)
        if not rows:
            _append(ws, [result["video"], "失败"])
            continue
        stats = _rollup(rows, False)
        split = stats[8:9] if screen else stats[8:11]
        _append(ws, [result["video"], "完成", result.get("start_time"), result.get("video_seconds"),
                     result.get("processing_seconds"), result.get("decoded_frames"), result.get("processed_frames"),
                     *stats[1:5], *split, *(result.get(k) for k in keys),
                     len(result.get("events", [])) + result.get("stitched_count", 0),
                     *_breakdown(rows, directions),
                     *([result.get("stitched_count", 0), {"auto": "自动判断", "continuous": "已确认连续"}.get(
                         result.get("stitch_mode"), "逐段统计")] if moving else [])])
    ws.auto_filter.ref = f"A2:{get_column_letter(len(headers))}{len(results)+2}"
    extended = screen and any(
        r.get("screen_direction") or any(len(e) > 10 for e in r.get("events", []))
        or any(len(e) > 10 for e in r.get("additions", []))
        or any(len(edit) > 3 for edit in r.get("edits", {}).values())
        for r in results if not r.get("error"))
    if screen:
        prefix, title = "出现明细", "画面出现记录 · 同一视频内每条稳定行人轨迹计一次"
        if moving:
            title = "移动行人记录 · 同一视频内每条确认移动的行人轨迹计一次"
        labels = SCREEN_LABELS
        headers = ["视频", "计入", "统计方式", "轨迹编号", "代表帧号", "片内秒数", "代表帧时间", "横坐标", "纵坐标",
                   "外观分类", "模型分数", "背面标记", "复核状态", "原始分类"]
        if extended:
            headers += ["行进方向", "身体朝向", "细分外观估计"]
    else:
        prefix, title = "过线明细", "过线事件 · 同一人再次过线可再次计数"
        labels = LABELS
        headers = ["视频", "计入", "方向", "轨迹编号", "帧号", "片内秒数", "过线时间", "横坐标", "纵坐标",
                   "外观分类", "模型分数", "背面映射", "复核状态", "原始方向", "原始分类"]
    count = 0
    per_sheet = LIMIT - 2
    for result in results:
        if result.get("error"):
            continue
        start = _date(result.get("start_time"))
        for event, direction, label, keep, status in _events(result):
            if count % 256 == 0:
                _check(stop)
            if count % per_sheet == 0:
                name = prefix + (f"-{count // per_sheet + 1}" if count else "")
                ws = _sheet(book, name, title, headers,
                            [42, 10, 10, 12, 12, 14, 26, 12, 12, 12, 13, 12, 13, 13, 13])
            stamp = _stamp(event, start)
            raw = status != "补录"
            details = []
            if screen:
                movement, facing, gender = _screen_details(event, label)
                kind, back, original = "移动行人" if moving else "画面出现", int(facing == "back"), []
                if extended:
                    details = [MOVEMENT[movement], FACING[facing], LABELS[gender]]
            else:
                kind = DIRECTIONS[direction]
                back = int(direction == back_direction) if back_direction else None
                original = [DIRECTIONS[event[1]] if raw else None]
            _append(ws, [event[0], "是" if keep else "否", kind, event[2], event[3], event[4],
                         stamp.isoformat(sep=" ", timespec="milliseconds") if stamp else None, event[6], event[7],
                         labels[label], float(event[9]) if len(event) > 9 and event[9] is not None else None,
                         back, status, *original, labels[_label(event)] if raw else None, *details],
                    formats={10: "0.000"})
            count += 1
            ws.auto_filter.ref = f"A2:{get_column_letter(len(headers))}{(count - 1) % per_sheet + 3}"
    if not count:
        _sheet(book, prefix, "本批次无有效出现记录" if screen else "本批次无有效过线事件", headers)


def _notes(book, errors, adjust, back_direction, legacy, screen, moving=False):
    if errors:
        ws = _sheet(book, "异常记录", "以下输入未纳入统计", ["来源", "原因"], [44, 100])
        for row in errors:
            _append(ws, row)
    ws = _sheet(book, "统计说明", "计算口径", ["项目", "说明"], [20, 110])
    _append(ws, ["时间", "汇总的时间列为分钟。流量按总人次除以有效时长计算，合计采用总时长加权。"])
    _append(ws, ["男女比例", "男占比、女占比只以已判定总数为分母。判定覆盖率 = 已判定 ÷ 总数。分母为零时显示 —。"])
    _append(ws, ["比例口径", "采用有效记录的原始计数，未判定不分摊，背面不重复相加。历史修正系数不影响比例。"])
    if moving:
        if not legacy:
            _append(ws, ["跨段去重", "同机位连续切片中接上的轨迹只计一次，保留首次计入的录像与时间，按合并后的净位移分方向。视频明细列出各段扣除的重复数。"])
        _append(ws, ["总人数", "只计移动行人。以首次确认移动的画面为代表帧。单段内同一轨迹停下或折返仍只计一次。总人数等于男、女和未判定之和。"])
    if legacy:
        _append(ws, ["旧表时长", "优先使用时长（秒）列。缺失时按相邻时间的正间隔中位数估算末行，单行默认 5 分钟。"])
        _append(ws, ["旧表口径", "保留原表背面人数。画面旧表按完整的方向或朝向细分汇总男、女和未判定。若背面单列且没有可靠细分，背面人数并入未判定。"])
        _append(ws, ["方向与朝向", "沿用原表细分列。缺少细分数据或同时包含过线和画面统计时，相关合计留空。"])
    elif screen:
        if not moving:
            _append(ws, ["总人数", "单段录像中每条稳定轨迹计一次，无需跨线。总人数等于男、女和未判定之和。"])
        _append(ws, ["背面人数", "背面是身体朝向，已包含在男、女或未判定中。外观证据不足的背面轨迹归入未判定。"])
        _append(ws, ["行进方向", "正向定义指画面中的移动方向，反向与其相反。按轨迹净位移判断，无需过线。无法判断或人工补录计入方向未定。"])
        _append(ws, ["身体朝向", "朝向统计按身体相对镜头的朝向分正面、侧面、背面、朝向未定。按日与按视频是同一批记录的两种分组。"])
        _append(ws, ["细分外观估计", "行进方向和身体朝向分别细分为男、女、未判定，包含背面的外观估计。每套细分之和都等于总人数，不能再加背面人数。"])
        _append(ws, ["外观分类", "按多帧外观估计男、女，无法确定的保留为未判定。识别结果受遮挡、距离和衣着影响。"])
        _append(ws, ["轨迹", "各段单独跟踪。离开后重新进入、遮挡导致换号、相邻录像未能接续，均有可能重复计数。"])
        _append(ws, ["范围", "默认统计整幅画面。设置有效区域后只统计区域内行人，排除区域内的目标不计入。"])
        _append(ws, ["时间段", "按录像实际片长累计。按代表帧时间归入当天，未设置起始时间时只保留片内秒数。"])
        _append(ws, ["复核", "修正外观分类时保留身体朝向。出现明细保留原始分类和模型分数。剔除项不参与汇总，人工补录单独标记。"])
        _append(ws, ["模型分数", "该分数对应原始分类。原始分类为背面时，分数表示背面朝向的置信度。"])
    else:
        _append(ws, ["总人数", "统计过线人次，不跨视频识别个人。正向与反向合计等于总人数。"])
        _append(ws, ["方向细分", "正向、反向分别统计男、女、未判定，按复核后的有效过线记录计算，含补录。"])
        _append(ws, ["背面人数", f"按人工指定的{DIRECTIONS[back_direction]}过线人次估算，可与男女列重叠。"
                    if back_direction else "未指定背面方向，此列留空。无法仅凭正反方向判断人体朝向。"])
        _append(ws, ["外观分类", "女、男为画面外观估计，低质量或低置信度保留为未判定，三列合计等于总人数。"])
        _append(ws, ["时间段", "按录像实际片长累计。未设置起始时间时保留片内秒数。跨日按午夜拆分。未知片长时流量留空。"])
        _append(ws, ["复核", "剔除不计入汇总。人工改动保留原始方向和分类。模型分数只属于原始分类。"])
    if adjust:
        _append(ws, ["历史修正", "原始列不变。每条明细按总人数判断，低于 80 不变，80–120 乘 3/4，超过 120 乘 2/3。"])
        _append(ws, ["取整", "四列独立取整，恰好半数时取偶数，类别之和可能与修正总人数不同。修正数仅供历史对照。"])


def _save(groups, results, by_video, output, place, date_label, adjust, back_direction, errors, stop):
    _check(stop)
    screen = _screen_mode(results) if results is not None else False
    if results is None:
        scopes = {row.moving_only for _, rows in groups for row in rows}
        if len(scopes) > 1:
            raise ValueError("移动行人和其他统计口径不能合并，请分别出表。")
        moving = True in scopes
    else:
        moving = screen and any(r.get("moving_only") and not r.get("error") for r in results)
    path = Path(output)
    if path.suffix.lower() != ".xlsx":
        raise ValueError("请保存为 .xlsx 工作簿。")
    path.parent.mkdir(exist_ok=True, parents=True)
    book = Workbook(write_only=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".xlsx", delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        _summary(book, groups, place, date_label, adjust, by_video, stop, screen, moving)
        if results is not None:
            _video_sheets(book, results, by_video, back_direction, stop, screen, moving)
        _appearance_sheet(book, groups, screen, results is None)
        _notes(book, errors, adjust, back_direction, results is None, screen, moving)
        book.save(temp)
        _check(stop)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
        for ws in book.worksheets:
            if not ws.closed:
                ws.close()
                if ws._writer and os.path.exists(ws._writer.out):
                    ws._writer.cleanup()
    return path


def write_flow_report(results, output, place="", date_label="", adjust=False, back_direction=None, stop=None):
    """Write a per-day ledger. Counts are always rebuilt from the actual event list."""
    if back_direction not in (None, "forward", "reverse"):
        raise ValueError("背面映射应为正向、反向或未指定。")
    results = list(results)
    if not results:
        raise ValueError("没有可导出的视频。")
    by_video, groups, errors = [], defaultdict(list), []
    for result in results:
        _check(stop)
        if result.get("error"):
            errors.append((result["video"], result["error"]))
            by_video.append([])
            continue
        rows = _split_video(result, back_direction, stop)
        by_video.append(rows)
        for row in rows:
            name = row.start.date().isoformat() if row.start else "未设起始时间"
            groups[name].append(row)
    ordered = [(name, sorted(rows, key=lambda r: r.start or datetime.min))
               for name, rows in sorted(groups.items())]
    return _save(ordered, results, by_video, output, place, date_label, adjust, back_direction, errors, stop)


def _tables(path):
    """Read old headered or positional sheets. Never evaluate macros or formulas."""
    ext = path.suffix.casefold()
    if ext == ".csv":
        raw = path.read_bytes()
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw.decode("gb18030")
        yield path.stem, list(csv.reader(io.StringIO(text)))
    elif ext == ".xlsx":
        book = load_workbook(path, read_only=True, data_only=True, keep_links=False)
        try:
            for ws in book:
                if ws.title in {"视频明细", "朝向统计", "男女比例", "统计说明", "异常记录"} or ws.title.startswith(("过线明细", "出现明细")):
                    continue
                yield ws.title, list(ws.values)
        finally:
            book.close()
    elif ext == ".xls":
        import xlrd
        book = xlrd.open_workbook(str(path), on_demand=True)
        try:
            for ws in book.sheets():
                yield ws.name, [[xlrd.xldate_as_datetime(c.value, book.datemode)
                                 if c.ctype == xlrd.XL_CELL_DATE else c.value for c in ws.row(i)]
                                for i in range(ws.nrows)]
        finally:
            book.release_resources()
    else:
        raise ValueError("仅支持 .xlsx、.xls 和 .csv 文件。")


def _filename_date(name):
    match = re.search(r"(?<!\d)(?:(\d{4})[年._-])?(\d{1,2})[月._-](\d{1,2})日?(?!\d)", name)
    if match:
        year, month, day = match.groups()
        if year:
            try:
                return date(int(year), int(month), int(day)).isoformat()
            except ValueError:
                return name
        return match[0]
    return name


def _as_datetime(value):
    if isinstance(value, (float, int)):
        value = from_excel(value)
    if isinstance(value, datetime):
        return value
    if isinstance(value, date):
        return datetime.combine(value, time.min)
    text = str(value).strip().replace("/", "-").replace("年", "-").replace("月", "-").replace("日", "")
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        pass
    for pattern in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%H:%M:%S.%f", "%H:%M:%S", "%H:%M"):
        try:
            return datetime.strptime(text, pattern)
        except ValueError:
            pass
    return None


def _number(value, fallback=0):
    if value is None or not str(value).strip():
        return fallback
    try:
        n = float(str(value).replace(",", "").strip())
    except (TypeError, ValueError):
        return fallback
    return max(0, int(n)) if math.isfinite(n) else fallback


def _legacy_appearance(total, back, female, male, unknown, breakdown):
    """Old screen workbooks used disjoint back counts but inclusive movement/pose cells."""
    for columns in (MOVEMENT_COLUMNS, FACING_COLUMNS):
        if not all(name in breakdown for name in columns.values()):
            continue
        counts = dict.fromkeys(LABELS, 0)
        for (_, attr), name in columns.items():
            counts[attr] += breakdown[name]
        if sum(counts.values()) == total:
            return counts["female"], counts["male"], counts["unknown"]
    if back and female + male + unknown + back == total:
        unknown += back
    return female, male, unknown


def _legacy_rows(table, source):
    if not table:
        return []
    header = {}
    first = 0
    for i, cells in enumerate(table):
        labels = [str(x).strip() for x in cells]
        if {"时间", "总人数"}.issubset(labels):
            if "时间段" in labels and "地点" in labels:
                return []  # Never consume totals from an already merged book.
            if not set(DETAIL).issubset(labels):
                raise ValueError("明细表缺少总人数、背面人数、女性人数或男性人数。")
            first, header = i + 1, {label: labels.index(label) for label in labels}
            break
    parsed = []
    for cells in table[first:]:
        if header:
            mapping = header
        else:
            offset = 1 if len(cells) >= 6 else 0
            if len(cells) < 5:
                continue
            mapping = {label: offset + i for i, label in enumerate(DETAIL)}

        def field(label):
            idx = mapping.get(label, len(cells))
            return cells[idx] if idx < len(cells) else None

        value = field("时间")
        if "合计" in str(value) or value == "时间":
            continue
        stamp = _as_datetime(value)
        if stamp is None and not ("时长（秒）" in header and value in ("", None)):
            continue
        total = _number(field("总人数"), None)
        if total is None:
            continue
        female, male = _number(field("女性人数")), _number(field("男性人数"))
        duration = float(field("时长（秒）") or 0)
        if not math.isfinite(duration) or duration < 0:
            raise ValueError("明细中存在无效片长。")
        breakdown = {name: n for name in [*MOVEMENT_COLUMNS.values(), *FACING_HEADERS]
                     if (n := _number(field(name), None)) is not None}
        back = _number(field("背面人数"), None)
        unknown = _number(field("未判定人数"), max(0, total - female - male))
        female, male, unknown = _legacy_appearance(total, back, female, male, unknown, breakdown)
        parsed.append(_Row(source, stamp, duration, total, back, female, male, unknown,
                            _number(field("正向"), None), _number(field("反向"), None),
                            breakdown, field("正向定义"), field("仅计移动行人") == "是"))
    parsed.sort(key=lambda r: r.start or datetime.min)
    if "时长（秒）" not in header:
        gaps = [(right.start - left.start).total_seconds() for left, right in zip(parsed, parsed[1:])]
        last = median(gaps) if gaps else 300
        for row, seconds in zip(parsed, gaps + [last if last > 0 else 300]):
            row.seconds = seconds
    return parsed


def merge_legacy(files, output, place="", date_label="", adjust=False, stop=None):
    """Build a new workbook. Keep old rows and add optional historic adjusted counts."""
    files = list(dict.fromkeys(Path(p).resolve() for p in files))
    if Path(output).resolve() in files:
        raise ValueError("请另存为新文件，不能覆盖原表。")
    if Path(output).exists():
        raise FileExistsError("输出文件已存在，请另选名称。")
    groups, errors = [], []
    for path in files:
        _check(stop)
        before = len(groups)
        try:
            for name, table in _tables(path):
                _check(stop)
                source = f"{path.name} · {name}"
                try:
                    rows = _legacy_rows(table, source)
                except (TypeError, ValueError, OverflowError) as exc:
                    errors.append((source, str(exc)))
                    continue
                if not rows:
                    continue
                title = _filename_date(path.stem)
                if _filename_date(name) != name or re.fullmatch(r"\d{4}-\d\d-\d\d", name):
                    title = _filename_date(name)
                elif rows[0].start and rows[0].start.year > 1900 and title == path.stem:
                    title = rows[0].start.date().isoformat()
                groups.append((title, rows))
            if len(groups) == before:
                errors.append((path.name, "未识别有效明细，已跳过。"))
        except InterruptedError:
            raise
        except Exception as exc:
            errors.append((path.name, str(exc)))
    if not groups:
        raise ValueError("没有识别到可合并的人流明细。\n" + "\n".join(f"{n}：{e}" for n, e in errors[:5]))
    _save(groups, None, None, output, place, date_label, adjust, None, errors, stop)
    return {"success_count": len(groups), "error_count": len(errors), "errors": errors, "output_path": str(output)}
