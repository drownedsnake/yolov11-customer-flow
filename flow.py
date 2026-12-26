"""Per-video inference, counting and atomic Excel output."""

import math
import os
import tempfile
from datetime import timedelta
from pathlib import Path
from time import perf_counter

import cv2
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

from crossing import CrossingCounter
from detector import DEFAULT_MODEL, get_detector
from tracking import PeopleTracker


def draw(frame, line, observations):
    for track_id, box, point in observations:
        x1, y1, x2, y2 = map(round, box)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (76, 222, 165), 2)
        cv2.circle(frame, tuple(map(round, point)), 4, (35, 165, 255), -1)
        cv2.putText(frame, f"#{track_id}", (x1, max(y1-5, 18)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, (40, 160, 80), 2, cv2.LINE_AA)
    a, b = tuple(line[:2]), tuple(line[2:])
    cv2.line(frame, a, b, (30, 30, 30), 5, cv2.LINE_AA)
    cv2.line(frame, a, b, (255, 255, 255), 2, cv2.LINE_AA)


def _check_cancel(stop):
    if stop is not None and stop.is_set():
        raise InterruptedError("已停止检测")


def analyze_video(video, line, weights=None, output=None, device="cpu", confidence=0.25,
                  skip_frames=1, anchor="center", margin=3.0, progress=None, stop=None,
                  start_time=None, video_key=None):
    """A detector is reused per worker. The tracker and counter are always new."""
    _check_cancel(stop)
    if not isinstance(skip_frames, int) or skip_frames < 1 or anchor not in {"center", "foot"}:
        raise ValueError("帧间隔应为正整数，计数位置应为 center 或 foot。")
    if output and Path(output).resolve() == Path(video).resolve():
        raise ValueError("不能覆盖源视频。")
    key = video_key or Path(video).name
    detector = get_detector(weights, device)
    cap = cv2.VideoCapture(str(video))
    started = perf_counter()
    decoded = processed = 0
    events = []
    try:
        if not cap.isOpened():
            raise ValueError(f"打开视频失败：{video}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        total = int(frames) if math.isfinite(frames) and frames > 0 else 0
        fps = fps if math.isfinite(fps) and fps > 0 else 0
        # Limit associations to roughly one second, even when subsampling.
        gap = max(2, round((fps or 30) / skip_frames))
        tracker = PeopleTracker(confidence=confidence, max_age=gap-1)
        counter = CrossingCounter(line, margin=margin, max_gap=gap, confirm_frames=2)
        while True:
            _check_cancel(stop)
            ok, frame = cap.read()
            if not ok:
                break
            decoded += 1
            if (decoded - 1) % skip_frames:
                continue
            if not processed:
                h, w = frame.shape[:2]
                if not all(0 <= x < w and 0 <= y < h for x, y in (line[:2], line[2:])):
                    raise ValueError(f"{key} 计数线超出画面范围（{w} × {h}）。")
            processed += 1
            detections = detector.detect(frame, min(confidence, 0.1))
            observations = []
            for track_id, x1, y1, x2, y2 in tracker.update(detections):
                x = (x1 + x2) / 2
                y = y2 if anchor == "foot" else (y1 + y2) / 2
                direction = counter.update(track_id, x, y, processed)
                if direction:
                    sec = (decoded - 1) / fps if fps else None
                    timestamp = start_time + timedelta(seconds=sec) if start_time and fps else None
                    events.append((key, direction, track_id, decoded, round(sec, 3) if fps else None,
                                   timestamp.isoformat(sep=" ", timespec="milliseconds") if timestamp else None,
                                   round(x, 2), round(y, 2)))
                if progress:
                    observations.append((track_id, (x1, y1, x2, y2), (x, y)))
            if progress:
                draw(frame, line, observations)
                progress(frame, decoded, total, counter.forward, counter.reverse)
        if not decoded:
            raise ValueError(f"视频没有可解码的帧：{video}")
        if total and decoded < total - max(2, total * 0.01):
            raise ValueError(f"{key} 提前结束，只读取 {decoded}/{total} 帧，请检查视频完整性。")
    finally:
        cap.release()

    _check_cancel(stop)
    elapsed = perf_counter() - started
    seconds = decoded / fps if fps else 0
    result = dict(video=key, start_time=start_time.isoformat(sep=" ") if start_time else None,
                  forward=counter.forward, reverse=counter.reverse, total_crossings=len(events),
                  processed_frames=processed, video_seconds=round(seconds, 3),
                  processing_seconds=round(elapsed, 3),
                  realtime_factor=round(elapsed / seconds, 4) if seconds else None,
                  decoded_frames=decoded, model=Path(weights or DEFAULT_MODEL).name, device=device,
                  confidence=confidence, skip_frames=skip_frames, anchor=anchor, margin=margin,
                  line=",".join(map(str, line)), events=events)
    if output:
        write_report([result], output, stop)
    return result


def write_report(results, output, stop=None):
    """Leave any existing report untouched on an error or cancellation."""
    output = Path(output)
    if output.suffix.lower() != ".xlsx":
        raise ValueError("结果文件请使用 .xlsx 后缀。")
    book = Workbook()
    summary = book.active
    summary.title = "客流汇总"
    headers = [key for key in results[0] if key != "events"]
    summary.append(headers)
    if "events" in results[0]:
        events = book.create_sheet("过线明细")
        events.append(["video", "direction", "track_id", "frame", "seconds", "event_time", "x", "y"])
    for row in results:
        summary.append([row[k] for k in headers])
        for event in row.get("events", []):
            events.append(event)
    for sheet in book:
        sheet.freeze_panes = "B2"
        sheet.auto_filter.ref = sheet.dimensions
        for cell in sheet[1]:
            cell.fill = PatternFill("solid", fgColor="174A50")
            cell.font = Font(bold=True, color="FFFFFF")
            width = {"video": 36, "start_time": 26, "event_time": 30, "model": 28, "line": 26}
            sheet.column_dimensions[get_column_letter(cell.column)].width = width.get(cell.value, max(13, len(cell.value)+4))
        for cells in sheet.iter_rows(min_row=2):
            for cell in cells:
                if cell.data_type == "f":  # filenames beginning with '=' are text
                    cell.data_type = "s"
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".xlsx", delete=False) as f:
        temp = Path(f.name)
    try:
        book.save(temp)
        _check_cancel(stop)
        os.replace(temp, output)
    finally:
        temp.unlink(missing_ok=True)
