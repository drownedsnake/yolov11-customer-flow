"""Bounded desktop video queue. One detector per worker, independent per-clip state."""

import math
import multiprocessing as mp
import os
import re
from collections import deque
from datetime import datetime, timedelta
from multiprocessing.connection import wait
from pathlib import Path
from time import monotonic

import cv2
import numpy as np

from crossing import validate_gate
from flow import analyze_video, _check_cancel
from presence import SCREEN_DIRECTIONS, empty_breakdown, empty_motion, snapshot, validate_regions


EXTENSIONS = {".mp4", ".avi", ".m4v", ".mov", ".mkv", ".wmv", ".webm", ".mpg", ".mpeg", ".ts"}


def list_videos(folder, recursive=True):
    root = Path(folder)
    if not root.is_dir():
        raise ValueError(f"找不到录像文件夹：{folder}")

    def natural(p):
        relative = p.relative_to(root).as_posix()
        return tuple(int(t) if t.isdecimal() else t.casefold() for t in re.split(r"(\d+)", relative)), relative

    entries = root.rglob("*") if recursive else root.iterdir()
    return sorted((p for p in entries if p.suffix.lower() in EXTENSIONS and p.is_file()), key=natural)


def worker_count(num_videos, workers=0, device="cpu"):
    if not isinstance(workers, int) or workers < 0:
        raise ValueError("进程数须为非负整数，0 代表自动。")
    cores = os.cpu_count() or 1
    automatic = 1 if device == "cuda" else max(1, min(4, cores // 4))
    return min(num_videos, workers or automatic, cores, 16)


def _error(key, reason, count_mode, screen_direction):
    return dict(video=key, error=reason, events=[], start_time=None, video_seconds=None,
                breakdown=empty_breakdown(count_mode), motion=empty_motion() if count_mode == "screen" else {},
                screen_direction=screen_direction, count_mode=count_mode, total_people=0, back=0, forward=0, reverse=0, total_crossings=0, male=0, female=0, unknown=0,
                processed_frames=0, decoded_frames=0, processing_seconds=0, realtime_factor=None,
                width=0, height=0, roi="", line="", model="", attribute_model="")


def _execute(job, signal, emit):
    index, path, key, options = job
    try:
        return analyze_video(path, video_key=key, stop=signal, activity=emit, **options)
    except InterruptedError:
        raise
    except Exception as exc:
        return _error(key, str(exc) or type(exc).__name__, options["count_mode"], options["screen_direction"])


def _worker(channel, signal, threads, preview):
    # These settings are local to the spawned process.
    os.environ["FLOW26_THREADS"] = str(threads)
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["OPENCV_FFMPEG_THREADS"] = "1"
    cv2.setNumThreads(1)

    def update(info):
        ok, jpeg = cv2.imencode(".jpg", info["preview"], [cv2.IMWRITE_JPEG_QUALITY, 82])
        info["preview"] = jpeg.tobytes() if ok else None
        channel.send(("progress", info))

    try:
        while not signal.is_set():
            task = channel.recv()
            if task is None:
                return
            row = _execute(task, signal, update if preview else None)
            channel.send(("result", row))
    except (EOFError, BrokenPipeError, InterruptedError):
        return
    finally:
        channel.close()


def _parallel(jobs, count, notify, stop, preview):
    ctx = mp.get_context("spawn")
    signal = ctx.Event()
    threads = max(1, min(4, (os.cpu_count() or 1) // count))
    waiting = deque(jobs)
    active = {}
    children = []

    def assign(channel):
        job = waiting.popleft() if waiting else None
        if job is None:
            try:
                channel.send(None)
            except OSError:
                pass
            active.pop(channel, None)
            channel.close()
            return
        active[channel] = job
        try:
            channel.send(job)
        except OSError:
            active.pop(channel, None)
            channel.close()
            waiting.appendleft(job)
            return
        notify(job, "running", {})

    def launch():
        parent, child = ctx.Pipe()
        process = ctx.Process(target=_worker, args=(child, signal, threads, preview))
        process.start()
        child.close()
        children.append((process, parent))
        assign(parent)

    try:
        for _ in range(count):
            _check_cancel(stop)
            launch()
        while active or waiting:
            _check_cancel(stop)
            if not active:
                launch()
                if not active:
                    raise RuntimeError("无法启动批量分析进程。")
            for channel in wait(active, timeout=0.12):
                _check_cancel(stop)
                job = active[channel]
                try:
                    kind, data = channel.recv()
                except (EOFError, OSError):
                    del active[channel]
                    channel.close()
                    notify(job, "result", _error(job[2], "子进程提前退出，请检查视频或降低进程数。",
                                                 job[3]["count_mode"], job[3]["screen_direction"]))
                    continue
                if kind == "progress":
                    if data["preview"] is not None:
                        data["preview"] = cv2.imdecode(np.frombuffer(data["preview"], dtype=np.uint8), cv2.IMREAD_COLOR)
                    notify(job, "running", data)
                else:
                    notify(job, "result", data)
                    _check_cancel(stop)
                    assign(channel)
    finally:
        signal.set()
        for process, channel in children:
            channel.close()
        deadline = monotonic() + 1.5
        for process, _ in children:
            process.join(timeout=max(0, deadline-monotonic()))
            if process.is_alive():
                process.terminate()
                process.join(timeout=2)
            if process.is_alive():
                process.kill()
                process.join()
            process.close()


def _plus_seconds(start, value, *, duration=False):
    if start is None or value is None:
        return None
    try:
        seconds = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(seconds) or seconds < 0 or (duration and not seconds):
        return None
    try:
        return start + timedelta(seconds=seconds)
    except OverflowError as exc:
        raise ValueError("录像时间超出可用范围，请检查首段开始时间和片长。") from exc


def _timeline(rows, current):
    """Apply the clock to fresh working rows, never carrying time across a gap."""
    for row in rows:
        if row.get("error"):
            current = None
        end = _plus_seconds(current, row.get("video_seconds"), duration=True)
        row["start_time"] = current.isoformat(sep=" ") if current else None
        row["end_time"] = end.isoformat(sep=" ") if end else None
        for field in ("events", "additions"):
            for i, event in enumerate(row.get(field, ())):
                instant = _plus_seconds(current, event[4])
                stamp = instant.isoformat(sep=" ", timespec="milliseconds") if instant else None
                if event[5] != stamp or not isinstance(event, tuple):
                    row[field][i] = (*event[:5], stamp, *event[6:])
        current = end


def retime_results(rows, start_time):
    """Rebuild an export timeline from clip-relative offsets; None clears all clocks.

    Events and manual additions share the same tuple format. Edits reference
    event indices, so their order and the original relative offsets must stay
    intact even when a different date splits an export across midnight.
    """
    if start_time is not None and not isinstance(start_time, datetime):
        raise ValueError("起始时间应为日期时间。")
    results = []
    for source in rows:
        row = dict(source)
        for field in ("events", "additions"):
            if field in source:
                row[field] = list(source[field] or ())
        for field in ("breakdown", "motion"):
            if field in source:
                row[field] = snapshot(source[field])
        if "edits" in source:
            row["edits"] = dict(source["edits"] or {})
        results.append(row)
    _timeline(results, start_time)
    return results


def run_batch(videos, line=None, *, reference_size=None, roi=None, root=None, workers=0,
              progress=None, stop=None, start_time=None, attribute_model=None,
              classify=True, overrides=None, count_mode="crossing", exclude_roi=None, screen_direction="down",
              stitch_mode="auto", stitch_breaks=(), **options):
    """Read clips concurrently, preserve supplied ordering and isolate damaged files.

    Gate coordinates are in reference_size (width, height) pixels. Overrides
    use each file's path and can provide line, roi, exclude_roi, and reference_size.
    """
    _check_cancel(stop)
    if count_mode not in ("screen", "crossing"):
        raise ValueError("计数模式无效。")
    if count_mode == "screen" and screen_direction not in SCREEN_DIRECTIONS:
        raise ValueError("画面正向应为上、下、左或右。")
    if count_mode == "crossing":
        screen_direction = None
    files = [Path(path) for path in videos]
    if not files:
        raise ValueError("未选择视频。")
    if start_time is not None and not isinstance(start_time, datetime):
        raise ValueError("起始时间应为日期时间。")
    if stitch_mode not in ("off", "auto", "continuous"):
        raise ValueError("跨段去重模式无效。")
    stitch = (count_mode == "screen" and options.get("moving_only")
              and stitch_mode != "off" and len(files) > 1)
    if stitch:
        options["collect_edges"] = True
    pool_size = worker_count(len(files), workers, options.get("device", "cpu"))
    options.setdefault("rearm_seconds", .8)
    options.setdefault("anchor", "foot")
    if root is not None:
        root = Path(root).absolute()
    else:
        try:
            root = Path(os.path.commonpath([path.absolute().parent for path in files]))
        except ValueError:  # Separate drives.
            root = None
    jobs = []
    known = set()
    overrides = overrides or {}
    for index, path in enumerate(files):
        _check_cancel(stop)
        absolute = path.absolute()
        if absolute in known:
            raise ValueError(f"同一视频被重复选择：{path}")
        known.add(absolute)
        key = absolute.relative_to(root).as_posix() if root and absolute.is_relative_to(root) else absolute.as_posix()
        setting = overrides.get(str(path), overrides.get(str(absolute), {}))
        if count_mode == "screen":
            gate = ()
            region, omit = validate_regions(setting.get("roi", roi), setting.get("exclude_roi", exclude_roi))
        else:
            gate, region = validate_gate(setting.get("line", line), setting.get("roi", roi))
            omit = ()
        size = setting.get("reference_size", reference_size)
        if size is not None and (len(size) != 2 or not all(math.isfinite(v) and v >= 2 for v in size)):
            raise ValueError(f"{key} 的画面尺寸无效。")
        if size and not all(0 <= x < size[0] and 0 <= y < size[1] for x, y in gate+region+omit):
            raise ValueError(f"{key} 的计数线或区域超出画面范围。")
        jobs.append((index, absolute, key, dict(options, line=gate, roi=region, reference_size=size,
                                                count_mode=count_mode, exclude_roi=omit, screen_direction=screen_direction,
                                                attribute_model=attribute_model, classify=classify)))
    completed = 0
    results = [None] * len(jobs)

    def notify(job, state, data):
        nonlocal completed
        index, _, key, _ = job
        if state == "result":
            completed += 1
            results[index] = data
            state = "error" if data["error"] else "done"
        if progress:
            frame = data.get("frame", data.get("decoded_frames", 0))
            progress(dict(index=index, video=key, completed=completed, count=len(files), state=state,
                          error=data.get("error", ""), frame=frame, frames=data.get("frames", frame),
                          count_mode=count_mode, total_people=data.get("total_people", 0), back=data.get("back", 0),
                          visible=data.get("visible"), screen_direction=screen_direction,
                          breakdown=snapshot(data["breakdown"]) if "breakdown" in data else empty_breakdown(count_mode),
                          motion=snapshot(data["motion"]) if "motion" in data else (
                              empty_motion() if count_mode == "screen" else {}),
                          forward=data.get("forward", 0), reverse=data.get("reverse", 0),
                          male=data.get("male", 0), female=data.get("female", 0),
                          unknown=data.get("unknown", 0), preview=data.get("preview")))

    if pool_size == 1:
        def update(info):
            notify(job, "running", info)

        for job in jobs:
            _check_cancel(stop)
            notify(job, "running", {})
            notify(job, "result", _execute(job, stop, update if progress else None))
    else:
        _parallel(jobs, pool_size, notify, stop, progress is not None)
    _check_cancel(stop)
    if stitch:
        from clip_join import reconcile
        changed = reconcile(results, files, stitch_mode, set(stitch_breaks), lambda: _check_cancel(stop))
        if progress:
            for index in changed:
                notify(jobs[index], "done", results[index])
    _timeline(results, start_time)
    return results
