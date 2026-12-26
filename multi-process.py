"""Single-file and directory entry point. Supports the original YOLO11 CLI."""

import argparse
import math
import multiprocessing as mp
from datetime import datetime, timedelta
from pathlib import Path

from flow import analyze_video, write_report

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}


def parse_line(value):
    try:
        parts = tuple(int(v.strip()) for v in value.split(","))
    except ValueError:
        parts = ()
    if len(parts) != 4 or parts[:2] == parts[2:]:
        raise argparse.ArgumentTypeError("line must be x1,y1,x2,y2 with two different points")
    return parts


def run_worker(task):
    video, key, args = task
    if args.weight:
        from main_yolov11 import Passenger
        from model_loader import load_models

        model, tracker = load_models(args.weight, args.weights_dir or "yolov11_weight")
        counter = Passenger(args.line, model, tracker, args.confidence, args.skip_frames, False)
        result = counter.process_video(str(video))
        return dict(video=key, start_time=None,
                    forward=result.forward, reverse=result.reverse,
                    total_crossings=result.forward + result.reverse, processed_frames=result.processed_frames,
                    video_seconds=round(result.video_seconds, 3), processing_seconds=round(result.processing_seconds, 3),
                    realtime_factor=round(result.processing_seconds / result.video_seconds, 4) if result.video_seconds else None,
                    model=f"YOLO11-{args.weight} + DeepSORT")
    return analyze_video(video, args.line, weights=args.weights, device=args.device,
                         confidence=args.confidence, skip_frames=args.skip_frames,
                         anchor=args.anchor, margin=args.margin, video_key=key)


def apply_timeline(rows, start_time, interval_minutes=None):
    """Optionally place clips back-to-back by duration, maintaining input order."""
    current = start_time
    for index, row in enumerate(rows):
        if interval_minutes is not None and start_time is not None:
            current = start_time + timedelta(minutes=interval_minutes * index)
        if current is None:
            continue
        row["start_time"] = current.isoformat(sep=" ")
        for i, event in enumerate(row.get("events", [])):
            if event[4] is not None:
                instant = current + timedelta(seconds=event[4])
                row["events"][i] = (*event[:5], instant.isoformat(sep=" ", timespec="milliseconds"), *event[6:])
        seconds = row["video_seconds"]
        current = current + timedelta(seconds=seconds) if seconds else None


def main():
    parser = argparse.ArgumentParser(description="Count directional pedestrian crossings locally")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video-dir", type=Path)
    source.add_argument("--video", type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs/customer_flow.xlsx"))
    parser.add_argument("--start-time", type=datetime.fromisoformat, help="e.g. 2026-04-04T11:51:00")
    parser.add_argument("--line", required=True, type=parse_line)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--interval-minutes", type=int, help="Optional fixed start spacing instead of clip durations")
    parser.add_argument("--skip-frames", type=int, default=1)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--margin", type=float, default=3.0)
    parser.add_argument("--anchor", choices=["center", "foot"], default="center")
    parser.add_argument("--device", choices=["cpu", "cuda"], default=None)
    models = parser.add_mutually_exclusive_group()
    models.add_argument("--weights", type=Path, help="Local ONNX path (default: Flow26n Person)")
    models.add_argument("--weight", choices=["low", "medium", "high"], help="Legacy YOLO11 + DeepSORT")
    parser.add_argument("--weights-dir", help="Legacy YOLO11 model directory")
    args = parser.parse_args()
    if args.weights_dir:
        if args.weights:
            parser.error("--weights-dir cannot be used with --weights")
        args.weight = args.weight or "low"
    if args.weight and (args.device or args.anchor != "center" or args.margin != 3):
        parser.error("legacy mode uses automatic device, center anchor and fixed margin")
    if not args.weight:
        args.device = args.device or "cpu"
    if min(args.workers, args.skip_frames) < 1 or (args.interval_minutes is not None and args.interval_minutes < 0):
        parser.error("workers and skip-frames must be positive, interval-minutes nonnegative")
    if not 0 < args.confidence <= 1 or not math.isfinite(args.margin) or args.margin < 0:
        parser.error("confidence must be in (0,1] and margin must be finite and nonnegative")
    if args.output.suffix.lower() != ".xlsx":
        parser.error("--output must end in .xlsx")

    if args.video:
        videos = [args.video] if args.video.is_file() else []
    else:
        videos = sorted(p for p in args.video_dir.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS)
    if not videos:
        parser.error("no video files found")
    if any(args.output.resolve() == v.resolve() for v in videos):
        parser.error("output cannot overwrite input")
    tasks = [(v, v.relative_to(args.video_dir).as_posix() if args.video_dir else v.name, args)
             for v in videos]
    workers = min(args.workers, len(tasks), mp.cpu_count())
    try:
        if workers == 1:
            rows = [run_worker(t) for t in tasks]
        else:
            with mp.get_context("spawn").Pool(workers) as pool:
                rows = pool.map(run_worker, tasks, chunksize=1)
        apply_timeline(rows, args.start_time, args.interval_minutes)
        write_report(rows, args.output)
    except (OSError, ImportError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    for row in rows:
        print(f"{row['video']}  forward={row['forward']}  reverse={row['reverse']}")
    print(f"Saved {len(rows)} video results to {args.output}")


if __name__ == "__main__":
    mp.freeze_support()
    main()
