import argparse
import multiprocessing as mp
from datetime import datetime, timedelta
from pathlib import Path
import pandas as pd
from main_yolov11 import Passenger
from model_loader import load_models


def parse_line(value):
    parts = [int(v.strip()) for v in value.split(",")]
    if len(parts) != 4 or parts[:2] == parts[2:]:
        raise argparse.ArgumentTypeError("line must be x1,y1,x2,y2 with two different points")
    return parts


def run_worker(task):
    index, video, args = task
    model, tracker = load_models(args.weight, args.weights_dir)
    counter = Passenger(args.line, model, tracker, args.confidence, args.skip_frames, False)
    result = counter.process_video(video)
    return {
        "video": Path(video).name,
        "start_time": (datetime.fromisoformat(args.start_time) + timedelta(minutes=args.interval_minutes * index)).isoformat(sep=" "),
        "forward": result.forward, "reverse": result.reverse,
        "total_crossings": result.forward + result.reverse,
        "processed_frames": result.processed_frames,
        "video_seconds": round(result.video_seconds, 3),
        "processing_seconds": round(result.processing_seconds, 3),
        "realtime_factor": round(result.processing_seconds / result.video_seconds, 4) if result.video_seconds else None,
    }


def main():
    parser = argparse.ArgumentParser(description="Count directional pedestrian line crossings")
    parser.add_argument("--video-dir", required=True)
    parser.add_argument("--output", default="outputs/customer_flow.xlsx")
    parser.add_argument("--start-time", required=True, help="ISO format, e.g. 2026-04-04T11:51:00")
    parser.add_argument("--line", required=True, type=parse_line)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--interval-minutes", type=int, default=5)
    parser.add_argument("--skip-frames", type=int, default=3)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--weight", choices=["low", "medium", "high"], default="low")
    parser.add_argument("--weights-dir", default="yolov11_weight")
    args = parser.parse_args()
    videos = sorted(str(p) for p in Path(args.video_dir).rglob("*") if p.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"})
    if not videos:
        parser.error("no video files found")
    tasks = [(i, video, args) for i, video in enumerate(videos)]
    workers = max(1, min(args.workers, len(tasks), mp.cpu_count()))
    with mp.Pool(workers) as pool:
        rows = pool.map(run_worker, tasks)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).sort_values("start_time").to_excel(output, index=False)
    print(f"Saved {len(rows)} video results to {output}")


if __name__ == "__main__":
    mp.freeze_support()
    main()
