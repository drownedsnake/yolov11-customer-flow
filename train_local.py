"""Local video training coordinator. Each run has its own data, logs and weights."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from urllib.request import urlopen

HOME = Path(__file__).resolve().parent
BASE = HOME / "models" / "yolo26n.pt"
BASE_URL = "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt"
BASE_HASH = "9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef"


def check_base(download=False):
    if not BASE.is_file():
        if not download:
            raise FileNotFoundError("缺少训练初始权重。请使用完整训练包，或运行 python train_local.py --prepare。")
        BASE.parent.mkdir(exist_ok=True)
        with urlopen(BASE_URL, timeout=120) as response:
            data = response.read(6_000_000)
        if hashlib.sha256(data).hexdigest() != BASE_HASH:
            raise ValueError("下载的初始权重校验失败。")
        with tempfile.NamedTemporaryFile(dir=BASE.parent, delete=False) as f:
            tmp = Path(f.name)
        try:
            tmp.write_bytes(data)
            os.replace(tmp, BASE)
        finally:
            tmp.unlink(missing_ok=True)
    if hashlib.sha256(BASE.read_bytes()).hexdigest() != BASE_HASH:
        raise ValueError("初始权重校验失败，未加载该文件。请恢复原版 models/yolo26n.pt。")
    return BASE


def _cancel(stop):
    if stop is not None and stop.is_set():
        raise InterruptedError("训练已停止。原有模型和已保存的标注保持不变。")


def train_project(project, epochs=30, imgsz=640, batch=4, device="auto",
                  include_unreviewed=False, progress=None, stop=None):
    """Run PyTorch in a private process so cancellation releases all memory."""
    from video_dataset import build_dataset

    _cancel(stop)
    if device not in ("auto", "cpu", "cuda"):
        raise ValueError("设备请选择 auto、cpu 或 cuda。")
    if not all(type(x) is int and x > 0 for x in (epochs, imgsz, batch)):
        raise ValueError("训练轮数、图像尺寸、批量必须为正整数。")
    if not 160 <= imgsz <= 1536 or imgsz % 32:
        raise ValueError("图像尺寸请在 160 到 1536 之间选择 32 的倍数。")
    report = progress or (lambda text: None)
    check_base()
    project = Path(project).resolve()
    root = project / "training"
    if not (project / "samples").is_dir():
        raise ValueError("请先导入录像并确认标注。")
    root.mkdir(exist_ok=True)
    if root.resolve() != root:
        raise ValueError("训练输出目录不能是链接。")
    run = Path(tempfile.mkdtemp(prefix=datetime.now().strftime("%Y%m%d-%H%M%S-"), dir=root))
    report("正在整理本轮训练数据…")
    try:
        data = build_dataset(project, run / "dataset", include_unreviewed, stop=stop)
    except Exception:
        if not any(run.iterdir()):
            run.rmdir()
        raise
    _cancel(stop)
    train_n, val_n = (len(list((data.parent / "images" / part).glob("*.jpg"))) for part in ("train", "val"))
    options = dict(epochs=epochs, imgsz=imgsz, batch=batch, device=device, train_images=train_n,
                   val_images=val_n, include_unreviewed=include_unreviewed, base_sha256=BASE_HASH)
    (run / "config.json").write_text(json.dumps(options, indent=2), encoding="utf-8")
    report(f"训练 {train_n} 张，验证 {val_n} 张。正在启动本地训练进程…")
    binary = Path(sys.executable)
    if binary.name.lower() == "pythonw.exe":
        binary = binary.with_name("python.exe")
    cmd = [str(binary), "-s", "-u", "-B", str(HOME / "training_worker.py"), str(run)]
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", YOLO_OFFLINE="true",
               YOLO_AUTOINSTALL="false", YOLO_CONFIG_DIR=str(run / ".settings"), MPLBACKEND="Agg",
               MPLCONFIGDIR=str(run / ".mpl"), OMP_NUM_THREADS=str(min(4, os.cpu_count() or 1)))
    for key in ("ULTRALYTICS_API_KEY", "PYTHONPATH", "PYTHONHOME", "RANK", "LOCAL_RANK", "WORLD_SIZE"):
        env.pop(key, None)
    log = run / "train.log"
    status = run / "progress.txt"
    status.touch()
    with log.open("wb") as stream, status.open(encoding="utf-8", errors="replace") as events:
        child = subprocess.Popen(cmd, cwd=run, env=env, stdin=subprocess.DEVNULL,
                                 stdout=stream, stderr=subprocess.STDOUT,
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            while child.poll() is None:
                _cancel(stop)
                for message in events:
                    report(message.strip())
                try:
                    child.wait(timeout=0.3)
                except subprocess.TimeoutExpired:
                    pass
            for message in events:
                report(message.strip())
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
    _cancel(stop)
    if child.returncode:
        with log.open("rb") as stream:
            stream.seek(max(0, log.stat().st_size - 3000))
            lines = stream.read().decode("utf-8", "replace").strip().splitlines()
        detail = lines[-1][:380] if lines else f"进程退出码 {child.returncode}"
        if "out of memory" in detail.lower():
            detail = "显存或内存不足，请减小批量或图像尺寸。"
        raise RuntimeError(f"训练未完成。{detail}\n日志位于 {log}")
    result = run / "run" / "weights" / "best.onnx"
    if not result.is_file() or not (run / "verified.json").is_file():
        raise RuntimeError(f"未生成通过检查的模型。请查看 {log}")
    return result


def main():
    parser = argparse.ArgumentParser(description="Flow26 local video trainer")
    parser.add_argument("--prepare", action="store_true", help="Download verified initial weights once")
    parser.add_argument("--project", type=Path)
    parser.add_argument("--videos", nargs="+", type=Path)
    parser.add_argument("--limit", type=int, default=300)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--include-unreviewed", action="store_true")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if not (args.prepare or args.videos or args.train):
        parser.error("请指定 --prepare、--videos 或 --train。")
    if (args.videos or args.train) and args.project is None:
        parser.error("请指定 --project 项目目录。")
    if args.prepare:
        print(check_base(download=True))
    if args.videos:
        from video_dataset import extract_videos
        extract_videos(args.project, args.videos, limit=args.limit, progress=print)
    if args.train:
        print(train_project(args.project, args.epochs, args.imgsz, args.batch, args.device,
                            args.include_unreviewed, progress=print))


if __name__ == "__main__":
    main()
