"""Local video training coordinator. Each run has its own data, logs and weights."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from urllib.request import urlopen

from storage import ensure_cache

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


def _worker_env(env, run):
    """Keep probe, training and retry caches local to this installation."""
    cache = ensure_cache()
    child = dict(env, ORT_DISABLE_TELEMETRY="1")
    # Ultralytics mutates its own settings. Isolate these per training run
    # while allowing the larger compiler and font caches to be reused.
    folders = {
        "YOLO_CONFIG_DIR": run / ".settings",
        "MPLCONFIGDIR": cache / "matplotlib",
        "TEMP": cache / "tmp",
        "TORCH_HOME": cache / "torch",
        "TORCH_EXTENSIONS_DIR": cache / "extensions",
        "TORCHINDUCTOR_CACHE_DIR": cache / "inductor",
        "PYTORCH_KERNEL_CACHE_PATH": cache / "kernels",
        "TRITON_CACHE_DIR": cache / "triton",
        "CUDA_CACHE_PATH": cache / "cuda",
        "XDG_CACHE_HOME": cache,
        "XDG_CONFIG_HOME": cache / "config",
    }
    for key, folder in folders.items():
        if folder.resolve() != folder:
            raise ValueError(f"训练缓存目录不能是链接：{folder}")
        folder.mkdir(exist_ok=True)
        child[key] = str(folder)
    child["TMP"] = child["TMPDIR"] = child["TEMP"]
    return child


def _run_child(binary, script, run, argument, env, log, stop, report=None, timeout=None):
    """Keep the UI and CPU runtime alive even if a vendor DLL crashes or hangs."""
    env = _worker_env(env, run)
    cmd = [str(binary), "-s", "-u", "-B", str(HOME / script), str(argument)]
    deadline = time.monotonic() + timeout if timeout else None
    with log.open("wb") as stream, (run / "progress.txt").open(
            "w+", encoding="utf-8", errors="replace") as events:
        child = subprocess.Popen(cmd, cwd=run, env=env, stdin=subprocess.DEVNULL,
                                 stdout=stream, stderr=subprocess.STDOUT,
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            while child.poll() is None:
                _cancel(stop)
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError("显卡试算超时")
                if report:
                    for message in events:
                        report(message.strip())
                try:
                    child.wait(timeout=0.25)
                except subprocess.TimeoutExpired:
                    pass
            _cancel(stop)
            if report:
                for message in events:
                    report(message.strip())
            return child.returncode
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()


def _select_device(request, binary, run, env, report, stop):
    if request == "cpu":
        return dict(device="cpu", name="CPU", reason="命令行指定 CPU")
    report("正在检测 NVIDIA 显卡并试算训练梯度…")
    probe = run / "probe.json"
    try:
        exitcode = _run_child(binary, "gpu_probe.py", run, probe, env, run / "probe.log",
                              stop, timeout=90)
        if exitcode:
            raise RuntimeError(f"显卡检测进程退出，代码 {exitcode}")
        decision = json.loads(probe.read_text(encoding="utf-8"))
        if decision["device"] == "cuda":
            index = decision["index"]
            if type(index) is not int or index < 0 or not decision["name"]:
                raise ValueError("显卡编号或名称无效")
            # Respect existing device masks (including GPU UUIDs) when pinning one card.
            mask = env.get("CUDA_VISIBLE_DEVICES")
            decision["visible"] = mask.split(",")[index].strip() if mask else str(index)
            report(f"显卡试算通过 · {decision['name']} · 可用显存 {decision['free_bytes'] / 1024**3:.1f} GB")
            return decision
        reason = decision["reason"]
    except InterruptedError:
        raise
    except (OSError, RuntimeError, ValueError, KeyError, IndexError, TypeError) as exc:
        reason = f"显卡检测未完成（{exc}）"
    if request == "cuda":
        raise RuntimeError(f"{reason}。本次指定了 CUDA，未开始训练。")
    report(f"{reason.rstrip('。')}，自动使用 CPU。")
    return dict(device="cpu", name="CPU", reason=reason)


def _train_worker(binary, run, options, decision, env, report, stop):
    log = run / "train.log"
    for attempt in range(2):
        _cancel(stop)
        options.update(device=decision["device"], hardware=decision)
        (run / "config.json").write_text(json.dumps(options, indent=2, ensure_ascii=False), encoding="utf-8")
        child_env = dict(env, CUDA_VISIBLE_DEVICES=decision.get("visible", "-1"))
        code = _run_child(binary, "training_worker.py", run, run, child_env, log, stop, report)
        _cancel(stop)
        if code == 0:
            break
        # Retry only during GPU startup / first epoch. Never overwrite saved checkpoints,
        # re-run a later export, or retry an explicitly requested CUDA-only job.
        if (attempt == 0 and options["requested_device"] == "auto" and decision["device"] == "cuda"
                and not (run / "run" / "weights" / "last.pt").exists()
                and not (run / "run" / "weights" / "best.pt").exists()):
            report("显卡在首轮保存前出错，自动改用 CPU 从头训练。显卡日志已保留。")
            backup = run / "gpu-attempt"
            backup.mkdir()
            for file in ("run", "train.log", "config.json", "progress.txt"):
                if (run / file).exists():
                    (run / file).rename(backup / file)
            decision = dict(device="cpu", name="CPU", reason=f"GPU 训练进程退出，代码 {code}")
            continue
        with log.open("rb") as stream:
            stream.seek(max(0, log.stat().st_size - 3000))
            lines = stream.read().decode("utf-8", "replace").strip().splitlines()
        detail = lines[-1][:380] if lines else f"进程退出码 {code}"
        if "out of memory" in detail.lower():
            detail = "显存或内存不足，请减小批量或图像尺寸。"
        raise RuntimeError(f"训练未完成。{detail}\n日志位于 {log}")
    result = run / "run" / "weights" / "best.onnx"
    marker = "quick_candidate.json" if options.get("candidate_only") else "verified.json"
    if not result.is_file() or not (run / marker).is_file():
        raise RuntimeError(f"未生成通过检查的模型。请查看 {log}")
    return result


def train_project(project, epochs=30, imgsz=640, batch=4, device="auto",
                  include_unreviewed=False, progress=None, stop=None, initial="auto", trusted_digest=None,
                  candidate_only=False):
    """Run PyTorch in a private process so cancellation releases all memory."""
    from video_dataset import build_dataset
    from training_state import choose_checkpoint, stage_checkpoint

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
    checkpoint = choose_checkpoint(project, initial, trusted_digest)
    run = Path(tempfile.mkdtemp(prefix=datetime.now().strftime("%Y%m%d-%H%M%S-"), dir=root))
    report("正在整理本轮训练数据…")
    try:
        if checkpoint:
            stage_checkpoint(checkpoint, run)
            report(f"沿用上轮权重 · {checkpoint['path']}。本轮将重放合并后的全部入选样本。")
        else:
            report("使用内置 YOLO26n 行人初始权重。")
        data = build_dataset(project, run / "dataset", include_unreviewed, stop=stop)
    except Exception:
        if not any(run.iterdir()):
            run.rmdir()
        raise
    _cancel(stop)
    train_n, val_n = (len(list((data.parent / "images" / part).glob("*.jpg"))) for part in ("train", "val"))
    options = dict(epochs=epochs, imgsz=imgsz, batch=batch, requested_device=device,
                   train_images=train_n,
                   val_images=val_n, include_unreviewed=include_unreviewed, base_sha256=BASE_HASH,
                   initial_checkpoint=checkpoint, candidate_only=candidate_only)
    report(f"训练 {train_n} 张，验证 {val_n} 张。正在启动本地训练进程…")
    binary = Path(sys.executable)
    if binary.name.lower() == "pythonw.exe":
        binary = binary.with_name("python.exe")
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", YOLO_OFFLINE="true",
               YOLO_AUTOINSTALL="false", MPLBACKEND="Agg", OMP_NUM_THREADS=str(min(4, os.cpu_count() or 1)))
    for key in ("ULTRALYTICS_API_KEY", "PYTHONPATH", "PYTHONHOME", "RANK", "LOCAL_RANK", "WORLD_SIZE"):
        env.pop(key, None)
    decision = _select_device(device, binary, run, env, report, stop)
    return _train_worker(binary, run, options, decision, env, report, stop)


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
    parser.add_argument("--initial", default="auto", help="auto, base or a local Flow26 person_state.npz")
    parser.add_argument("--trusted-pt-sha256", help="Explicitly approve your own legacy Flow26 best.pt by SHA-256")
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
                            args.include_unreviewed, progress=print, initial=args.initial,
                            trusted_digest=args.trusted_pt_sha256))


if __name__ == "__main__":
    main()
