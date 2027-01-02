"""Build a clean Windows x64 distribution from a fresh checkout with CPython 3.12 + Tk."""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

if __package__:
    from .flow_icon import embed_launcher
    from .count_runtime import install as install_inference
else:
    from flow_icon import embed_launcher
    from count_runtime import install as install_inference

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "dist" / "Flow26"
PY = APP / "python"
SITE = PY / "Lib" / "site-packages"
EXE = PY / "python.exe"


def run(*cmd, cwd=ROOT):
    subprocess.run(cmd, cwd=cwd, check=True)


def build():
    os.environ["ORT_DISABLE_TELEMETRY"] = "1"
    if sys.platform != "win32" or sys.version_info[:2] != (3, 12) or sys.maxsize < 2**32:
        raise RuntimeError("Use Windows x64 with CPython 3.12.")
    if APP.parent.exists():
        raise FileExistsError("Use a clean checkout without dist/.")
    PY.mkdir(parents=True)
    # Only include files tracked by Git. Never collect local videos, projects or model selections.
    for name in subprocess.check_output(["git", "ls-files"], cwd=ROOT, text=True).splitlines():
        if name.startswith("."):
            continue
        dest = APP / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, dest)
    base = Path(sys.base_prefix)
    for name in ("DLLs", "Lib", "tcl"):
        shutil.copytree(base / name, PY / name, ignore=shutil.ignore_patterns(
            "__pycache__", "site-packages", "*.pyc", "*.pdb", "*.lib"))
    for name in ("python.exe", "pythonw.exe", "python312.dll", "python3.dll", "LICENSE.txt",
                 "vcruntime140.dll", "vcruntime140_1.dll"):
        shutil.copy2(base / name, PY / name)
    pip = [sys.executable, "-m", "pip", "install", "--only-binary=:all:", "--no-compile", "--retries", "4"]
    run(*pip, "--no-deps", "--target", PY, "msvc-runtime==14.44.35112")
    run(*pip, "--require-hashes", "--no-deps", "--target", SITE, "--extra-index-url",
        "https://download.pytorch.org/whl/cpu", "-r", ROOT / "windows/windows-cpu-lock.txt")
    run(*pip, "ziglang==0.13.0")
    run(sys.executable, "-m", "ziglang", "cc", "-target", "x86_64-windows-gnu",
        "-Os", "-s", "-municode", "-Wl,--subsystem,windows", ROOT / "windows/launcher.c",
        "-o", APP / "Flow26.exe")
    embed_launcher(APP / "Flow26.exe", (APP / "windows/Flow26.ico").read_bytes())
    run(sys.executable, APP / "setup_gpu.py", cwd=APP)
    install_inference(APP)
    for folder in (SITE, APP / "gpu"):
        shutil.rmtree(folder / "torch" / "include", ignore_errors=True)
        for file in folder.rglob("*.lib"):
            file.unlink()
    os.environ.update(TCL_LIBRARY=str(PY / "tcl/tcl8.6"), TK_LIBRARY=str(PY / "tcl/tk8.6"))
    for cmd in (["train_local.py", "--prepare"], ["prepare_model.py"], ["prepare_attributes.py"], ["prepare_orientation.py"],
                ["prepare_alternates.py"]):
        for attempt in range(3):
            try:
                run(EXE, "-s", *cmd, cwd=APP)
                break
            except subprocess.CalledProcessError:
                if attempt == 2:
                    raise
    license_path = next(p for p in SITE.glob("ultralytics-*.dist-info/**/LICENSE*") if p.is_file())
    shutil.copyfile(license_path, APP / "models" / "AGPL-3.0.txt")
    with tempfile.TemporaryDirectory() as tmp:
        os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", YOLO_CONFIG_DIR=tmp,
                          MPLCONFIGDIR=tmp)
        run(EXE, "-s", "-c", "import tkinter, torch, torchvision, cv2, ultralytics; from ort_local import ort; "
            "assert torch.version.cuda is None; print(torch.__version__)", cwd=APP)
        run(EXE, "-s", "-c", "import sys; sys.path.insert(0, 'gpu'); import torch, torchvision; "
            "assert torch.version.cuda == '12.8'; print(torch.__version__, torchvision.__version__)", cwd=APP)
        run(EXE, "-s", "gpu_probe.py", str(Path(tmp) / "probe.json"), cwd=APP)
    print("Portable application ready:", APP)


if __name__ == "__main__":
    build()
