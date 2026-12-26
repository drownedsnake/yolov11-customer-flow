"""Install an optional CUDA training engine without touching the CPU environment."""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WHEELS = [
    "https://download-r2.pytorch.org/whl/cu128/torch-2.9.1%2Bcu128-cp312-cp312-win_amd64.whl"
    "#sha256=3a01f0b64c10a82d444d9fd06b3e8c567b1158b76b2764b8f51bfd8f535064b0",
    "https://download-r2.pytorch.org/whl/cu128/torchvision-0.24.1%2Bcu128-cp312-cp312-win_amd64.whl"
    "#sha256=33ecea57afa1daeedfed443a8a0cb8e4b0b403fdf18c2a328ba6f9069d403384",
]


def verify(folder):
    script = """
import sys
sys.path.insert(0, sys.argv[1])
import torch, torchvision
if not torch.cuda.is_available():
    raise RuntimeError("未检测到可用的 NVIDIA GPU，请检查显卡驱动。")
print(torch.cuda.get_device_name(0))
a = torch.ones((2, 2), device='cuda')
print('CUDA', torch.version.cuda, (a @ a).cpu())
"""
    subprocess.run([sys.executable, "-s", "-B", "-c", script, str(folder)], check=True)


def main():
    if os.name != "nt" or sys.version_info[:2] != (3, 12) or sys.maxsize < 2**32:
        raise RuntimeError("此安装程序适用于 Windows x64 便携版或 Python 3.12 x64 源码环境。")
    target = ROOT / "gpu"
    if target.is_dir():
        verify(target)
    else:
        print("将下载官方 PyTorch CUDA 12.8 训练组件。请预留 12 GB 可用空间，不会更改系统 Python 或显卡驱动。")
        if shutil.disk_usage(ROOT).free < 12 * 1024**3:
            raise RuntimeError("可用空间小于 12 GB。")
        with tempfile.TemporaryDirectory(dir=ROOT, prefix=".gpu-") as tmp:
            stage = Path(tmp) / "gpu"
            subprocess.run([sys.executable, "-s", "-m", "pip", "--isolated", "install",
                            "--disable-pip-version-check", "--no-index", "--only-binary=:all:",
                            "--no-deps", "--no-compile", "--no-cache-dir", "--timeout", "180",
                            "--target", str(stage), *WHEELS], check=True)
            verify(stage)
            stage.rename(target)
    (target / "ready").write_text("torch 2.9.1 cu128", encoding="utf-8")
    print("显卡训练已启用。下次开始训练选择 auto 或 cuda 即可。")


if __name__ == "__main__":
    main()
