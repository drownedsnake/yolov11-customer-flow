"""Stage verified CUDA wheels for a Windows source build. Never run by the bundled app."""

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


def main():
    if os.name != "nt" or sys.version_info[:2] != (3, 12) or sys.maxsize < 2**32:
        raise RuntimeError("Windows 源码构建需要 Python 3.12 x64。")
    target = ROOT / "gpu"
    if target.is_dir():
        return
    print("正在为源码版准备独立的 PyTorch CUDA 12.8 运行库。")
    if shutil.disk_usage(ROOT).free < 12 * 1024**3:
        raise RuntimeError("磁盘空间小于 12 GB，跳过源码版显卡环境构建。")
    with tempfile.TemporaryDirectory(dir=ROOT, prefix=".gpu-") as tmp:
        stage = Path(tmp) / "gpu"
        subprocess.run([sys.executable, "-s", "-m", "pip", "--isolated", "install",
                        "--disable-pip-version-check", "--no-index", "--only-binary=:all:",
                        "--no-deps", "--no-compile", "--no-cache-dir", "--timeout", "180",
                        "--target", str(stage), *WHEELS], check=True)
        if not (stage / "torch/lib/torch_cuda.dll").is_file() or not (stage / "torchvision/_C.pyd").is_file():
            raise RuntimeError("显卡环境文件不完整。")
        stage.rename(target)


if __name__ == "__main__":
    main()
