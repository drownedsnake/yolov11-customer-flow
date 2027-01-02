"""Build input only. Keep the CPU base manifest unchanged and add a CUDA 12.8 overlay."""
from pathlib import Path
import hashlib
import os
import tempfile
import urllib.request
import zipfile

WHEEL = "onnxruntime_gpu-1.24.4-cp312-cp312-win_amd64.whl"
URL = ("https://files.pythonhosted.org/packages/f2/86/70cecfdab1e963cc7f8c11e72040dfcd5cff85b1de2de74deba9611e0059/"
       + WHEEL)
SHA = "da5c1e327d8e119a831be2790e69f93cf6daab9145ed0aca7577f412a620f709"
SIZE = 207197978


def runtime_files():
    """Allow an offline build. Verify both offline and downloaded wheels before unpacking."""
    with tempfile.TemporaryDirectory() as stage:
        path = Path(os.environ.get("FLOW26_COUNT_WHEEL", str(Path(stage) / WHEEL)))
        if "FLOW26_COUNT_WHEEL" not in os.environ:
            with urllib.request.urlopen(URL, timeout=180) as src, path.open("xb") as sink:
                for block in iter(lambda: src.read(2**20), b""):
                    sink.write(block)
                    if sink.tell() > SIZE:
                        raise ValueError("Unexpected ONNX Runtime wheel length")
        with path.open("rb") as src:
            if path.stat().st_size != SIZE or hashlib.file_digest(src, "sha256").hexdigest() != SHA:
                raise ValueError("Unexpected Windows x64 ONNX Runtime GPU package")
            with zipfile.ZipFile(src) as wheel:
                for file in wheel.namelist():
                    # Bundle the Python/C API and notices only. No CLI tools, tests or TensorRT.
                    if (file.startswith("onnxruntime/") and (file.count("/") == 1 or
                            file.startswith("onnxruntime/capi/")) and not file.endswith(("/", "tensorrt.dll"))):
                        yield "count_runtime/" + file, wheel.read(file)


def install(app):
    for name, data in runtime_files():
        output = app/name
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("xb") as f:
            f.write(data)
