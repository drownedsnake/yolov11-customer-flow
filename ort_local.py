"""Load the private Windows inference runtime without changing the base installation."""
import os
import sys
from functools import lru_cache
from pathlib import Path

os.environ["ORT_DISABLE_TELEMETRY"] = "1"
_ROOT = Path(__file__).resolve().parent
_RUNTIME = _ROOT / "count_runtime"
_LIBS = _ROOT / "gpu" / "torch" / "lib"
# The launcher and workers share one ONNX Runtime per process. The GPU wheel
# supports CPU sessions too. CUDA DLLs are loaded only on a CUDA request.
if sys.platform == "win32" and (_RUNTIME / "onnxruntime/capi/onnxruntime_pybind11_state.pyd").is_file():
    sys.path.insert(0, str(_RUNTIME))

import onnxruntime as ort

ort.disable_telemetry_events()


@lru_cache(maxsize=1)
def prepare_cuda():
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("缺少 GPU 计数组件，请使用含 CUDA 计数支持的安装包。")
    if sys.platform != "win32":
        return None
    if not _LIBS.is_dir():
        if _RUNTIME.is_dir():
            raise RuntimeError("安装目录缺少显卡运行库，请重新安装 Flow26 2.4.3 或更高版本。")
        # Standalone source setups may use the environment's CUDA libraries.
        ort.preload_dlls()
        return None
    required = ("cublasLt64_12.dll", "cublas64_12.dll", "cufft64_11.dll", "cudart64_12.dll",
                "cudnn64_9.dll", "cudnn_graph64_9.dll", "cudnn_ops64_9.dll",
                "cudnn_cnn64_9.dll", "cudnn_engines_precompiled64_9.dll")
    for name in required:
        if not (_LIBS / name).is_file():
            raise RuntimeError(f"缺少 {name}，请重新安装 Flow26 2.4.3 或更高版本。")
    handle = os.add_dll_directory(str(_LIBS))
    try:
        ort.preload_dlls(directory=str(_LIBS))
    except Exception:
        handle.close()
        raise
    # Keep the search directory alive for delay-loaded cuDNN modules.
    return handle
