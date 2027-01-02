"""Check the chosen detector in a disposable process, independently of training."""
import ctypes
import json
import subprocess
import sys
import tempfile
from pathlib import Path


def _failure(reason):
    return {"device": "cpu", "name": "CPU", "reason": reason}


def _gpu_name():
    if sys.platform != "win32":
        return "NVIDIA GPU"
    from gpu_probe import _windows_driver_error
    error = _windows_driver_error()
    if error:
        raise RuntimeError(error)
    driver = ctypes.WinDLL("nvcuda.dll", winmode=0x00000800)
    name = ctypes.create_string_buffer(256)
    if not driver.cuInit(0) and not driver.cuDeviceGetName(name, len(name), 0):
        return name.value.decode("utf-8", "replace") or "NVIDIA GPU"
    return "NVIDIA GPU"


def _computed(trace):
    # Availability and session registration alone are not evidence of execution.
    return any(node.get("cat") == "Node"
               and node.get("args", {}).get("provider") == "CUDAExecutionProvider"
               and node.get("args", {}).get("op_name") not in
               (None, "", "MemcpyFromHost", "MemcpyToHost", "Shape", "Identity")
               for node in trace)


def _trial(path, folder):
    name = _gpu_name()
    import numpy as np
    from detector import Detector, DEFAULT_MODEL
    model = Detector(Path(path) if path else DEFAULT_MODEL, "cuda", profile_prefix=folder/"test")
    model.detect(np.zeros((288, 384, 3), np.uint8), .25)
    trace = Path(model.session.end_profiling())
    if not trace.is_file() or trace.resolve().parent != folder.resolve():
        return _failure("无法核实 GPU 计数试算记录。")
    if not _computed(json.loads(trace.read_bytes())):
        return _failure("此检测模型未在 GPU 上执行计算。")
    return dict(device="cuda", name=name, reason="已通过当前模型的 GPU 计数试算。")


def probe(weights=None):
    """Windows pythonw can have no console or usable standard streams."""
    try:
        with tempfile.TemporaryDirectory(prefix="flow26-count-") as directory:
            target = Path(directory)/"result.json"
            command = [sys.executable, "-s", "-B", str(Path(__file__).resolve()), str(target),
                       str(Path(weights).resolve()) if weights else ""]
            process = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL, check=False, timeout=180,
                                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            if process.returncode or not target.is_file():
                return _failure("显卡试算进程异常退出，请检查驱动和计数运行库。")
            result = json.loads(target.read_bytes())
            if (not isinstance(result, dict) or result.get("device") not in ("cpu", "cuda")
                    or not all(isinstance(result.get(k), str) and result[k] for k in ("name", "reason"))):
                return _failure("无法确认显卡试算结果。")
            return result
    except subprocess.TimeoutExpired:
        return _failure("显卡试算超时，请释放显存后重新检测。")
    except (OSError, ValueError, subprocess.SubprocessError):
        return _failure("显卡检测无法完成，请检查临时目录和运行环境。")


if __name__ == "__main__":
    output = Path(sys.argv[1])
    try:
        state = _trial(sys.argv[2], output.parent)
    except Exception as exc:
        detail = str(exc).splitlines()
        state = _failure((detail[0][:115] if detail and isinstance(exc, (ValueError, RuntimeError))
                          else f"显卡试算失败（{type(exc).__name__}），请检查显卡驱动和运行库。"))
    output.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
