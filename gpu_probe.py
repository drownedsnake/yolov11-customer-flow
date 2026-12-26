"""Run in a separate process so broken CUDA libraries cannot poison CPU training."""

import ctypes
import json
import sys
from pathlib import Path


def _cpu(reason):
    return dict(device="cpu", name="CPU", reason=reason)


def _windows_driver_error():
    # Only load the NVIDIA driver from Windows' system directory.
    try:
        driver = ctypes.WinDLL("nvcuda.dll", winmode=0x00000800)
        status = driver.cuInit(0)
        if status:
            return f"NVIDIA 驱动初始化失败（CUDA {status}）。"
        count = ctypes.c_int()
        status = driver.cuDeviceGetCount(ctypes.byref(count))
        if status or count.value < 1:
            return "驱动未发现可用的 NVIDIA 显卡。"
    except (OSError, AttributeError):
        return "未找到可用的 NVIDIA 驱动。"
    return None


def _libraries(gpu_dir):
    folder = Path(gpu_dir) if gpu_dir is not None else Path(__file__).resolve().parent / "gpu"
    if (folder / "torch").is_dir():
        sys.path.insert(0, str(folder.resolve()))
    import torch
    import torchvision

    return torch, torchvision


def _test_card(torch, vision, index):
    """Exercise the same GPU operations needed for detector training and validation."""
    torch.cuda.set_device(index)
    device = f"cuda:{index}"
    x = torch.ones((2, 3, 16, 16), device=device, requires_grad=True)
    weight = torch.ones((8, 3, 3, 3), device=device, requires_grad=True)
    if not torch.backends.cudnn.is_acceptable(x):
        raise RuntimeError("cuDNN 不可用")
    y = torch.nn.functional.conv2d(x, weight, padding=1)
    y.square().mean().backward()
    for t in (x, weight):
        if t.grad is None or not torch.isfinite(t.grad).all().item():
            raise RuntimeError("反向传播梯度异常")
    boxes = torch.tensor([[0., 0., 8., 8.], [0., 0., 8., 8.], [12., 12., 20., 20.]], device=device)
    scores = torch.tensor([0.9, 0.8, 0.7], device=device)
    keep = vision.ops.nms(boxes, scores, 0.5)
    torch.cuda.synchronize(index)
    if keep.tolist() != [0, 2]:
        raise RuntimeError("NMS 运算结果异常")


def probe(gpu_dir=None):
    if sys.platform == "win32":
        error = _windows_driver_error()
        if error:
            return _cpu(error)
    try:
        torch, vision = _libraries(gpu_dir)
        if torch.version.cuda is None:
            return _cpu("当前训练环境未安装 CUDA 版 PyTorch。")
        if not torch.cuda.is_available():
            return _cpu("PyTorch 未检测到可用的 CUDA 设备。")
        count = torch.cuda.device_count()
    except Exception as exc:
        print(f"CUDA: {exc}", file=sys.stderr)
        return _cpu(f"CUDA 训练组件加载失败（{type(exc).__name__}）。")

    cards = []
    for i in range(count):
        try:
            _test_card(torch, vision, i)
            free, _ = torch.cuda.mem_get_info(i)
            cards.append(dict(device="cuda", index=i, name=torch.cuda.get_device_name(i),
                              free_bytes=int(free), reason="已通过卷积、反向传播和 NMS 测试。"))
        except Exception as exc:
            print(f"CUDA:{i}: {exc}", file=sys.stderr)
    if not cards:
        return _cpu("没有显卡通过 CUDA 训练测试，请检查驱动和训练组件。")
    return max(cards, key=lambda card: card["free_bytes"])


if __name__ == "__main__":
    result = probe(sys.argv[2] if len(sys.argv) > 2 else None)
    Path(sys.argv[1]).write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
