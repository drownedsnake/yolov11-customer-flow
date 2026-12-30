"""Versioned, data-only detector warm starts. Never auto-load a project pickle."""

import hashlib
import json
import os
import tempfile
import zipfile
from pathlib import Path

import numpy as np


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def latest_checkpoint(project):
    """Only successful detector runs can become parents. Legacy .pt needs consent."""
    root = Path(project).resolve() / "training"
    if not root.is_dir() or root.resolve() != root:
        return None
    for marker in sorted(root.glob("*/verified.json"), key=lambda p: p.stat().st_mtime_ns, reverse=True):
        if marker.resolve() != marker or not marker.is_file():
            continue
        try:
            info = json.loads(marker.read_text(encoding="utf-8"))
            if not isinstance(info, dict) or not info.get("sha256"):
                continue
        except (OSError, ValueError):
            continue
        weights = marker.parent / "run" / "weights"
        data = weights / "person_state.npz"
        if info.get("state_sha256"):
            if data.resolve() != data or not data.is_file() or digest(data) != info["state_sha256"]:
                raise ValueError(f"上轮权重快照不完整，请手动选择另一个版本或选初始权重。\n{data}")
            return data
        # v1.0 did not export a data-only checkpoint. Never deserialize it automatically.
        old = weights / "best.pt"
        if old.is_file() and old.resolve() == old:
            return old
    return None


def choose_checkpoint(project, initial="auto", trusted_digest=None):
    if initial == "base" or initial is None:
        return None
    path = latest_checkpoint(project) if initial == "auto" else Path(initial).resolve()
    if path is None:
        return None
    if not path.is_file() or path.suffix.lower() not in (".npz", ".pt"):
        raise ValueError("请选择 Flow26 生成的 person_state.npz 或自己训练的 best.pt。")
    if not 0 < path.stat().st_size < 100 * 1024**2:
        raise ValueError("文件大小与 Flow26 行人权重不符。")
    checksum = digest(path)
    if path.suffix.lower() == ".pt" and (initial == "auto" or trusted_digest != checksum):
        raise ValueError("旧版 .pt 可能包含可执行内容。请在训练窗口手动选择并确认自己生成的权重。")
    return {"path": str(path), "sha256": checksum}


def stage_checkpoint(checkpoint, run):
    """Snapshot the chosen input and compare against the approved bytes before load."""
    path = Path(checkpoint["path"])
    target = run / ("parent" + path.suffix.lower())
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != checkpoint["sha256"]:
        raise ValueError("续训文件已变更，请重新选择权重。")
    with target.open("xb") as stream:
        stream.write(data)
    return target


def save_state(model, path):
    path = Path(path)
    arrays = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    if not all(np.isfinite(a).all() and not a.dtype.hasobject for a in arrays.values()):
        raise ValueError("权重包含异常数值，未启用该版本。")
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as f:
        tmp = Path(f.name)
    try:
        np.savez_compressed(tmp, **arrays)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return digest(path)


def load_state(model, path):
    """Require an exact architecture match. Load arrays only, never pickled objects."""
    import torch

    expected = model.state_dict()
    if path.suffix == ".pt":
        # This is reached only for an explicit, hash-bound legacy migration.
        from ultralytics import YOLO
        old = YOLO(str(path)).model.float()
        if len(old.names) != 1 or old.names.get(0) != "person":
            raise ValueError("需要 Flow26 生成的单类行人 best.pt，无法混合其他类别的模型。")
        state = old.state_dict()
        if not all(torch.isfinite(v).all().item() for v in state.values()):
            raise ValueError("上轮模型包含异常权重。")
    else:
        with zipfile.ZipFile(path) as archive:
            files = archive.infolist()
            if (len(files) != len(expected) or {f.filename for f in files} != {k + ".npy" for k in expected}
                    or sum(f.file_size for f in files) > 100 * 1024**2):
                raise ValueError("权重快照与本版 YOLO26n 行人结构不兼容。")
        state = {}
        with np.load(path, allow_pickle=False) as archive:
            for key, tensor in expected.items():
                values = archive[key]
                if (values.shape != tuple(tensor.shape) or values.dtype != tensor.detach().cpu().numpy().dtype
                        or not np.isfinite(values).all()):
                    raise ValueError(f"权重维度、类型或数值异常：{key}")
                state[key] = torch.from_numpy(values)
    model.load_state_dict(state, strict=True)
