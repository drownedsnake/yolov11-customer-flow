"""Local, network-free inference for a YOLO detector with person at class 0."""

import ast
import os
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from ort_local import ort, prepare_cuda

from prepare_model import DEFAULT_MODEL as LIGHT_MODEL


# prepare_model builds the lightweight single-class head. The bundled standard
# detector is exported separately by prepare_alternates.export_yolo.
DEFAULT_MODEL = LIGHT_MODEL.with_name("yolo26s.onnx")
BUILTIN_NAMES = {DEFAULT_MODEL: "YOLO26s", LIGHT_MODEL: "YOLO26n"}


def detector_name(weights=None):
    path = Path(weights or DEFAULT_MODEL)
    return BUILTIN_NAMES.get(path, path.name)


def letterbox(frame, width, height):
    h, w = frame.shape[:2]
    scale = min(width / w, height / h)
    rw, rh = max(1, round(w * scale)), max(1, round(h * scale))
    left, top = (width - rw) // 2, (height - rh) // 2
    padded = np.full((height, width, 3), 114, dtype=np.uint8)
    padded[top:top+rh, left:left+rw] = cv2.resize(frame, (rw, rh))
    tensor = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32)
    tensor /= 255
    return tensor, (left, top, rw / w, rh / h)


def decode(output, transform, frame_shape, threshold):
    """Accept raw (1,5|84,N) in cxcywh or decoded (1,N,6) in xyxy."""
    pred = output[0]
    if pred.shape[1] == 6:
        det = pred[(pred[:, 5] == 0) & (pred[:, 4] >= threshold), :5].copy()
    else:
        det = pred[:5, pred[4] >= threshold].T.copy()
        det[:, :2] -= det[:, 2:4] * 0.5
        det[:, 2:4] += det[:, :2]
    h, w = frame_shape[:2]
    left, top, sx, sy = transform
    det[:, [0, 2]] = ((det[:, [0, 2]] - left) / sx).clip(0, w)
    det[:, [1, 3]] = ((det[:, [1, 3]] - top) / sy).clip(0, h)
    det = det[np.isfinite(det).all(axis=1) & (det[:, 2:4] > det[:, :2]).all(axis=1)]
    if not len(det) or pred.shape[1] == 6:
        return det
    xywh = det[:, :4].copy()
    xywh[:, 2:] -= xywh[:, :2]
    keep = cv2.dnn.NMSBoxes(xywh.tolist(), det[:, 4].tolist(), 0.0, 0.6)
    return det[np.asarray(keep, dtype=int).ravel()[:300]]


class Detector:
    def __init__(self, path, device, *, profile_prefix=None):
        if device not in {"cpu", "cuda"}:
            raise ValueError("运算设备请选择 CPU 或 CUDA。")
        providers = ["CPUExecutionProvider"]
        if device == "cuda":
            prepare_cuda()
            providers.insert(0, "CUDAExecutionProvider")
        options = ort.SessionOptions()
        options.intra_op_num_threads = int(os.environ.get("FLOW26_THREADS", min(4, os.cpu_count() or 1)))
        if profile_prefix is not None:
            options.enable_profiling = True
            options.profile_file_prefix = str(profile_prefix)
        self.session = ort.InferenceSession(str(path), sess_options=options, providers=providers)
        if self.session.get_providers()[:1] != providers[:1]:
            raise RuntimeError("CUDA 初始化失败，请检查驱动、CUDA 和 cuDNN，或选择 CPU。")
        if device == "cuda":
            self.session.disable_fallback()
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1 or inputs[0].type != "tensor(float)":
            raise ValueError("只支持单输入、单输出的 FP32 YOLO 检测模型。")
        shape, out = inputs[0].shape, outputs[0].shape
        if (len(shape) != 4 or shape[:2] != [1, 3] or
                not all(isinstance(v, int) and v > 0 for v in shape[2:]) or
                len(out) != 3 or out[0] != 1 or not (out[1] in (5, 84) or out[2] == 6)):
            raise ValueError(f"不支持该模型的输入/输出尺寸 {shape} → {out}，请使用固定尺寸 YOLO 检测模型。")
        meta = self.session.get_modelmeta().custom_metadata_map
        if meta.get("task", "detect") != "detect":
            raise ValueError("请使用目标检测模型。")
        if "names" in meta:
            names = ast.literal_eval(meta["names"])
            name = names.get(0, names.get("0")) if isinstance(names, dict) else names[0]
            if str(name).lower() not in {"person", "pedestrian", "people", "human", "人", "行人"}:
                raise ValueError("此模型的类别 0 并非行人。")
        self.name = inputs[0].name
        self.height, self.width = shape[2:]

    def detect(self, frame, threshold):
        tensor, transform = letterbox(frame, self.width, self.height)
        output = self.session.run(None, {self.name: tensor})[0]
        return decode(output, transform, frame.shape, threshold)


@lru_cache(maxsize=1)
def _load(path, device, mtime_ns, size):
    return Detector(path, device)


def get_detector(weights=None, device="cpu"):
    path = Path(weights or DEFAULT_MODEL).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"找不到行人检测模型 {path}。请恢复对应的模型文件，或选择本地 ONNX 文件。")
    info = path.stat()
    return _load(path, device, info.st_mtime_ns, info.st_size)
