"""Frozen visual encoder plus a small locally fitted head for video tracks."""
from functools import lru_cache
from pathlib import Path
import hashlib
import json

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
VISION = ROOT / "models" / "retail-vision.onnx"
HEAD = ROOT / "presets" / "retail-head.json"
SHA = "583fd1110a514667812fee7d684952aaf82a99b959760c8d7dca7e0ab9839299"
URL = ("https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/"
       "6b7c523703ae26e39be4b03774966f8571c7f523/onnx/vision_model_quantized.onnx")
MEAN = np.array([.48145466, .4578275, .40821073], np.float32)
STD = np.array([.26862954, .26130258, .27577711], np.float32)


@lru_cache(maxsize=1)
def vision():
    from ort_local import ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    opts.log_severity_level = 3
    with VISION.open("rb") as model:
        if hashlib.file_digest(model, "sha256").hexdigest() != SHA:
            raise ValueError("视频分类模型校验失败，请重新安装。")
    return ort.InferenceSession(str(VISION), opts, providers=["CPUExecutionProvider"])


def embedding(crop):
    # One crop per call: dynamic INT8 scales must never depend on nearby people.
    h, w = crop.shape[:2]
    scale = 224 / max(h, w)
    crop = cv2.resize(crop, (max(1, round(w * scale)), max(1, round(h * scale))),
                      interpolation=cv2.INTER_CUBIC)
    h, w = crop.shape[:2]
    data = np.zeros((224, 224, 3), np.float32)
    y, x = (224 - h) // 2, (224 - w) // 2
    data[y:y+h, x:x+w] = (crop[:, :, ::-1].astype(np.float32) / 255 - MEAN) / STD
    inputs = np.ascontiguousarray(data.transpose(2, 0, 1)[None])
    out = vision().run(["image_embeds"], {"pixel_values": inputs})[0][0]
    norm = np.linalg.norm(out)
    if out.shape != (512,) or not np.isfinite(norm) or norm <= 0:
        raise ValueError("视频分类特征异常。")
    return out / norm


def upper_crop(image):
    """Use the visible upper region without stretching the crop or inventing detail."""
    return image[:max(1, round(image.shape[0] * .60)), :]


@lru_cache(maxsize=1)
def parameters():
    head = json.loads(HEAD.read_text(encoding="utf8"))
    if head.get("schema") != 2 or head["encoder_sha256"] != SHA or head["positive"] != "male":
        raise ValueError("视频分类参数不匹配，请使用完整安装包。")
    weights = np.asarray([head["weight"], head["upper_weight"]], dtype=np.float64)
    biases = np.asarray([head["bias"], head["upper_bias"]], dtype=np.float64)
    if (weights.shape != (2, 512) or biases.shape != (2,) or
            not np.isfinite(weights).all() or not np.isfinite(biases).all()):
        raise ValueError("视频分类参数不完整，请使用完整安装包。")
    return weights, biases


def logits(images):
    # Both estimates come from one observation. They never count as two votes.
    weights, biases = parameters()
    scores = []
    for image in images:
        full = embedding(image) @ weights[0] + biases[0]
        upper = embedding(upper_crop(image)) @ weights[1] + biases[1]
        scores.append(.75 * full + .25 * upper)
    return np.asarray(scores, np.float64)
