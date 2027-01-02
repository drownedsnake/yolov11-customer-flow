"""Measure approximate bilateral outlines on upright, full-body BGR crops.

The output describes visible boundaries (including clothes and bags), not anatomy.
Use quality as a reliability weight. Missing measurements are all zero.
"""
from functools import lru_cache
import json
from pathlib import Path

import cv2
import numpy as np

NAMES = ("quality", "box_aspect", "head", "neck", "shoulder", "waist", "hip",
         "head_shoulder", "waist_hip")

# Sample five vertical bands on a 48 x 96 grid. A broad position prior
# discourages centre seams and background poles without fixing the widths.
_ROWS = np.array([[5, 7, 9, 11, 13], [14, 15, 16, 17, 18], [20, 22, 24, 26, 28],
                  [34, 36, 38, 40, 42], [45, 47, 49, 51, 53]])
_X = np.arange(1, 23, dtype=np.float32)
_PRIOR = np.array([15, 14, 6, 7, 7], np.float32)[:, None, None, None]
_WEIGHT = np.exp(-.5 * ((_X - _PRIOR) / 7) ** 2)


def features(crop):
    """Return float32 widths relative to the box, aspect w/h and width ratios."""
    missing = np.zeros(len(NAMES), np.float32)
    if not isinstance(crop, np.ndarray) or crop.ndim != 3 or crop.shape[2] != 3:
        return missing
    h, w = crop.shape[:2]
    if w < 20 or h < 56 or not 1.25 <= h / w <= 5:
        return missing
    if crop.dtype != np.uint8 and (crop.dtype != np.float32 or not 0 <= crop.min() <= crop.max() <= 255):
        return missing

    # Use colour contrast to retain edges between equally bright surfaces.
    top = cv2.resize(crop[:round(h * .625)], (48, 60), interpolation=cv2.INTER_AREA)
    gx = cv2.Sobel(top, cv2.CV_32F, 1, 0, scale=.25)
    edge = cv2.blur(np.abs(gx).max(axis=2), (3, 5))
    bands = edge[_ROWS]
    sides = np.stack((bands[..., 1:23], bands[..., -2:-24:-1]), axis=2)
    weighted = sides * _WEIGHT
    idx = weighted.argmax(axis=-1)
    peak = np.take_along_axis(sides, idx[..., None], axis=-1)[..., 0]
    # A persistent ridge must stand out from texture, on both sides.
    strength = np.clip((peak - 1.32 * sides.mean(axis=-1) - 5) / 30, 0, 1)
    offsets = np.median(idx, axis=1)
    support = (strength * (abs(idx - offsets[:, None]) <= 3)).mean(axis=1)
    confidence = support.min(axis=1)
    quality = float(confidence.mean())
    widths = (46 - offsets.sum(axis=1)) / 48
    head, neck, shoulder, waist, hip = widths
    if (quality < .22 or confidence[:2].max() < .12 or confidence[2:].max() < .20
            or head < .12 or min(shoulder, waist, hip) < .22
            or shoulder - head < .06):
        return missing
    return np.array([quality, w / h, head, neck, shoulder, waist, hip,
                     head / shoulder, waist / hip], np.float32)


ROOT = Path(__file__).resolve().parent
OUTLINE = ROOT / "models" / "outline.onnx"
PRESET = ROOT / "presets" / "three-views.json"
VIEWS = ("front", "side", "back")


@lru_cache(maxsize=1)
def segmenter():
    from ort_local import ort
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = opt.inter_op_num_threads = 1
    opt.log_severity_level = 3
    return ort.InferenceSession(str(OUTLINE), opt, providers=["CPUExecutionProvider"])


def _letterbox(crop, height, width):
    h, w = crop.shape[:2]
    scale = min(height/h, width/w)
    hh, ww = max(1, round(h*scale)), max(1, round(w*scale))
    x, y = (width-ww)//2, (height-hh)//2
    return cv2.resize(crop, (ww, hh)), (slice(y, y+hh), slice(x, x+ww))


def person_mask(crop):
    """Estimate the visible central instance, returning a binary mask or None."""
    if (not isinstance(crop, np.ndarray) or crop.ndim != 3 or crop.shape[2] != 3
            or crop.dtype != np.uint8):
        return None
    h, w = crop.shape[:2]
    if h < 36 or w < 16 or not .9 <= h/w <= 6:
        return None
    from appearance_cues import parts_model
    resized, region = _letterbox(crop, 384, 256)
    hh, ww = resized.shape[:2]
    data = np.full((384, 256, 3), 114, dtype=np.uint8)
    data[region] = resized
    rgb = np.ascontiguousarray(data[..., ::-1].transpose(2, 0, 1)[None], np.float32)/255
    boxes, proto = segmenter().run(None, {"images": rgb})
    b = boxes[0]
    cx, cy, bw, bh = b[:4]
    # Prefer the central full-height person over a confidently detected neighbour.
    center = np.exp(-3*((cx-128)/ww)**2 - 3*((cy-192)/hh)**2)
    fit = b[4] * np.clip(bh/hh, 0, 1) * np.clip(bw/ww, 0, 1) * center
    i = int(np.argmax(fit))
    if not np.isfinite(fit[i]) or fit[i] < .08:
        return None
    coarse = np.einsum('i,ihw->hw', b[-32:, i], proto[0])
    coarse = cv2.resize(cv2.resize(coarse, (256, 384))[region], (w, h))
    # The second pass refines uncertain boundary pixels. A second person's
    # semantic mask cannot override high-confidence instance background.
    resized, region = _letterbox(crop, 256, 256)
    y, x = region
    patch = cv2.copyMakeBorder(resized, y.start, 256-y.stop, x.start, 256-x.stop,
                               cv2.BORDER_REPLICATE)
    rgb = np.ascontiguousarray(patch[None, :, :, ::-1], np.float32)/127.5 - 1
    scores = parts_model().run(["Identity"], {"input_29": rgb})[0][0]
    prob = np.exp(scores - scores.max(axis=2, keepdims=True))
    fg = 1 - prob[:, :, 0]/prob.sum(axis=2)
    mask = (coarse + 3*(cv2.resize(fg[region], (w, h)) - .5) > 0).astype(np.uint8)
    n, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    if n <= 1:
        return None
    selected = 1 + int(np.argmax(stats[1:, 4] * np.exp(-3*(centers[1:, 0]/w-.5)**2)))
    if stats[selected, 4] < .06*w*h or stats[selected, 3] < .4*h:
        return None
    return (labels == selected).astype(np.uint8)


def widths(mask):
    """Median horizontal extent of the five visible bands, in box-width units."""
    h, w = mask.shape
    rows = np.floor((_ROWS + .5) * round(h*.625) / 60).astype(int)
    strips = mask[rows] > 0
    span = w - strips.argmax(axis=-1) - strips[..., ::-1].argmax(axis=-1)
    span[~strips.any(axis=-1)] = 0
    return np.median(span, axis=1) / w


def outline_vector(crop):
    mask = person_mask(crop)
    if mask is None:
        return None
    h, w = mask.shape
    head, neck, shoulder, waist, hip = widths(mask)
    if (min(head, neck) < .06 or min(shoulder, waist, hip) < .15 or
            mask.any(axis=1).sum() < .72*h):
        return None
    return np.array([w/h, head, neck, shoulder, waist, hip, head/shoulder, waist/hip])


@lru_cache(maxsize=1)
def view_parameters():
    saved = json.loads(PRESET.read_text(encoding="utf8"))
    if saved["columns"] != list(NAMES[1:]):
        raise ValueError("三视图轮廓特征顺序不匹配。")
    params = {}
    for view in VIEWS:
        entry = saved[view]
        mean, scale, weight = (np.asarray(entry[k], dtype=float) for k in ("mean", "scale", "weight"))
        bias = float(entry["bias"])
        if (any(a.shape != (8,) or not np.isfinite(a).all() for a in (mean, scale, weight))
                or not np.isfinite(bias) or (scale <= 0).any()):
            raise ValueError("三视图参数无效，请检查安装包。")
        params[view] = mean, scale, weight, bias
    return params


def shape_score(vector, view):
    mean, scale, weight, bias = view_parameters()[view]
    return float(np.clip((vector-mean)/scale, -3, 3) @ weight + bias)


class ViewEvidence:
    """Best usable observation per distinct view, irrespective of time in view."""
    def __init__(self):
        self.values = {}

    def observe(self, crop, pose, priority):
        if (priority < .30 or crop.shape[1] < 24 or crop.shape[0] < 56
                or not all(0 <= p <= 1 for p in pose)):
            return
        best, second = sorted(range(3), key=lambda i: pose[i], reverse=True)[:2]
        if pose[best] < .60 or pose[best] - pose[second] < .15:
            return
        key = VIEWS[best]
        confidence = priority * pose[best]
        # A nearly identical later observation should not trigger inference again.
        if confidence <= self.values.get(key, (0.,))[0] * 1.12:
            return
        vector = outline_vector(crop)
        if vector is not None:
            self.values[key] = (confidence, shape_score(vector, key))

    def support(self):
        if not self.values:
            return 0.
        # Occlusion, clothing and bags affect measured widths. A silhouette
        # is weak evidence only, and cannot create an estimate on its own.
        pairs = list(self.values.values())
        return .25 * sum(q * np.clip(s, -1., 1.) for q, s in pairs)/len(pairs)
