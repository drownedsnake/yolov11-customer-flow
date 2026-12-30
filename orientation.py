"""Local PP-Human model for camera-relative orientation of person crops."""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from prepare_orientation import BASE, FORMAT

UNKNOWN = (0., 0., 0., .5)
MEAN = np.asarray([.485, .456, .406], dtype=np.float32)
STD = np.asarray([.229, .224, .225], dtype=np.float32)


def _valid(crop):
    if not isinstance(crop, np.ndarray) or crop.ndim != 3 or crop.shape[2] != 3:
        return False
    h, w = crop.shape[:2]
    return (w >= 16 and h >= 36 and .9 <= h / w <= 6 and
            (crop.dtype == np.uint8 or (crop.dtype == np.float32 and np.isfinite(crop).all())))


def preprocess(crops):
    # Official infer_cfg.yml uses RGB, direct 256x192 resize and ImageNet normalization.
    images = np.stack([cv2.resize(crop, (192, 256), interpolation=cv2.INTER_LINEAR) for crop in crops])
    rgb = images[..., ::-1].astype(np.float32) / 255
    return np.ascontiguousarray(((rgb - MEAN) / STD).transpose(0, 3, 1, 2))


class Orientation:
    def __init__(self, path):
        from ort_local import ort

        self.path = Path(path)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
        if self.session.get_modelmeta().custom_metadata_map.get("format") != FORMAT:
            raise ValueError("朝向模型格式不匹配，请使用完整包内的 orientation.onnx。")

    def predict_with_gender(self, crops):
        """One (front, side, back, female) tuple per BGR crop. Independent sigmoid scores."""
        result = [UNKNOWN] * len(crops)
        valid = [i for i, c in enumerate(crops) if _valid(c)]
        for offset in range(0, len(valid), 12):
            ids = valid[offset:offset+12]
            data = preprocess([crops[i] for i in ids])
            scores = self.session.run(["scores"], {"rgb": data})[0]
            for i, s in zip(ids, scores, strict=True):
                if np.isfinite(s).all() and (s >= 0).all() and (s <= 1).all():
                    result[i] = tuple(float(value) for value in s)
        return result

    def predict(self, crops):
        return [s[:3] for s in self.predict_with_gender(crops)]


@lru_cache(maxsize=1)
def _load(path, stamp, size):
    return Orientation(path)


def get_orientation(path=None):
    path = Path(path or BASE).resolve()
    if not path.is_file():
        raise FileNotFoundError("缺少行人朝向模型 orientation.onnx，请使用新版完整包。")
    info = path.stat()
    return _load(path, info.st_mtime_ns, info.st_size)
