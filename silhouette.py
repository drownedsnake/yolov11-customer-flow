"""Measure approximate bilateral outlines on upright, full-body BGR crops.

The output describes visible boundaries (including clothes and bags), not anatomy.
Use quality as a reliability weight. Missing measurements are all zero.
"""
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
