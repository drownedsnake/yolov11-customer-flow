"""Supporting cues for PP-Human. Hair extent is measured only in usable masks."""
from functools import lru_cache
import json
from pathlib import Path
import hashlib

import cv2
import numpy as np
import silhouette

ROOT = Path(__file__).resolve().parent
PARTS = ROOT / "models" / "parts.onnx"
PARTS_SHA = "35ec1ecd9ee7f85073c99c00020b7f6751b69506eeacf683bc8665f6117f85b0"
PARTS_URL = ("https://huggingface.co/senty-au/selfie_multiclass_256x256-ONNX/resolve/"
             "6db8421a7150ac20558f2c24675078eb3a1a04d0/onnx/model.onnx")
HAIR_NAMES = ("mask_quality", "vertical_extent", "below_neck")
MISSING = (0., 0., 0.)


@lru_cache(maxsize=1)
def parts_model():
    from ort_local import ort
    blob = PARTS.read_bytes()
    if hashlib.sha256(blob).hexdigest() != PARTS_SHA:
        raise ValueError("头发分割模型校验失败，请重新安装。")
    opt = ort.SessionOptions()
    opt.log_severity_level = 3
    opt.intra_op_num_threads = opt.inter_op_num_threads = 1
    return ort.InferenceSession(blob, sess_options=opt, providers=["CPUExecutionProvider"])


def measure(logits, height_fraction):
    """Approximate visible hair extent relative to a whole person, never a physical length."""
    # Reduce to 64 x 64. Reject tiny, off-centre, cut-off or ambiguous components.
    scores = cv2.resize(logits, (64, 64), interpolation=cv2.INTER_LINEAR)
    probs = np.exp(scores - scores.max(axis=2, keepdims=True))
    probs /= probs.sum(axis=2, keepdims=True)
    hair = probs[:, :, 1]
    mask = (hair > .65).astype('uint8')
    n, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    if n == 1:
        return MISSING
    main = 1 + int(np.argmax(stats[1:, 4]))
    x, y, w, h, area = stats[main]
    if (not 48 <= area <= 1600 or abs(centers[main, 0]-32) > 16 or y > 22
            or x < 1 or x+w > 63 or y+h > 62 or h < 6 or area < mask.sum()*.65):
        return MISSING
    # Clothing/body must be visible below the head. Missing hair is not short hair.
    if (probs[32:, 16:48, 2:5].sum(axis=2) > .65).mean() < .22:
        return MISSING
    region = labels == main
    rows = np.nonzero(region)[0]
    high, low = np.percentile(rows, [2, 98])
    extent = (low-high+1)*height_fraction/64
    below = float(np.mean((rows-high)*height_fraction/64 > .145))
    quality = min(1., float(area)/140) * float(hair[region].mean())
    return quality, float(extent), below


def hair_features(crop):
    h, w = crop.shape[:2]
    if h < 80 or w < 30 or not 1.5 <= h/w <= 4.8:
        return MISSING
    size = round(.32*h)
    width = min(w, size)
    left = (w-width)//2
    patch = cv2.resize(crop[:size, left:left+width], (256, 256))
    pad = round(size*.1)
    patch = cv2.copyMakeBorder(patch, round(256*pad/size), 0, 0, 0, cv2.BORDER_REPLICATE)
    patch = cv2.resize(patch, (256, 256))
    # Original LiteRT model metadata contains mean = std = 127.5.
    rgb = np.ascontiguousarray(patch[None, :, :, ::-1], np.float32)/127.5 - 1
    logits = parts_model().run(["Identity"], {"input_29": rgb})[0][0]
    return measure(logits, (size+pad)/h)


def head_crop(image):
    # A second view emphasises visible hair, head, shoulders and the upper garment.
    h, w = image.shape[:2]
    return image[:max(1, round(h*.48)), w//10:w-w//10]


PRESET = ROOT / 'presets' / 'appearance-cues.json'


@lru_cache(maxsize=1)
def parameters():
    meta = json.loads(PRESET.read_text(encoding='utf8'))
    if meta['schema'] != 1 or meta['shape_names'] != list(silhouette.NAMES[1:]):
        raise ValueError("轮廓特征版本不一致，请检查安装包。")
    p = {}
    for name, size in (('mean',8), ('scale',8), ('shape',8), ('upper',1280),
                       ('upper_bias',1), ('intercept',1)):
        array = np.asarray(meta[name], np.float64)
        if array.shape != (size,) or not np.isfinite(array).all():
            raise ValueError("轮廓参数无效，请检查安装包。")
        p[name] = array if size > 1 else float(array[0])
    if (p['scale'] <= 0).any():
        raise ValueError("轮廓特征缩放系数无效。")
    return p


def combine(base, mirror, shape, upper, hair, params):
    """Mix only within one observation. No batch counts, quotas or length-to-label rule."""
    x = np.clip((float(base) + float(mirror)) * .5, 1.e-6, 1-1.e-6)
    logit = np.log(x / (1-x))
    if shape[0] > 0:
        z = np.clip((shape[1:] - params['mean']) / params['scale'], -3, 3)
        logit += .5 * np.clip(shape[0] * (z @ params['shape']), -.35, .35)
    # Hair coverage can strengthen a contrary upper-body reading a little,
    # never give the direction of a vote. A missing mask contributes zero.
    quality, extent, _ = hair
    coverage = quality * np.clip((extent - .075) / .10, 0., 1.)
    logit += .05 * np.clip(upper, -3., 3.) * (1 + coverage)
    logit += .5 * params['intercept']
    return float(1/(1+np.exp(-logit)))


def refine(model, images, scores):
    """Only the bundled classifier uses this calibrated second pass."""
    params = parameters()
    result = np.array(scores, dtype=np.float64, copy=True)
    ids = np.flatnonzero((result > .02) & (result < .98))
    if not len(ids):
        return result
    mirror = model.run([cv2.flip(images[i], 1) for i in ids]).ravel()
    selected = [i for i in ids if .08 < result[i] < .92]
    readings = {}
    if selected:
        vectors = model.run([head_crop(images[i]) for i in selected], 'features')
        readings = dict(zip(selected, vectors.reshape(-1,1280) @ params['upper'] + params['upper_bias'], strict=True))
    for i, flipped in zip(ids, mirror, strict=True):
        upper = readings.get(i, 0.)
        if not np.isfinite(upper) or not 0 <= flipped <= 1:
            result[i] = .5
            continue
        hair = MISSING
        if upper * (float(result[i]) + float(flipped) - 1) < 0:
            hair = hair_features(images[i])
        result[i] = combine(result[i], flipped, silhouette.features(images[i]), upper, hair, params)
    return result


def video_readings(model, images):
    """Appearance estimates on the same crop, before quality adjustment."""
    from attributes import BASE, EXTRA, get_classifier
    primary = refine(model, images, model.run(images).ravel())
    scores = np.column_stack([primary, get_classifier(BASE).run(images).ravel(),
                              get_classifier(EXTRA).run(images).ravel()])
    if not np.isfinite(scores).all() or scores.min() < 0 or scores.max() > 1:
        raise ValueError("行人属性模型输出异常。")
    bounded = np.clip(scores, .01, .99)
    from retail_head import logits
    return np.column_stack((np.log(bounded / (1-bounded)), logits(images)))


class VideoEvidence:
    """Retain the three clearest observations, never the underlying pixels."""
    # Relative logit weights for PP-Human, Intel 0230 and 0238. They are
    # identical for both labels. Never consult the batch's running totals.
    coefficients = np.array([.5, .25, .5])

    def __init__(self):
        self.best = []
        self.views = silhouette.ViewEvidence()
        self.refreshes = 0

    def _replace_tie(self, priority, point):
        # Quality saturates on nearby subjects. Spread equally sharp observations
        # across time instead of keeping frames 1, 2, 3 for the whole track.
        if (len(self.best) != 3 or priority != self.best[-1][0] or self.refreshes >= 6
                or not isinstance(point, tuple) or not all(isinstance(b[3], tuple) for b in self.best)):
            return None
        times = [b[3][0] for b in self.best]
        if point[0] <= max(times):
            return None
        def distance(frames):
            a, b, c = sorted(frames)
            return min(b-a, c-b), c-a
        gap, span = distance(times)
        if point[0] - max(times) < max(2, span / 2):
            return None
        options = [(distance(times[:i] + times[i+1:] + [point[0]]), i)
                   for i, sample in enumerate(self.best) if sample[0] == priority]
        best, index = max(options)
        return index if best > (gap, span) else None

    def accepts(self, priority, width, point=None):
        return width >= 20 and priority > 0 and (len(self.best) < 3 or priority > self.best[-1][0]
                                                 or self._replace_tie(priority, point) is not None)

    def add(self, priority, width, completeness, logits, point=None):
        confidence = completeness * min(1., width/48)
        replace = self._replace_tie(priority, point)
        if replace is not None:
            self.best.pop(replace)
            self.refreshes += 1
        self.best.append((priority, confidence, logits, point))
        self.best.sort(key=lambda row: -row[0])
        del self.best[3:]

    def estimate(self, minimum, threshold):
        if len(self.best) < minimum:
            return "unknown", 0., None
        priority, reliability, scores, points = zip(*self.best)
        weights = np.square(priority)
        logits = np.asarray(scores)
        mean = np.average(logits, axis=0, weights=weights)
        # Compare the two independently calibrated systems. A single old
        # head disagreeing with the other three no longer vetoes the track.
        original = logits[:, :3] @ self.coefficients
        if logits.shape[1] == 4:
            systems = (mean[:3] @ self.coefficients, mean[3])
            votes = .25 * original + logits[:, 3]
        else:
            systems, votes = mean, original
        combined = float(np.average(votes, weights=weights))
        agree = (votes > 0) == (combined > 0)
        if (not np.isfinite(mean).all() or combined == 0 or agree.sum()*2 <= len(agree)
                or (min(systems) < -2 and max(systems) > 2)):
            return "unknown", 0., None
        supported = combined + self.views.support()
        if supported * combined <= 0:
            return "unknown", 0., None
        score = .5 + (1/(1+np.exp(-abs(supported)))-.5)*np.average(reliability, weights=weights)
        if score < threshold:
            return "unknown", 0., None
        return "male" if combined > 0 else "female", float(score), points[int(np.argmax(agree))]
