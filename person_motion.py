"""Verify local pedestrian displacement in ordinary fixed-camera footage."""
from collections import deque
import math

import cv2
import numpy as np


def _grid(xs, ys):
    return np.stack(np.meshgrid(xs, ys), axis=-1).reshape(-1, 2).astype(np.float32)


# Stay in the interior of the previous detection to avoid sampling the floor.
_BODY = _grid([.23, .41, .59, .77], [.15, .28, .42, .56, .70])
_BACKGROUND = _grid(np.linspace(.04, .96, 16), np.linspace(.05, .95, 10))


def _flow(before, after, boxes, keys):
    """One sparse LK pass for the camera and all unconfirmed people."""
    background = _BACKGROUND * np.array(before.shape[::-1], np.float32)
    for x, y, w, h in boxes.values():
        background = background[(background[:, 0] < x) | (background[:, 0] > x+w) |
                                (background[:, 1] < y) | (background[:, 1] > y+h)]
    groups = [background]
    for key in keys:
        box = boxes[key]
        groups.append(box[:2] + _BODY * box[2:])
    points = np.concatenate(groups).reshape(-1, 1, 2)
    dest, ok, err = cv2.calcOpticalFlowPyrLK(before, after, points, None,
                                             winSize=(15, 15), maxLevel=3,
                                             minEigThreshold=1e-5)
    delta = (dest - points).reshape(-1, 2)
    valid = (ok.ravel() != 0) & (err.ravel() < 30) & np.isfinite(delta).all(axis=1)
    start = len(background)
    bg = delta[:start][valid[:start]]
    camera = np.median(bg, axis=0) if len(bg) >= 6 else np.zeros(2, np.float32)
    body = {}
    for key in keys:
        end = start + len(_BODY)
        good = delta[start:end][valid[start:end]]
        body[key] = np.median(good, axis=0) - camera if len(good) >= 3 else None
        start = end
    return camera, body


class MovementFilter:
    """Keep one reduced frame and up to three seconds of evidence per candidate."""

    def __init__(self, rate):
        self.limit = max(5, min(90, round(rate * 3)))
        self.previous = None
        self.index = None
        self.boxes = {}
        self.history = {}
        self.offset = np.zeros(2, np.float64)

    @staticmethod
    def _moving(history, height):
        # Compare endpoints instead of summing noisy absolute displacements.
        # A single jump, a drifting detector on a poster, or a moving arm
        # without sustained translation is insufficient.
        if len(history) < 3:
            return False
        x, y, u, v, supported = history[-1]
        distance = max(4., .12 * height)
        for a, b, p, q, n in history:
            if supported - n < 2:
                break
            dx, dy = x-a, y-b
            span = math.hypot(dx, dy)
            if span < max(4., .07 * height):
                continue
            # For short travel, require three agreeing steps and stronger flow.
            projection = (u-p)*dx + (v-q)*dy
            if span < distance and (supported-n < 3 or projection < .55*span**2):
                continue
            if projection < .3 * span**2:
                continue
            # A jump preceded by a tiny wobble has no intermediate position.
            # Require both the detection and the texture to pass through one.
            for mx, my, mu, mv, count in reversed(history):
                if count <= n:
                    break
                if (.15*span**2 <= (mx-a)*dx + (my-b)*dy <= .85*span**2 and
                        .15*projection <= (mu-p)*dx + (mv-q)*dy <= .85*projection):
                    return True
        return False

    def step(self, frame, tracks, candidates, index):
        """Return newly confirmed IDs. Forget tentative motion across gaps and ROI exits."""
        if not candidates:
            self.previous, self.boxes, self.history = None, {}, {}
            return set()
        h, w = frame.shape[:2]
        scale = min(1., 720/max(h, w))
        if scale < 1:
            frame = cv2.resize(frame, (max(1, round(w*scale)), max(1, round(h*scale))),
                               interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        boxes = {key: np.array((a, b, c-a, d-b), np.float32) * scale
                 for key, a, b, c, d in tracks}
        if self.previous is None or self.index + 1 != index or gray.shape != self.previous.shape:
            self.history.clear()
            self.offset.fill(0)
        keys = candidates.intersection(self.history)
        if keys:
            camera, shifts = _flow(self.previous, gray, self.boxes, keys)
            self.offset += camera
        histories, moved = {}, set()
        for key in candidates:
            box = boxes[key]
            x, y = box[:2] + .5*box[2:] - self.offset
            if key in keys:
                history = self.history[key]
                last_x, last_y, u, v, n = history[-1]
                shift = shifts[key]
                if shift is not None:
                    du, dv = map(float, shift)
                    if (x-last_x)*du + (y-last_y)*dv > .025:
                        n += 1
                    u, v = u+du, v+dv
            else:
                history = deque(maxlen=self.limit)
                u = v = n = 0
            history.append((x, y, u, v, n))
            if self._moving(history, box[3]):
                moved.add(key)
            else:
                histories[key] = history
        self.index, self.previous, self.boxes, self.history = index, gray, boxes, histories
        return moved
