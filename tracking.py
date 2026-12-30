"""Short-term person tracking with two-stage, global IoU association."""

import lap
import numpy as np


class _Track:
    def __init__(self, track_id, box):
        self.id = track_id
        self.box = box.copy()
        self.velocity = None
        self.missed = 0

    def predict(self):
        if self.velocity is None:
            return self.box
        return self.box + self.velocity * (self.missed + 1)

    def observe(self, box):
        # Smooth center motion in pixels per processed frame. Changes in box
        # size during an occlusion should not extrapolate into negative sizes.
        shift = (box - self.box).reshape(2, 2).mean(axis=0) / (self.missed + 1)
        velocity = np.tile(shift, 2)
        if self.velocity is not None:
            velocity = 0.6 * velocity + 0.4 * self.velocity
        self.velocity = velocity
        self.box = box.copy()
        self.missed = 0


def _match(tracks, boxes, min_iou):
    """Correct matched tracks and return the unused tracks and detections."""
    if not tracks or not len(boxes):
        return tracks, boxes
    predicted = np.stack([track.predict() for track in tracks])
    left_top = np.maximum(predicted[:, None, :2], boxes[:, :2])
    right_bottom = np.minimum(predicted[:, None, 2:], boxes[:, 2:])
    intersection = np.maximum(right_bottom - left_top, 0).prod(axis=2)
    areas = (predicted[:, 2:] - predicted[:, :2]).prod(axis=1)
    box_areas = (boxes[:, 2:] - boxes[:, :2]).prod(axis=1)
    iou = intersection / (areas[:, None] + box_areas - intersection)
    # Prefer a recently observed track over a stale one at similar overlap.
    penalty = np.array([min(0.04 * t.missed, 0.24) for t in tracks])
    rows, cols = lap.lapjv(
        1.0 - iou + penalty[:, None], extend_cost=True,
        cost_limit=1.0 - min_iou, return_cost=False,
    )
    unmatched = []
    for track, col in zip(tracks, rows):
        if col < 0:
            unmatched.append(track)
        else:
            track.observe(boxes[col])
    return unmatched, boxes[cols < 0]


class PeopleTracker:
    """One tracker per video. max_age counts consecutive missed processed frames."""

    def __init__(self, confidence=0.25, max_age=30):
        if not 0 < confidence <= 1:
            raise ValueError("confidence must be in (0, 1]")
        if not isinstance(max_age, int) or max_age < 0:
            raise ValueError("max_age must be a nonnegative integer")
        self.confidence = confidence
        self.max_age = max_age
        self._tracks = []
        self._next_id = 1

    def update(self, detections):
        """Accept N x 5 (xyxy, score). Emit (ID, x1, y1, x2, y2) observations only."""
        data = np.asarray(detections, dtype=np.float32)
        if data.size == 0:
            data = np.empty((0, 5), dtype=np.float32)
        if data.ndim != 2 or data.shape[1] != 5:
            raise ValueError("detections must be an N x 5 array")
        valid = np.isfinite(data).all(axis=1) & (data[:, 2:4] > data[:, :2]).all(axis=1)
        data = data[valid & (data[:, 4] >= min(0.1, self.confidence)) & (data[:, 4] <= 1)]
        strong = data[:, 4] >= self.confidence
        remaining, new_boxes = _match(self._tracks, data[strong, :4], min_iou=0.2)
        remaining, _ = _match(remaining, data[~strong, :4], min_iou=0.4)
        for track in remaining:
            track.missed += 1
        self._tracks = [t for t in self._tracks if t.missed <= self.max_age]
        for box in new_boxes:
            self._tracks.append(_Track(self._next_id, box))
            self._next_id += 1
        return [(t.id, *t.box.tolist()) for t in self._tracks if not t.missed]
