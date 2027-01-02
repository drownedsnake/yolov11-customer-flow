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
    """Correct matched tracks and return unmatched tracks and a mask of unused boxes."""
    if not tracks or not len(boxes):
        return tracks, np.ones(len(boxes), dtype=bool)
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
    return unmatched, cols < 0


def _remove_unions(data, threshold):
    """Reject a weak proposal spanning two distinct side-by-side detections."""
    if len(data) < 3:
        return data
    # Only compare horizontally separated people. Two vertically stacked
    # detections may just be a torso and legs within a correct full-body box.
    area = (data[:, 2:4] - data[:, :2]).prod(axis=1)
    keep = np.ones(len(data), dtype=bool)
    for i in np.flatnonzero((data[:, 4] >= threshold) & (data[:, 4] < .5)):
        box = data[i]
        overlap = np.maximum(0, np.minimum(data[:, 2:4], box[2:4]) - np.maximum(data[:, :2], box[:2]))
        parts = data[(overlap.prod(axis=1) > .85 * area)
                     & (area >= .25 * area[i]) & (area <= .75 * area[i])
                     & (data[:, 4] >= .5 * box[4])]
        if len(parts) < 2:
            continue
        left = parts[parts[:, 2].argmin()]
        right = parts[parts[:, 0].argmax()]
        y_overlap = min(left[3], right[3]) - max(left[1], right[1])
        if (max(left[4], right[4]) >= threshold
                and left[2] - right[0] < .1 * (box[2] - box[0])
                and y_overlap > .5 * min(left[3] - left[1], right[3] - right[1])):
            keep[i] = False
    return data[keep]


def _new_boxes(data, unused):
    """Suppress nearly contained duplicate proposals only for new identities."""
    if not unused.any() or len(data) < 2:
        return data[unused, :4]
    # Keep every accepted association. Never merge two established tracks
    # when they overlap or use stale predictions to mask a new arrival.
    size = data[:, 2:4] - data[:, :2]
    area = size.prod(axis=1)
    keep = ~unused
    indices = np.flatnonzero(unused)
    for i in indices[np.argsort(-data[indices, 4], kind='stable')]:
        box = data[i]
        # A confident arrival is not vetoed by a weaker previous match.
        if box[4] >= .65:
            keep[i] = True
            continue
        other = np.flatnonzero(keep & ((data[:, 4] < .5) | (box[4] < .5)))
        if len(other):
            rect = data[other, :4]
            overlap = np.maximum(0, np.minimum(rect[:, 2:], box[2:4]) - np.maximum(rect[:, :2], box[:2]))
            small = np.minimum(area[other], area[i])
            large = np.maximum(area[other], area[i])
            edge = np.abs(rect - box[:4])
            aligned = np.minimum(edge[:, :2], edge[:, 2:]) < .1 * np.maximum(size[other], size[i])
            # Require one aligned horizontal and one aligned vertical edge.
            # A small person inside another person's box may be a real arrival.
            if ((overlap.prod(axis=1) > .9 * small) & (small > .3 * large) & aligned.all(axis=1)).any():
                continue
        keep[i] = True
    return data[unused & keep, :4]


class PeopleTracker:
    """One tracker per video. max_age counts consecutive missed processed frames."""

    def __init__(self, confidence=0.25, max_age=30, *, filter_duplicates=True):
        if not 0 < confidence <= 1:
            raise ValueError("confidence must be in (0, 1]")
        if not isinstance(max_age, int) or max_age < 0:
            raise ValueError("max_age must be a nonnegative integer")
        self.confidence = confidence
        self.filter_duplicates = filter_duplicates
        self.max_age = max_age
        self._tracks = []
        self._next_id = 1

    def forget(self, ids):
        """Retire superseded predictions so a recovered track cannot reappear twice."""
        self._tracks = [t for t in self._tracks if t.id not in ids]

    def update(self, detections):
        """Accept N x 5 (xyxy, score). Emit (ID, x1, y1, x2, y2) observations only."""
        data = np.asarray(detections, dtype=np.float32)
        if data.size == 0:
            data = np.empty((0, 5), dtype=np.float32)
        if data.ndim != 2 or data.shape[1] != 5:
            raise ValueError("detections must be an N x 5 array")
        valid = np.isfinite(data).all(axis=1) & (data[:, 2:4] > data[:, :2]).all(axis=1)
        data = data[valid & (data[:, 4] >= min(0.1, self.confidence)) & (data[:, 4] <= 1)]
        if self.filter_duplicates:
            data = _remove_unions(data, self.confidence)
        strong = data[:, 4] >= self.confidence
        candidates = data[strong]
        remaining, unused = _match(self._tracks, candidates[:, :4], min_iou=0.2)
        remaining, _ = _match(remaining, data[~strong, :4], min_iou=0.4)
        for track in remaining:
            track.missed += 1
        self._tracks = [t for t in self._tracks if t.missed <= self.max_age]
        arrivals = _new_boxes(candidates, unused) if self.filter_duplicates else candidates[unused, :4]
        for box in arrivals:
            self._tracks.append(_Track(self._next_id, box))
            self._next_id += 1
        return [(t.id, *t.box.tolist()) for t in self._tracks if not t.missed]
