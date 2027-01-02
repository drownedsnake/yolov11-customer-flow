"""Short-lived, within-clip recovery of already counted moving tracks.

No cross-video identity database. Only compare non-overlapping fragments with
plausible travel and reject ambiguous or simultaneous matches.
"""
from collections import deque
from dataclasses import dataclass
from functools import cached_property
import math

import cv2
import numpy as np


@dataclass
class _Sample:
    frame: int
    x: float
    y: float
    width: float
    height: float
    boundary: bool
    image: np.ndarray

    @cached_property
    def colors(self):
        patch = self.image[8:55, 8:32]
        lab = cv2.cvtColor(patch, cv2.COLOR_BGR2Lab)
        histograms = []
        for data, bins, limits in ((patch, [4, 4, 8], [0, 256]*3),
                                   (lab, [8, 4, 4], [0, 256, 80, 176, 80, 176])):
            hist = cv2.calcHist([data], [0, 1, 2], None, bins, limits).ravel()
            histograms.append(np.sqrt(hist / max(1., hist.sum())))
        return np.concatenate(histograms) / math.sqrt(2.)

    @cached_property
    def visual(self):
        # Use the bundled image encoder only for a plausible longer gap.
        # No gender, face, or orientation scores participate in recovery.
        from retail_head import embedding
        return embedding(self.image)


class Trail:
    def __init__(self, key, start):
        self.key = key
        self.start = start
        self.samples = deque(maxlen=6)
        self.body_seen = False
        self.head = []
        self.confirmed = None

    def observe(self, frame, item, index):
        h, w = frame.shape[:2]
        _, a, b, c, d = item
        margin = max(1., min(h, w)*.005)
        # A narrow strip along the bottom may be just a head turning.
        if h-d > margin or d-b >= .65*(c-a):
            self.body_seen = True
        if not self.body_seen:
            return
        x, y = max(0, round(a)), max(0, round(b))
        r, s = min(w, round(c)), min(h, round(d))
        if r-x < 12 or s-y < 20:
            return
        crop = cv2.resize(frame[y:s, x:r], (40, 68), interpolation=cv2.INTER_AREA)
        self.samples.append(_Sample(index, (a+c)/2, (b+d)/2, c-a, d-b,
                                    min(a, b, w-c, h-d) <= margin, crop))
        if self.start <= 7 and len(self.head) < 3:
            self.head.append(self.samples[-1])


def _likeness(previous, current, field):
    before = np.stack([getattr(p, field) for p in previous])
    after = np.stack([getattr(p, field) for p in current])
    # Each new view has to find support in the last few old views. One
    # accidental frame match is insufficient to drive the average.
    return float(np.mean(np.max(after @ before.T, axis=1)))


def _candidate(old, new, rate):
    before, after = old.samples, list(new.samples)[:3]
    if len(before) < 3 or len(after) < 3:
        return None
    return score_pair(before, after, (new.start-before[-1].frame-1)/rate)


def score_pair(before, after, elapsed):
    """Shared gates for occlusions inside a clip or across a verified seam."""
    last, first = before[-1], after[0]
    if not 0 <= elapsed <= 4:
        return None
    # Compare to recent size rather than a suddenly truncated final frame.
    height = float(np.median([p.height for p in list(before)[-3:]]))
    if last.boundary or first.boundary:
        # A single abruptly clipped detection can send the tracker off in
        # the wrong direction. Check continuity against the preceding box.
        # A true departure or return through an edge stays a separate visit.
        reliable = before[-2]
        if (elapsed != 0 or last.height > .65*height
                or abs(first.x - reliable.x) > .35*reliable.width
                or abs(first.y - reliable.y) > .25*reliable.height
                or not .65 <= first.height/reliable.height <= 1.55):
            return None
        colors = _likeness(before, after, 'colors')
        return colors if colors >= .90 else None
    scale = max(height, first.height)
    if scale > 2.4 * min(height, first.height):
        return None
    dx, dy = first.x - last.x, first.y - last.y
    distance = math.hypot(dx, dy) / scale
    if distance > min(3.25, .75 + 1.8*elapsed):
        return None
    # Reject an implausible jump behind the outgoing trajectory. A nearby
    # shopper turning back around an obstacle is still possible.
    vx = last.x - before[0].x
    vy = last.y - before[0].y
    if distance > .8 and vx*dx + vy*dy < -.35 * math.hypot(vx, vy) * distance * scale:
        return None
    colors = _likeness(before, after, 'colors')
    if colors < .80:
        return None
    if elapsed <= 1 and distance <= 1.3:
        return colors if colors >= .85 else None
    # In a partial source checkout skip long-gap recovery if the optional
    # image encoder has not been prepared. The Windows installer bundles it.
    from retail_head import VISION
    if not VISION.is_file():
        return None
    visual = _likeness(before, after, 'visual')
    if visual < .90:
        return None
    return (colors + visual) / 2


def match_fragments(previous, arrivals, rate):
    """Select unambiguous pairs; never consume a previous track twice."""
    pairs = []
    for key, trail in arrivals.items():
        for prior, old in previous.items():
            score = _candidate(old, trail, rate)
            if score is not None:
                pairs.append((score, key, prior))
    return [(key, prior) for score, key, prior in pairs
            if not any((a == key or b == prior) and (a, b) != (key, prior) and s >= score-.06
                       for s, a, b in pairs)]
