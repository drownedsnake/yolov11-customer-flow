"""Only join moving track fragments at an explicitly continuous clip boundary."""
from dataclasses import dataclass
import math

import cv2
import numpy as np

from clip_time import contiguous
from track_recovery import score_pair


@dataclass
class _Tip:
    x: float
    y: float
    height: float
    width: float
    colors: np.ndarray
    velocity: tuple
    frames_away: int
    origin: float
    threshold: float
    position: float


def _tip(samples, track, front, gap):
    first, last = samples[0], samples[-1]
    endpoint = first if front else last
    age = max(1, last.frame-first.frame)
    velocity = (last.x-first.x)/age, (last.y-first.y)/age
    return _Tip(endpoint.x, endpoint.y, endpoint.height, endpoint.width,
                np.stack([s.colors for s in samples]), velocity, gap,
                track.origin, track.min_motion, track.position)


class ClipEdges:
    """Keep small in-memory scene and track summaries only until batch reconciliation."""
    def __init__(self, rate):
        self.rate = rate
        self.grace = min(6, max(1, round(rate*.25)))
        self.start = {}
        self.end = {}
        self.first = self.last = None
        self.early = {}
        self.late = {}
        self.index = 0

    def observe(self, frame, index):
        self.index = index
        # Capture before drawing labels. The seam is compared at a coarse
        # resolution so that compression noise is less likely to split a clip.
        thumb = cv2.resize(frame, (96, 54), interpolation=cv2.INTER_LINEAR)
        self.last = cv2.resize(thumb, (48, 27), interpolation=cv2.INTER_AREA)
        if self.first is None:
            self.first = self.last

    def retire(self, track):
        trail = track.trail
        if len(trail.head) == 3:
            gap = trail.head[0].frame-1
            if gap <= self.grace:
                self.start[trail.key] = _tip(trail.head, track, True, gap)
        if trail.confirmed is not None:
            start, samples = trail.confirmed
            if len(samples) == 3:
                self.early[trail.key] = (start-1, samples)
                if trail.key not in self.start:
                    self.start[trail.key] = _tip(samples, track, True, start-1)
        if len(trail.samples) >= 3 and track.last == trail.samples[-1].frame:
            gap = self.index-trail.samples[-1].frame
            if 0 <= gap <= 4*self.rate:
                self.end[trail.key] = _tip(list(trail.samples)[-3:], track, False, gap)
                self.late[trail.key] = list(trail.samples)


def _same_scene(a, b):
    if a is None or b is None or a.shape != b.shape:
        return False
    delta = cv2.absdiff(a, b).astype(np.float32)
    # A moving subject may cover part of the seam. Require a large majority
    # of the field to agree, regardless of whether filenames match.
    return np.median(delta) <= 12 and np.mean(delta.max(axis=2) <= 35) >= .73


def _similarity(left, right):
    h = max(left.height, right.height)
    if min(left.height, right.height) < .55*h:
        return None
    delta = np.array((right.x-left.x, right.y-left.y))
    span = np.linalg.norm(delta)
    delay = left.frames_away + right.frames_away + 1
    if span > h * min(.75, .36 + .12*delay):
        return None
    displacement = np.array(left.velocity) * delay
    if np.linalg.norm(delta - displacement) > .45*h:
        return None
    if span > .18*h and np.dot(delta, right.velocity) < -.025*h*h:
        return None
    similarity = left.colors @ right.colors.T
    color = min(similarity.max(axis=0).mean(), similarity.max(axis=1).mean())
    if color < .84:
        return None
    return float(color - .25*span/h)


def _pairs(left, right):
    candidates = []
    for old, previous in left.end.items():
        for new, current in right.start.items():
            if previous.frames_away <= left.grace and current.frames_away <= right.grace:
                score = _similarity(previous, current)
            elif (previous.frames_away > left.grace and current.frames_away > right.grace
                  and new in right.early):
                # Only bridge a longer disappearance on BOTH sides of the cut.
                # A person already walking across the cut can resemble a
                # hidden bystander. For a two-sided gap use the
                # same temporal and appearance gates as the unsplit video.
                lead, views = right.early[new]
                elapsed = previous.frames_away/left.rate + lead/right.rate
                score = score_pair(left.late[old], views, elapsed)
            else:
                score = None
            if score is not None:
                candidates.append((old, new, score))
    for old, new, score in candidates:
        if not any((x == old or y == new) and (x, y) != (old, new) and s >= score-.06
                   for x, y, s in candidates):
            yield old, new


def _sync(row):
    """Rebuild the live totals from exactly the records exported to Excel."""
    for field in ('back', 'male', 'female', 'unknown'):
        row[field] = 0
    for matrix in (row['motion'], row['breakdown']):
        for counts in matrix.values():
            for label in counts:
                counts[label] = 0
    row['total_people'] = len(row['events'])
    for e in row['events']:
        facing, gender, motion = e[10:13]
        row[gender] += 1
        row['back'] += int(facing == 'back')
        row['breakdown'][facing][gender] += 1
        row['motion'][motion][gender] += 1


def reconcile(rows, paths, mode, breaks, check):
    """Reconcile in queue order, even when the workers finish out of order."""
    edges = [row.pop('_edges', None) for row in rows]
    changed = set()
    owners = {}
    positions = {}
    for index, row in enumerate(rows):
        row['stitched_count'] = 0
        row['stitch_mode'] = mode
        if row.get('error'):
            continue
        positions[index] = {e[2]: n for n, e in enumerate(row['events'])}
    for i in range(1, len(rows)):
        check()
        a, b = rows[i-1], rows[i]
        left, right = edges[i-1], edges[i]
        if (i in breaks or a.get('error') or b.get('error') or not left or not right
                or not left.end or not right.start
                or any(a.get(k) != b.get(k) for k in ('width','height','roi','exclude_roi','screen_direction'))
                or not math.isclose(left.rate, right.rate, rel_tol=.02)
                or not contiguous(paths[i-1], paths[i], a['video_seconds'], mode,
                                  next_duration=b['video_seconds'])
                or not _same_scene(left.last, right.first)):
            continue
        remove = set()
        for old, new in _pairs(left, right):
            # Follow through any number of adjacent clips. Direction uses
            # the first segment's start and the latest segment's endpoint.
            owner, key, start = owners.get((i-1, old), (i-1, old, left.end[old]))
            owners[i, new] = owner, key, start
            remove.add(new)
            sign = 1 if b['screen_direction'] in ('down', 'right') else -1
            delta = (right.start[new].position-start.origin) * sign
            motion = 'unknown' if abs(delta) < start.threshold else ('forward' if delta > 0 else 'reverse')
            events = rows[owner]['events']
            slot = positions[owner][key]
            event = events[slot]
            if event[12] != motion:
                events[slot] = (*event[:12], motion)
                changed.add(owner)
        if remove:
            b['events'] = [e for e in b['events'] if e[2] not in remove]
            positions[i] = {e[2]: n for n, e in enumerate(b['events'])}
            b['stitched_count'] = len(remove)
            changed.add(i)
    for i in changed:
        _sync(rows[i])
    return sorted(changed)
