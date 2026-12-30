"""Directional counting on an oriented, finite line segment."""

from dataclasses import dataclass
from math import hypot, isfinite


def side_of_line(line, x, y):
    x1, y1, x2, y2 = line
    return (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)


@dataclass
class _Track:
    frame: int
    distance: float
    along: float
    stable_side: int = 0
    crossed_segment: bool = False
    candidate: int = 0
    consecutive: int = 0


class CrossingCounter:
    """Confirm a crossing only after the track leaves the margin on the other side.

    max_gap is the largest allowed difference between processed frame indices.
    Each ID can count once per direction until reset(), even after a gap.
    """

    def __init__(self, line, margin=3.0, max_gap=30, confirm_frames=1):
        self.line = tuple(map(float, line))
        x1, y1, x2, y2 = self.line
        self._dx, self._dy = x2 - x1, y2 - y1
        self._length = hypot(self._dx, self._dy)
        if not isfinite(self._length) or not self._length:
            raise ValueError("line must have two distinct, finite endpoints")
        if not isfinite(margin) or margin < 0:
            raise ValueError("margin must be a nonnegative pixel distance")
        if not isinstance(max_gap, int) or max_gap < 1:
            raise ValueError("max_gap must be a positive integer")
        if not isinstance(confirm_frames, int) or confirm_frames < 1:
            raise ValueError("confirm_frames must be a positive integer")
        self.confirm_frames = confirm_frames
        self.margin = margin
        self.max_gap = max_gap
        self.reset()

    def reset(self):
        self.forward = self.reverse = 0
        self._tracks = {}
        self._counted = set()
        self._last_cleanup = 0

    def update(self, track_id, x, y, frame_index):
        """Return 'forward' (negative to positive), 'reverse', or None."""
        if frame_index - self._last_cleanup >= self.max_gap:
            self._tracks = {
                key: t for key, t in self._tracks.items()
                if frame_index - t.frame <= self.max_gap
            }
            self._last_cleanup = frame_index

        distance = side_of_line(self.line, x, y) / self._length
        along = ((x - self.line[0]) * self._dx + (y - self.line[1]) * self._dy) / self._length
        track = self._tracks.get(track_id)
        if track is None or frame_index - track.frame > self.max_gap:
            track = self._tracks[track_id] = _Track(frame_index, distance, along)
        elif distance != 0 and track.distance * distance <= 0:
            # Use the latest actual intersection inside the margin. A chord
            # between distant stable samples could cut across the wrong gate.
            # For a run exactly on the line, use the point of departure.
            fraction = track.distance / (track.distance - distance)
            hit = track.along + fraction * (along - track.along)
            track.crossed_segment = -1e-9 <= hit <= self._length + 1e-9

        side = 0 if abs(distance) <= self.margin else (1 if distance > 0 else -1)
        if side != track.candidate or frame_index != track.frame + 1:
            track.consecutive = 0
        track.frame, track.distance, track.along = frame_index, distance, along
        track.candidate = side
        track.consecutive += 1
        if not side or track.consecutive < self.confirm_frames:
            return None
        previous = track.stable_side
        track.stable_side = side
        if previous != -track.stable_side or not track.crossed_segment:
            return None

        direction = "forward" if distance > 0 else "reverse"
        event = (track_id, direction)
        if event in self._counted:
            return None
        self._counted.add(event)
        if direction == "forward":
            self.forward += 1
        else:
            self.reverse += 1
        return direction


def points(value):
    """Accept a flat legacy line or [(x, y), ...] without rounding subpixel gates."""
    if value is None:
        return ()
    try:
        value = tuple(value)
        if not value:
            return ()
        if isinstance(value[0], (tuple, list)):
            result = tuple((float(x), float(y)) for x, y in value)
        else:
            if len(value) % 2:
                raise ValueError
            result = tuple((float(value[i]), float(value[i+1])) for i in range(0, len(value), 2))
        if not all(isfinite(x) and isfinite(y) for x, y in result):
            raise ValueError
        return result
    except (ValueError, TypeError, OverflowError):
        raise ValueError("绘制坐标必须是有限数值的 (x, y) 坐标对。") from None


def _edges(path, closed=False):
    return list(zip(path, path[1:] + (path[:1] if closed else ())))


def _overlap(a, b, c, d):
    for axis in (0, 1):
        if max(min(a[axis], b[axis]), min(c[axis], d[axis])) > min(
                max(a[axis], b[axis]), max(c[axis], d[axis])):
            return False
    return (side_of_line(a + b, *c) * side_of_line(a + b, *d) <= 0 and
            side_of_line(c + d, *a) * side_of_line(c + d, *b) <= 0)


def validate_gate(line, roi=None):
    """Reject ambiguous geometry. ROI closes automatically after its last point."""
    gate, area = points(line), points(roi)
    if len(gate) < 2 or (area and len(area) < 3):
        raise ValueError("计数线至少需要 2 个点，限制区域至少需要 3 个点。")
    for path, closed in ((gate, False), (area, True)):
        edges = _edges(path, closed)
        if len(set(path)) != len(path):
            raise ValueError("请移除重复点，区域会自动闭合。")
        for i, (a, b) in enumerate(edges):
            if i or closed:
                p = edges[i-1][0]
                if (abs(side_of_line(p + a, *b)) < 1e-9 and
                        (a[0]-p[0])*(b[0]-a[0]) + (a[1]-p[1])*(b[1]-a[1]) <= 0):
                    raise ValueError("线段不能沿原路重叠折返。")
            for j in range(i+2, len(edges)):
                if closed and i == 0 and j == len(edges)-1:
                    continue
                if _overlap(a, b, *edges[j]):
                    raise ValueError("计数线或限制区域不能自相交。")
    return gate, area


def _contains(edges, p):
    if not edges:
        return True
    x, y = p
    inside = False
    for a, b in edges:
        if (min(a[0], b[0]) <= x <= max(a[0], b[0]) and
                min(a[1], b[1]) <= y <= max(a[1], b[1]) and
                abs(side_of_line(a + b, x, y)) < 1e-8):
            return True
        if (a[1] > y) != (b[1] > y) and x < (b[0]-a[0])*(y-a[1])/(b[1]-a[1]) + a[0]:
            inside = not inside
    return inside


@dataclass
class _Passage:
    frame: int
    point: tuple
    side: int = 0
    candidate: int = 0
    consecutive: int = 0
    pending: int = 0
    last_event: int = -10**12
    far_enough: bool = True


class GateCounter:
    """One oriented, finite polyline gate with optional polygonal admission.

    Stable-side classification uses the nearest segment. A change of the nearest
    segment alone NEVER triggers a count. A real path intersection is required.
    Re-arm only after the track clears the gate, plus a minimum dwell time.
    """

    def __init__(self, line, roi=None, margin=3., max_gap=30, confirm_frames=2, rearm_frames=0):
        line, roi = validate_gate(line, roi)
        if not isfinite(margin) or margin < 0 or max_gap < 1 or not isinstance(confirm_frames, int) or (
                confirm_frames < 1 or rearm_frames < 0):
            raise ValueError("计数缓冲、间隔或确认帧数无效。")
        self.area = _edges(roi, True)
        self.edges = []
        for (x, y), (u, v) in _edges(line):
            length = hypot(u-x, v-y)
            self.edges.append((x, y, (u-x)/length, (v-y)/length, length))
        self.margin, self.max_gap = margin, max_gap
        self.confirm_frames, self.rearm_frames = confirm_frames, rearm_frames
        self.forward = self.reverse = 0
        self.history = {}
        self.cleanup = 0

    def _locate(self, previous, x, y):
        nearest = float("inf")
        signed = 0.
        hit, hit_t = 0, -1.
        for ox, oy, ux, uy, length in self.edges:
            dx, dy = x-ox, y-oy
            dist = ux*dy - uy*dx
            along = ux*dx + uy*dy
            outside = max(0., -along, along-length)
            squared = dist*dist + outside*outside
            if squared < nearest:
                nearest, signed = squared, dist
            if previous is None or abs(dist) < 1e-9:
                continue
            px, py = previous[0]-ox, previous[1]-oy
            old = ux*py - uy*px
            if abs(old) < 1e-9:
                old = 0.
            if old*dist > 0:
                continue
            fraction = old/(old-dist)
            origin = ux*px + uy*py
            contact = origin + fraction*(along-origin)
            if not -1e-8 <= contact <= length + 1e-8:
                continue
            if not _contains(self.area, (ox+contact*ux, oy+contact*uy)):
                continue
            # At a common corner, two adjacent edge contacts with opposite
            # signs indicate a tangent. Two equal signs describe one crossing.
            direction = 1 if dist > 0 else -1
            if abs(fraction-hit_t) < 1e-8 and hit != direction:
                hit = 0
            elif fraction > hit_t:
                hit_t, hit = fraction, direction
        return signed, hit

    def update(self, track_id, x, y, frame_index):
        if frame_index - self.cleanup >= self.max_gap:
            self.history = {key: t for key, t in self.history.items() if frame_index-t.frame <= self.max_gap}
            self.cleanup = frame_index
        current = (float(x), float(y))
        if not _contains(self.area, current):
            self.history.pop(track_id, None)
            return None
        track = self.history.get(track_id)
        if track is None or frame_index-track.frame > self.max_gap:
            track = self.history[track_id] = _Passage(frame_index, current)
        dist, hit = self._locate(track.point, *current)
        if hit:
            track.pending = hit
        elif track.pending * dist < -1e-8:
            track.pending = 0
        side = 0 if abs(dist) <= self.margin else (1 if dist > 0 else -1)
        if side != track.candidate or track.frame + 1 != frame_index:
            track.consecutive = 0
        track.frame, track.point = frame_index, current
        track.candidate = side
        track.consecutive += 1
        if not side or track.consecutive < self.confirm_frames:
            return None
        crossed = track.pending == side and track.side == -side
        if crossed and frame_index-track.last_event < self.rearm_frames:
            # Keep a genuine fast return pending while the track remains on
            # the new side. A wobble back to the prior side cancels it.
            return None
        track.side = side
        track.pending = 0
        if crossed and track.far_enough:
            track.last_event = frame_index
            track.far_enough = not self.rearm_frames or abs(dist) > max(2*self.margin, 4.)
            if side > 0:
                self.forward += 1
                return "forward"
            self.reverse += 1
            return "reverse"
        if abs(dist) > max(2*self.margin, 4.):
            track.far_enough = True
        return None
