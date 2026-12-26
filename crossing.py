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
