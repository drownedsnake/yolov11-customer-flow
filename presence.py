"""Screen mode: one observation per confirmed local track, optionally requiring verified travel."""
from dataclasses import dataclass, field
import math

import cv2

from person_motion import MovementFilter
from track_recovery import Trail, match_fragments
from crossing import _contains, _edges, validate_gate


SCREEN_DIRECTIONS = ("down", "up", "left", "right")


def _matrix(keys):
    return {key: dict(male=0, female=0, unknown=0) for key in keys}


def empty_breakdown(count_mode):
    return _matrix(("front", "side", "back", "unknown") if count_mode == "screen" else ("forward", "reverse"))


def empty_motion():
    return _matrix(("forward", "reverse", "unknown"))


def snapshot(matrix):
    # Queued previews and exported rows must not refer to the live tallies.
    return {k: dict(v) for k, v in matrix.items()}


def validate_regions(roi=None, exclude_roi=None):
    """Validate each optional polygon using the gate editor's polygon rules."""
    def polygon(path):
        if path is None:
            return ()
        try:
            _, area = validate_gate(((0, 0), (1, 0)), path)
            return area
        except ValueError as exc:
            raise ValueError("有效区和排除区各需至少 3 个不重复的点，边界不能自相交。") from exc
    return polygon(roi), polygon(exclude_roi)


def scale_regions(roi, exclude_roi, reference_size, width, height):
    area, excluded = validate_regions(roi, exclude_roi)
    rw, rh = reference_size if reference_size is not None else (width, height)
    if min(rw, rh, width, height) < 2 or not math.isfinite(rw + rh):
        raise ValueError("画面尺寸无效。")
    if not all(0 <= x < rw and 0 <= y < rh for x, y in area + excluded):
        raise ValueError("有效区或排除区超出画面范围。")
    sx, sy = (width - 1) / (rw - 1), (height - 1) / (rh - 1)
    return tuple(tuple((x*sx, y*sy) for x, y in path) for path in (area, excluded))


def visibility(box, bounds, others):
    """Bound confidence even when every sample is cut off or overlapping."""
    x, y, r, b = box
    height, width = bounds
    w, h = r-x, b-y
    if w <= 0 or h <= 0:
        return 1., 0.
    occlusion = upper = 0.
    for left, top, right, bottom in others:
        span = max(0., min(r, right) - max(x, left))
        if not span:
            continue
        occlusion += span * max(0., min(b, bottom)-max(y, top))
        upper += span * max(0., min(y + .25*h, bottom)-max(y, top))
    # Combined box area is a conservative bound, not a depth estimate.
    overlap = min(1., occlusion/(w*h))
    head = min(1., upper/(w*h*.25))
    if y <= 1 or head > .55 or overlap > .55:
        return overlap, 0.
    edge = .56 if b >= height-1 else .75 if x <= 1 or r >= width-1 else 1.
    return overlap, edge * (1 - max(overlap, head))**1.5


def _crop(frame, track, tracks):
    height, width = frame.shape[:2]
    key, x, y, r, b = track
    x, y = max(0, int(x)), max(0, int(y))
    r, b = min(width, math.ceil(r)), min(height, math.ceil(b))
    w, h = r - x, b - y
    if w < 16 or h < 36 or not .9 <= h / w <= 6:
        return None
    overlap, completeness = visibility((x,y,r,b), (height,width),
                                      (row[1:5] for row in tracks if row[0] != key))
    if overlap > .55:
        return None
    crop = frame[y:b, x:r]
    scale = min(1., 144 / w, 288 / h)
    if scale < 1:
        crop = cv2.resize(crop, (round(w*scale), round(h*scale)), interpolation=cv2.INTER_AREA)
    else:
        crop = crop.copy()
    detail = cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_32F).var() ** .5
    clipped = x <= 1 or r >= width-1 or y <= 1 or b >= height-1
    quality = min(1., math.sqrt(w*h)/115) * (1-overlap)**2 * (.5 + .5*min(1., detail/24))
    # Weight alone cancels out when all frames are truncated. Also reduce
    # absolute confidence, and exclude head-cut samples from appearance voting.
    return crop, quality * (.55 if clipped else 1.), completeness


def _vote_gender(primary, female, threshold):
    """Prefer reviewed local weights. The secondary model can fill uncertain gaps."""
    label, score = primary
    usable = label in ("male", "female") and .5 <= score <= 1
    extra = 1 - female
    certain = 0 <= female <= 1 and max(female, extra) >= max(.70, threshold)
    if usable:
        male = score if label == "male" else 1-score
        if certain and score >= .65 and (male > .5) != (extra > .5):
            return None
        if score >= threshold or not certain:
            return male
        if (male > .5) == (extra > .5):
            return (male + extra) / 2
    return extra if certain else None


@dataclass
class _Gender:
    samples: int = 0
    weight: float = 0.
    weighted_male: float = 0.
    male: int = 0
    female: int = 0

    def add(self, gender, weight):
        self.samples += 1
        if gender is None or gender == .5:
            return
        self.weight += weight
        self.weighted_male += weight * gender
        if gender > .5:
            self.male += 1
        else:
            self.female += 1

    def estimate(self, minimum, threshold):
        if self.male + self.female >= minimum:
            male = self.weighted_male / self.weight
            if male >= threshold and self.male * 2 > self.samples:
                return "male", male
            if 1-male >= threshold and self.female * 2 > self.samples:
                return "female", 1-male
        return "unknown", 0.


@dataclass
class _Track:
    """Fixed-size evidence, at most two pending thumbnails before confirmation."""
    last: int
    hits: int = 0
    moved_at: tuple | None = None
    trail: Trail | None = None
    seen_inside: bool = False
    pending: list = field(default_factory=list)
    best: dict = field(default_factory=dict)
    label: str = "unknown"
    score: float = 0.
    facing: int = 0
    rear: int = 0
    face_weight: float = 0.
    rear_weight: float = 0.
    rear_score: float = 0.
    front: int = 0
    side: int = 0
    front_weight: float = 0.
    side_weight: float = 0.
    # Preserve the original non-rear primary classification independently of
    # the supplementary whole-track estimate for a predominantly rear view.
    non_rear: _Gender = field(default_factory=_Gender)
    all_views: _Gender = field(default_factory=_Gender)
    evidence: object = None
    rear_views: _Gender = field(default_factory=_Gender)
    pose: str = "unknown"
    gender: str = "unknown"
    motion: str = "unknown"
    origin: float = 0.
    position: float = 0.
    min_motion: float = 0.

    def move(self, center, box_size, span, sign):
        if self.hits == 1:
            self.origin = center
            self.min_motion = max(5., span * .015, box_size * .10)
        self.position = center
        displacement = (center - self.origin) * sign
        if self.hits < 3 or abs(displacement) < self.min_motion:
            self.motion = "unknown"
        else:
            self.motion = "forward" if displacement > 0 else "reverse"

    def remember(self, label, quality, point):
        # Save only representative coordinates, never historic image arrays.
        if label not in self.best or self.best[label][0] < quality:
            self.best[label] = (quality, point)

    def add(self, front, side, back, gender, weight, point, usable=True):
        face = max(front, side)
        if not all(0 <= v <= 1 for v in (front, side, back)):
            return
        if max(face, back) < .5 or abs(back - face) < .1:
            return
        if usable:
            self.all_views.add(gender, weight)
        if back > face:
            if usable:
                self.rear_views.add(gender, weight)
            self.rear += 1
            self.rear_weight += weight
            self.rear_score += weight * back
            self.remember("back", weight * back, point)
        else:
            self.facing += 1
            self.face_weight += weight
            if usable:
                self.non_rear.add(gender, weight)
            if abs(front - side) >= .1 and face >= .60:
                if front > side:
                    self.front += 1
                    self.front_weight += weight
                    self.remember("front", weight * front, point)
                else:
                    self.side += 1
                    self.side_weight += weight
                    self.remember("side", weight * side, point)
            if gender is not None and gender != .5:
                label = "male" if gender > .5 else "female"
                self.remember(label, weight * max(gender, 1-gender), point)

    def estimate(self, minimum, threshold):
        self.pose = self.gender = self.label = "unknown"
        self.score = 0.
        if self.rear >= minimum and self.rear > self.facing and self.rear_weight > self.face_weight:
            confidence = self.rear_score / self.rear_weight
            self.gender = self.all_views.estimate(minimum, threshold)[0]
            if confidence >= .60:
                self.pose = self.label = "back"
                self.score = confidence
        elif self.facing > self.rear and self.face_weight > self.rear_weight:
            if self.front >= minimum and self.front*2 > self.facing and self.front_weight*2 > self.face_weight:
                self.pose = "front"
            elif self.side >= minimum and self.side*2 > self.facing and self.side_weight*2 > self.face_weight:
                self.pose = "side"
            self.label, self.score = self.non_rear.estimate(minimum, threshold)
            self.gender = self.label
        elif self.rear and self.facing:
            # A person who turns around may have a consistent attribute but no
            # dominant pose. Do not assign front/back from travel direction.
            self.gender = self.all_views.estimate(minimum, threshold)[0]

        if self.rear >= minimum and self.facing >= minimum:
            front_view = self.non_rear.estimate(minimum, threshold)[0]
            rear_view = self.rear_views.estimate(minimum, threshold)[0]
            if {front_view, rear_view} == {"male", "female"}:
                self.gender = "unknown"
                if self.label != "back":
                    self.label, self.score = "unknown", 0.


class ScreenCounter:
    """Run the two classifiers in batches. Replace votes without incrementing totals."""
    def __init__(self, orientation, classifier, threshold, rate, gap, confirm_frames, roi, exclude_roi,
                 screen_direction="down", moving_only=False):
        if not isinstance(confirm_frames, int) or confirm_frames < 1:
            raise ValueError("确认帧数须为正整数。")
        if screen_direction not in SCREEN_DIRECTIONS:
            raise ValueError("画面正向应为上、下、左或右。")
        self.movement = MovementFilter(rate) if moving_only else None
        self.superseded = set()
        self.edges = None
        self.vertical = screen_direction in ("up", "down")
        self.sign = 1 if screen_direction in ("down", "right") else -1
        self.area, self.exclude = _edges(roi, True), _edges(exclude_roi, True)
        self.orientation, self.classifier = orientation, classifier
        self.threshold, self.gap, self.confirm = threshold, gap, confirm_frames
        self.rate = max(.1, rate)
        self.interval = max(1, round(rate / 3))
        self.tracks = {}
        self.counts = dict(male=0, female=0, back=0, unknown=0)
        self.breakdown = empty_breakdown("screen")
        self.motion = empty_motion()
        self.events = []

    def _record(self, track, delta):
        self.counts[track.gender] += delta
        self.counts["back"] += delta * int(track.pose == "back")
        self.breakdown[track.pose][track.gender] += delta
        self.motion[track.motion][track.gender] += delta

    def _classify(self, pending):
        for start in range(0, len(pending), 24):
            batch = pending[start:start+24]
            crops = [item[1] for item in batch]
            if hasattr(self.orientation, "predict_with_gender"):
                views = self.orientation.predict_with_gender(crops)
            else:
                views = [(*view, .5) for view in self.orientation.predict(crops)]
            if getattr(self.classifier, "use_cues", False) is True:
                self._video_evidence(batch, views)
                continue
            # Keep non-rear predictions first. PP-Human can still supply the
            # secondary estimate when a crop has no usable primary estimate.
            facing = [i for i, (f, s, b, _) in enumerate(views) if max(f, s) >= .5 and max(f, s) >= b + .1]
            rear = [i for i, (f, s, b, _) in enumerate(views) if b >= .5 and b >= max(f, s) + .1]
            valid = [i for i in facing + rear if batch[i][4] > 0.]
            predictions = {}
            if self.classifier is not None and valid:
                predictions = dict(zip(valid, self.classifier.predict([crops[i] for i in valid])))
            for i, ((track, _, quality, point, completeness), (f, s, b, female)) in enumerate(zip(batch, views, strict=True)):
                gender = None
                if self.classifier is not None and completeness:
                    # The balanced head shares PP-Human features with the pose net.
                    # Do not let a second vote from its parent undo a local correction.
                    if (getattr(self.classifier, "pp", False) is True or
                            getattr(self.classifier, "personal", False) is True):
                        female = .5
                    gender = _vote_gender(predictions.get(i, ("unknown", 0.)), female, self.threshold)
                if gender is not None:
                    gender = .5 + (gender - .5)*completeness
                track.add(f, s, b, gender, quality, point, completeness > 0)
                track.estimate(min(2, self.confirm), self.threshold)

    def _video_evidence(self, batch, views):
        from appearance_cues import VideoEvidence, video_readings
        # Reject low-quality repeats before running the larger heads.
        candidates = []
        for i, (track, crop, quality, point, completeness) in enumerate(batch):
            if track.evidence is None:
                track.evidence = VideoEvidence()
            # A later turn can add a different outline even if the original
            # three frames remain sharper. The track still counts only once.
            track.evidence.views.observe(crop, views[i][:3], quality*completeness)
            if track.evidence.accepts(quality*completeness, crop.shape[1], point):
                candidates.append(i)
        readings = {}
        if candidates:
            scores = video_readings(self.classifier, [batch[i][1] for i in candidates])
            readings = dict(zip(candidates, scores, strict=True))
        minimum = min(2, self.confirm)
        for i, (item, (front, side, back, _)) in enumerate(zip(batch, views, strict=True)):
            track, crop, quality, point, completeness = item
            # Body orientation and the appearance estimate have independent
            # support. An uncertain pose cannot turn into a male vote.
            track.add(front, side, back, None, quality, point, False)
            track.estimate(minimum, self.threshold)
            if i in readings:
                track.evidence.add(quality*completeness, crop.shape[1], completeness, readings[i], point)
            track.gender, confidence, sample = track.evidence.estimate(minimum, self.threshold)
            if track.label != "back":
                track.label, track.score = track.gender, confidence
                if sample is not None:
                    track.best[track.gender] = (confidence, sample)

    def _counted(self, track):
        if self.movement is None:
            return track.hits >= self.confirm
        # Edge fragments often flicker in for only a few frames. Give them
        # time to enter the image without rejecting persistent clipped views.
        minimum = self.confirm if track.seen_inside else max(5, self.confirm)
        return track.hits >= minimum and track.moved_at is not None and track.trail.body_seen

    def _retire(self, key):
        track = self.tracks.pop(key)
        if self._counted(track):
            if self.edges is not None:
                self.edges.retire(track)
            representative = track.pose if track.pose != "unknown" else track.label
            # A clear still frame can predate movement by minutes, even a day.
            frame, x, y = track.moved_at or track.best[representative][1]
            key = track.trail.key if track.trail else key
            self.events.append((frame, key, x, y, track.label, round(float(track.score), 4),
                                track.pose, track.gender, track.motion))

    def observe(self, frame, tracks, index, decoded):
        self.superseded.clear()
        if self.edges is not None:
            self.edges.observe(frame, index)
        selected, pending, inside, arrivals = [], [], [], {}
        for item in tracks:
            key, x1, y1, x2, y2 = item
            x, y = (x1+x2)/2, (y1+y2)/2
            track = self.tracks.get(key)
            if not _contains(self.area, (x, y)) or (self.exclude and _contains(self.exclude, (x, y))):
                # A confirmed track stays alive outside the region. A later
                # re-entry with the same ID must not create another event.
                if track is not None and self._counted(track):
                    track.last = index
                continue
            if track is None or (not self._counted(track) and index != track.last + 1):
                track = self.tracks[key] = _Track(index)
                if self.movement is not None:
                    track.trail = Trail(key, index)
            inside.append((item, x, y, track))
        moved = set()
        if self.movement is not None:
            candidates = {item[0] for item, _, _, track in inside if track.moved_at is None}
            moved = self.movement.step(frame, tracks, candidates, index)
        for item, x, y, track in inside:
            key, x1, y1, x2, y2 = item
            counted = self._counted(track)
            if counted:
                self._record(track, -1)
            if track.trail is not None:
                track.trail.observe(frame, item, index)
            track.last = index
            track.hits += 1
            if self.movement is not None and not track.seen_inside:
                h, w = frame.shape[:2]
                track.seen_inside = min(x1, y1, w-x2, h-y2) > max(1., .005*min(h, w))
            if self.vertical:
                track.move(y, y2-y1, frame.shape[0], self.sign)
            else:
                track.move(x, x2-x1, frame.shape[1], self.sign)
            point = decoded, round(x, 2), round(y, 2)
            if key in moved:
                track.moved_at = point
            track.remember("unknown", 0., point)
            if self.movement is None or self._counted(track):
                selected.append((key, (x1, y1, x2, y2), (x, y)))
            if (track.hits <= 3 or track.hits == self.confirm or key in moved
                    or (self._counted(track) and track.hits % self.interval == 0)):
                sample = _crop(frame, item, tracks)
                if sample is not None:
                    crop, quality, completeness = sample
                    track.remember("unknown", quality, point)
                    track.pending.append((crop, quality, point, completeness))
                    if len(track.pending) > 2:
                        track.pending.sort(key=lambda entry: entry[1], reverse=True)
                        del track.pending[2:]
            if track.trail is not None and not counted and self._counted(track):
                if self.edges is not None and track.trail.start <= 1 + 4*self.rate:
                    track.trail.confirmed = (track.trail.start, list(track.trail.samples)[:3])
                arrivals[key] = track.trail
        if arrivals:
            previous = {k: t.trail for k, t in self.tracks.items()
                        if t.last < index and self._counted(t) and t.trail.samples
                        and t.last == t.trail.samples[-1].frame}
            for key, prior in match_fragments(previous, arrivals, self.rate):
                # Only one fragment has been recorded. Carry its first motion
                # frame, identity and evidence forward before classifying.
                old, new = self.tracks.pop(prior), self.tracks[key]
                self.superseded.add(prior)
                self._record(old, -1)
                new.trail.key = old.trail.key
                new.trail.head = old.trail.head
                new.trail.confirmed = old.trail.confirmed
                old.trail = new.trail
                old.pending = new.pending
                old.hits += new.hits
                old.last = index
                old.seen_inside |= new.seen_inside
                self.tracks[key] = old
                sample = new.trail.samples[-1]
                if self.vertical:
                    old.move(sample.y, sample.height, frame.shape[0], self.sign)
                else:
                    old.move(sample.x, sample.width, frame.shape[1], self.sign)
        for key, *_ in selected:
            track = self.tracks[key]
            if self._counted(track) and track.pending:
                pending.extend((track, *sample) for sample in track.pending)
                track.pending.clear()
        self._classify(pending)
        for key, *_ in selected:
            track = self.tracks[key]
            if self._counted(track):
                self._record(track, 1)
        for key, track in list(self.tracks.items()):
            # Allow a new fragment to acquire movement evidence after a gap.
            hold = self.gap
            if track.trail is not None and self._counted(track):
                hold = max(hold, round(self.rate * 4) + max(6, self.confirm))
            if index - track.last >= hold:
                self._retire(key)
        return selected

    def visible(self, observations):
        """Instantaneous confirmed observations, independent of the video ledger."""
        values = dict.fromkeys(self.counts, 0)
        for key, *_ in observations:
            track = self.tracks[key]
            if self._counted(track):
                values[track.gender] += 1
                values["back"] += int(track.pose == "back")
        return values

    def display_id(self, key):
        trail = self.tracks[key].trail
        return trail.key if trail else key

    def captions(self, observations):
        names = {"male": "M", "female": "F", "unknown": "?"}
        def caption(track):
            if not self._counted(track):
                return "..."
            return names[track.gender] + (" Back" if track.pose == "back" else "")
        return {key: caption(self.tracks[key]) for key, *_ in observations}

    def finish(self, single_frame=False):
        if single_frame and self.movement is None and self.confirm > 1:
            self.confirm = 1
            self._classify([(t, *sample) for t in self.tracks.values() for sample in t.pending])
            for track in self.tracks.values():
                self._record(track, 1)
        for key in list(self.tracks):
            self._retire(key)
        return sorted(self.events)
