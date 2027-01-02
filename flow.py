"""Per-video inference, counting and atomic Excel output."""

import math
import os
import tempfile
from datetime import timedelta
from pathlib import Path
from time import perf_counter

import cv2
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

from crossing import CrossingCounter, GateCounter, points, validate_gate
from detector import DEFAULT_MODEL, get_detector
from tracking import PeopleTracker
from presence import SCREEN_DIRECTIONS, ScreenCounter, empty_breakdown, scale_regions, snapshot, visibility


def scale_gate(line, roi, reference_size, width, height):
    gate, area = validate_gate(line, roi)
    rw, rh = reference_size if reference_size is not None else (width, height)
    if min(width, height, rw, rh) < 2:
        raise ValueError("画面尺寸无效。")
    if not all(0 <= x < rw and 0 <= y < rh for x, y in gate + area):
        raise ValueError(f"计数线或限制区域超出画面范围（{rw} × {rh}）。")
    sx, sy = (width-1)/(rw-1), (height-1)/(rh-1)
    return (tuple((x*sx, y*sy) for x, y in gate), tuple((x*sx, y*sy) for x, y in area),
            math.sqrt(sx*sy))


class TrackViews:
    """Bounded, in-memory crops only. Run the classifier on confirmed crossings."""

    def __init__(self, classifier, threshold, fps):
        self.classifier, self.threshold = classifier, threshold
        self.interval = max(1, round(fps / 6))
        self.ttl = max(4, round(fps * 1.6))
        self.views = {}

    def retain(self, frame, tracks, index):
        # Only keep recent samples. At most 80 tracks x 5 thumbnails, never
        # store the original camera frame or write snapshots to disk.
        if (index - 1) % self.interval == 0 or not self.views:
            self.views = {key: [item for item in arr if index-item[0] <= self.ttl]
                          for key, arr in self.views.items() if index-arr[-1][0] <= self.ttl}
        else:
            return
        height, width = frame.shape[:2]
        for key, x1, y1, x2, y2 in tracks:
            x1, y1 = max(0, int(x1)), max(0, int(y1))
            x2, y2 = min(width, math.ceil(x2)), min(height, math.ceil(y2))
            bw, bh = x2-x1, y2-y1
            if bw < 14 or bh < 36 or (key not in self.views and len(self.views) >= 80):
                continue
            area = bw * bh
            overlap, completeness = visibility((x1,y1,x2,y2), (height,width),
                                               (row[1:5] for row in tracks if row[0] != key))
            if not completeness:
                continue
            scale = min(1., 144/bw, 288/bh)
            crop = frame[y1:y2, x1:x2]
            if scale < 1:
                crop = cv2.resize(crop, (max(1, round(bw*scale)), max(1, round(bh*scale))),
                                  interpolation=cv2.INTER_AREA)
            else:
                crop = crop.copy()
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            detail = min(1., math.sqrt(cv2.Laplacian(gray, cv2.CV_32F).var()) / 24)
            clipped = x1 <= 1 or x2 >= width-1 or y1 <= 1 or y2 >= height-1
            quality = math.sqrt(area) * (1-overlap)**2 * (0.5 + 0.5*detail) * (0.6 if clipped else 1.)
            samples = self.views.setdefault(key, [])
            samples.append((index, quality, crop, completeness))
            del samples[:-5]

    def classify(self, track_id, index):
        samples = [v for v in self.views.get(track_id, ()) if index-v[0] <= self.ttl]
        if len(samples) < 2:
            return "unknown", 0.
        if getattr(self.classifier, "use_cues", False) is True:
            from appearance_cues import VideoEvidence, video_readings
            evidence = VideoEvidence()
            best = sorted((s for s in samples if s[2].shape[1] >= 20),
                          key=lambda s: -s[1]*s[3])[:3]
            if len(best) < 2:
                return "unknown", 0.
            # Only classify a confirmed crossing. A less sharp turn can still
            # supply an angle missing from the three best full-body samples.
            from orientation import get_orientation
            poses = get_orientation().predict([s[2] for s in samples])
            for (_, quality, crop, completeness), pose in zip(samples, poses, strict=True):
                # Crossing quality is scaled in pixels, unlike ScreenCounter.
                priority = min(1., quality / 115.) * completeness
                evidence.views.observe(crop, pose, priority)
            scores = video_readings(self.classifier, [s[2] for s in best])
            for (_, quality, crop, completeness), values in zip(best, scores, strict=True):
                evidence.add(quality*completeness, crop.shape[1], completeness, values)
            label, score, _ = evidence.estimate(2, self.threshold)
            return label, round(score, 4)
        predictions = self.classifier.predict([v[2] for v in samples])
        votes = []
        for (_, quality, _, completeness), (label, score) in zip(samples, predictions, strict=True):
            if label in ("male", "female") and math.isfinite(score) and 0.5 <= score <= 1:
                score = .5 + (score - .5)*completeness
                votes.append((quality, score if label == "male" else 1-score))
        if len(votes) < 2:
            return "unknown", 0.
        male = sum(q*p for q, p in votes) / sum(q for q, _ in votes)
        confidence = max(male, 1-male)
        agree = sum((p > 0.5) == (male > 0.5) for _, p in votes)
        label = "male" if male > 0.5 else "female"
        if confidence < self.threshold or agree * 2 <= len(samples):
            label = "unknown"
        return label, round(float(confidence), 4)


def draw(frame, line, observations, roi=None, exclude_roi=None, captions=None, display_id=None):
    for track_id, box, point in observations:
        x1, y1, x2, y2 = map(round, box)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (76, 222, 165), 2)
        cv2.circle(frame, tuple(map(round, point)), 4, (35, 165, 255), -1)
        number = display_id(track_id) if display_id is not None else track_id
        caption = f"#{number}" if captions is None else f"#{number} {captions[track_id]}"
        cv2.putText(frame, caption, (x1, max(y1-5, 18)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, (40, 160, 80), 2, cv2.LINE_AA)
    for value, color in ((line, (255, 255, 255)), (roi, (35, 165, 255)), (exclude_roi, (75, 75, 245))):
        path = [tuple(map(round, p)) for p in points(value)]
        if value is not line and path:
            path.append(path[0])
        for a, b in zip(path, path[1:]):
            cv2.line(frame, a, b, (30, 30, 30), 5, cv2.LINE_AA)
            cv2.line(frame, a, b, color, 2, cv2.LINE_AA)


def _path_text(path):
    return ",".join(f"{v:.4f}".rstrip("0").rstrip(".") for point in path for v in point)


def _check_cancel(stop):
    if stop is not None and stop.is_set():
        raise InterruptedError("已停止检测")


def analyze_video(video, line=None, weights=None, output=None, device="cpu", confidence=0.25,
                  skip_frames=1, anchor="center", margin=3.0, progress=None, stop=None,
                  start_time=None, video_key=None, *, reference_size=None, roi=None,
                  rearm_seconds=None, confirm_frames=2, classify=False, attribute_model=None,
                  attribute_threshold=0.7, activity=None, count_mode="crossing", exclude_roi=None,
                  screen_direction="down", moving_only=False, collect_edges=False):
    """A detector is reused per worker. The tracker and counter are always new."""
    _check_cancel(stop)
    if count_mode not in ("screen", "crossing"):
        raise ValueError("计数模式无效。")
    screen = count_mode == "screen"
    moving_only = bool(screen and moving_only)
    if screen:
        if screen_direction not in SCREEN_DIRECTIONS:
            raise ValueError("画面正向应为上、下、左或右。")
        line, anchor = (), "center"
    else:
        screen_direction = None
        exclude_roi = ()
    if not isinstance(skip_frames, int) or skip_frames < 1 or anchor not in {"center", "foot"}:
        raise ValueError("帧间隔应为正整数，计数位置应为 center 或 foot。")
    if output and Path(output).resolve() == Path(video).resolve():
        raise ValueError("不能覆盖源视频。")
    key = video_key or Path(video).name
    detector = get_detector(weights, device)
    if not 0.5 <= attribute_threshold <= 1:
        raise ValueError("属性分类置信度须在 0.5 到 1 之间。")
    if rearm_seconds is not None and (not math.isfinite(rearm_seconds) or rearm_seconds < 0):
        raise ValueError("重复过线间隔须为非负数。")
    classifier = None
    if classify:
        from attributes import get_classifier
        classifier = get_classifier(attribute_model)
        if isinstance(getattr(classifier, "path", None), Path):
            attribute_model = classifier.path
    if screen:
        from orientation import get_orientation
        orientation = get_orientation()
    cap = cv2.VideoCapture(str(video))
    started = perf_counter()
    decoded = processed = 0
    events = []
    counts = dict(male=0, female=0, unknown=0)
    breakdown, motion = empty_breakdown(count_mode), {}
    last_preview = float("-inf")
    try:
        if not cap.isOpened():
            raise ValueError(f"打开视频失败：{video}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        total = int(frames) if math.isfinite(frames) and frames > 0 else 0
        fps = fps if math.isfinite(fps) and fps > 0 else 0
        # Limit associations to roughly one second, even when subsampling.
        gap = max(2, round((fps or 30) / skip_frames))
        tracker = PeopleTracker(confidence=confidence, max_age=gap-1, filter_duplicates=total != 1)
        rate = (fps or 30) / skip_frames
        views = TrackViews(classifier, attribute_threshold, rate) if classify and not screen else None
        while True:
            _check_cancel(stop)
            ok, frame = cap.read()
            if not ok:
                break
            decoded += 1
            if (decoded - 1) % skip_frames:
                continue
            if not processed:
                h, w = frame.shape[:2]
                if screen:
                    roi, exclude_roi = scale_regions(roi, exclude_roi, reference_size, w, h)
                    counter = ScreenCounter(orientation, classifier, attribute_threshold, rate, gap,
                                            1 if total == 1 else confirm_frames, roi, exclude_roi, screen_direction,
                                            moving_only=moving_only)
                    if moving_only and collect_edges:
                        from clip_join import ClipEdges
                        counter.edges = ClipEdges(rate)
                    counts, breakdown, motion = counter.counts, counter.breakdown, counter.motion
                else:
                    line, roi, scale = scale_gate(line, roi, reference_size, w, h)
                    margin *= scale
                    if rearm_seconds is None and not roi and len(line) == 2:
                        counter = CrossingCounter(line[0]+line[1], margin=margin, max_gap=gap,
                                                  confirm_frames=confirm_frames)
                    else:
                        pause = 0.8 if rearm_seconds is None else rearm_seconds
                        counter = GateCounter(line, roi=roi, margin=margin, max_gap=gap,
                                              confirm_frames=confirm_frames, rearm_frames=round(pause*rate))
            elif frame.shape[:2] != (h, w):
                raise ValueError(f"{key} 视频中途改变了画面尺寸，请按分辨率分段处理。")
            processed += 1
            detections = detector.detect(frame, min(confidence, 0.1))
            observations = []
            tracks = tracker.update(detections)
            if views:
                views.retain(frame, tracks, processed)
            show = activity and (perf_counter() - last_preview >= 0.24 or decoded == total)
            if screen:
                observations = counter.observe(frame, tracks, processed, decoded)
                if moving_only and counter.superseded:
                    tracker.forget(counter.superseded)
            else:
                for track_id, x1, y1, x2, y2 in tracks:
                    x = (x1 + x2) / 2
                    y = min(y2, h-1) if anchor == "foot" else (y1 + y2) / 2
                    direction = counter.update(track_id, x, y, processed)
                    if direction:
                        sec = (decoded - 1) / fps if fps else None
                        timestamp = start_time + timedelta(seconds=sec) if start_time and fps else None
                        label, score = views.classify(track_id, processed) if views else ("unknown", 0.)
                        counts[label] += 1
                        breakdown[direction][label] += 1
                        events.append((key, direction, track_id, decoded, round(sec, 3) if fps else None,
                                       timestamp.isoformat(sep=" ", timespec="milliseconds") if timestamp else None,
                                       float(round(x, 2)), float(round(y, 2)), label, score))
                    if progress or show:
                        observations.append((track_id, (x1, y1, x2, y2), (x, y)))
            if progress or show:
                draw(frame, line, observations, roi, exclude_roi, counter.captions(observations) if screen else None,
                     counter.display_id if moving_only else None)
                forward, reverse = (0, 0) if screen else (counter.forward, counter.reverse)
                if progress:
                    progress(frame, decoded, total, forward, reverse)
                if show:
                    last_preview = perf_counter()
                    ratio = min(960 / w, 640 / h, 1.)
                    preview = cv2.resize(frame, (max(1, round(w*ratio)), max(1, round(h*ratio))))
                    activity(dict(frame=decoded, frames=total, preview=preview, forward=forward,
                                  visible=counter.visible(observations) if screen else None,
                                  breakdown=snapshot(breakdown), motion=snapshot(motion),
                                  screen_direction=screen_direction, moving_only=moving_only,
                                  reverse=reverse, count_mode=count_mode, total_people=counts["male"] + counts["female"] + counts["unknown"], **counts))
        if not decoded:
            raise ValueError(f"视频没有可解码的帧：{video}")
        if total and decoded < total - max(2, total * 0.01):
            raise ValueError(f"{key} 提前结束，只读取 {decoded}/{total} 帧，请检查视频完整性。")
    finally:
        cap.release()

    _check_cancel(stop)
    if screen:
        for frame_no, track_id, x, y, label, score, pose, gender, movement in counter.finish(single_frame=decoded == 1):
            sec = (frame_no - 1) / fps if fps else None
            instant = start_time + timedelta(seconds=sec) if start_time and fps else None
            events.append((key, "screen", track_id, frame_no, round(sec, 3) if fps else None,
                           instant.isoformat(sep=" ", timespec="milliseconds") if instant else None,
                           x, y, label, score, pose, gender, movement))
    elapsed = perf_counter() - started
    seconds = decoded / fps if fps else 0
    result = dict(video=key, start_time=start_time.isoformat(sep=" ") if start_time else None,
                  breakdown=breakdown, motion=motion, screen_direction=screen_direction, moving_only=moving_only,
                  count_mode=count_mode, total_people=len(events), total_crossings=0 if screen else len(events),
                  forward=0 if screen else counter.forward, reverse=0 if screen else counter.reverse,
                  exclude_roi=_path_text(exclude_roi), orientation_model="orientation.onnx" if screen else "",
                  processed_frames=processed, video_seconds=round(seconds, 3),
                  processing_seconds=round(elapsed, 3),
                  realtime_factor=round(elapsed / seconds, 4) if seconds else None,
                  decoded_frames=decoded, model=Path(weights or DEFAULT_MODEL).name, device=device,
                  confidence=confidence, skip_frames=skip_frames, anchor=anchor, margin=margin,
                  line=_path_text(line), roi=_path_text(roi), width=w, height=h,
                  attribute_model=(Path(attribute_model).name if attribute_model else "default") if classify else "",
                  attribute_threshold=attribute_threshold, error="", events=events, **counts)
    if moving_only and collect_edges:
        result["_edges"] = counter.edges
    if output:
        if screen:
            from reporting import write_flow_report
            write_flow_report([result], output, stop=stop)
        else:
            write_report([result], output, stop)
    return result


def write_report(results, output, stop=None):
    """Leave any existing report untouched on an error or cancellation."""
    output = Path(output)
    if output.suffix.lower() != ".xlsx":
        raise ValueError("结果文件请使用 .xlsx 后缀。")
    if any(row.get("count_mode") == "screen" for row in results):
        from reporting import write_flow_report
        return write_flow_report(results, output, stop=stop)
    book = Workbook()
    summary = book.active
    summary.title = "客流汇总"
    headers = [key for key in results[0] if key not in ("events", "breakdown", "motion", "screen_direction", "moving_only")]
    pairs = [(direction, gender) for direction, group in results[0].get("breakdown", {}).items()
             for gender in group]
    summary.append(headers + [f"{direction}_{gender}" for direction, gender in pairs])
    if "events" in results[0]:
        events = book.create_sheet("过线明细")
        events.append(["video", "direction", "track_id", "frame", "seconds", "event_time", "x", "y",
                       "attribute", "attribute_score"])
    for row in results:
        summary.append([row[k] for k in headers] + [row["breakdown"][d][g] for d, g in pairs])
        for event in row.get("events", []):
            events.append(event)
    for sheet in book:
        sheet.freeze_panes = "B2"
        sheet.auto_filter.ref = sheet.dimensions
        for cell in sheet[1]:
            cell.fill = PatternFill("solid", fgColor="174A50")
            cell.font = Font(bold=True, color="FFFFFF")
            width = {"video": 36, "start_time": 26, "event_time": 30, "model": 28, "line": 26}
            sheet.column_dimensions[get_column_letter(cell.column)].width = width.get(cell.value, max(13, len(cell.value)+4))
        for cells in sheet.iter_rows(min_row=2):
            for cell in cells:
                if cell.data_type == "f":  # filenames beginning with '=' are text
                    cell.data_type = "s"
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".xlsx", delete=False) as f:
        temp = Path(f.name)
    try:
        book.save(temp)
        _check_cancel(stop)
        os.replace(temp, output)
    finally:
        temp.unlink(missing_ok=True)
