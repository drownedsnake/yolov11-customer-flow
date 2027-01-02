"""Local video sampling, review records and single-class YOLO training snapshots."""

import hashlib
import json
import math
import os
import re
import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np

from detector import get_detector


def _check(stop):
    if stop is not None and stop.is_set():
        raise InterruptedError("任务已停止，已保存的样本可继续使用。")


def _source_id(path, stop, report):
    # Group an identical video under the same key even after renaming or moving it.
    digest = hashlib.sha256()
    size = path.stat().st_size
    done = 0
    with path.open("rb") as src:
        while chunk := src.read(4 * 1024 * 1024):
            _check(stop)
            digest.update(chunk)
            done += len(chunk)
            if size and done % (256 * 1024 * 1024) == 0:
                report(f"{path.name} · 识别视频 {done / size:.0%}")
    return digest.hexdigest()[:24]


def _folder(project):
    folder = Path(project).resolve() / "samples"
    if folder.resolve() != folder:
        raise ValueError("样本目录不能是链接。")
    return folder


def _atomic(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
    try:
        temp.write_bytes(data)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _boxes(boxes, width, height):
    result = []
    for box in boxes:
        x1, y1, x2, y2 = map(float, box)
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError(f"标注框无效或超出 {width} × {height} 画面。")
        result.append([x1, y1, x2, y2])
    return result


CLASSES = {"male", "female", "unknown"}


def _labels(values, size):
    if values is None:
        return ["unknown"] * size
    if not isinstance(values, (list, tuple)) or len(values) != size or any(
            not isinstance(v, str) or v not in CLASSES for v in values):
        raise ValueError("每个行人框需要对应一项标注（男、女或未判定）。")
    return list(values)


def attribute_suggestions(image, boxes, classifier):
    """Keep automatic estimates separate from the human-reviewed training labels."""
    hints = ["unknown"] * len(boxes)
    if classifier is None or not boxes:
        return hints
    from presence import visibility
    crops, indices = [], []
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        x1, y1, x2, y2 = math.floor(x1), math.floor(y1), math.ceil(x2), math.ceil(y2)
        _, quality = visibility((x1,y1,x2,y2), image.shape[:2],
                                (other[:4] for j, other in enumerate(boxes) if j != i))
        if not quality:
            continue
        crop = image[y1:y2, x1:x2]
        if crop.size:
            crops.append(crop)
            indices.append((i, quality))
    for start in range(0, len(crops), 32):
        batch = crops[start:start+32]
        results = classifier.predict(batch)
        for (i, quality), (value, score) in zip(indices[start:start+32], results, strict=True):
            if value in CLASSES and .5 <= float(score) <= 1 and .5 + (score-.5)*quality >= .7:
                hints[i] = value
    return hints


def suggest_existing(project, progress=None, stop=None):
    """Annotate unassigned boxes, including old v1 projects. Never overwrite manual work."""
    from attributes import get_classifier

    report = progress or (lambda message: None)
    folder = _folder(project)
    classifier = get_classifier(None)
    if classifier is None:
        raise ValueError("请先启用男女分类模型。")
    rows = list_samples(project)
    for n, r in enumerate(rows, 1):
        _check(stop)
        if "unknown" not in r["attributes"]:
            continue
        image = cv2.imdecode(np.fromfile(r["image"], dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.shape[:2] != (r["height"], r["width"]):
            raise ValueError(f"无法读取原图：{r['id']}")
        hints = attribute_suggestions(image, r["boxes"], classifier)
        r["attribute_hints"] = [h if t == "unknown" else "unknown" for h, t in zip(hints, r["attributes"])]
        _write(folder / (r["id"] + ".json"), r)
        if n % 10 == 0:
            report(f"正在生成男女预标注 · {n}/{len(rows)}")
    report("预标注仅作建议，采纳后确认保存才会进入训练。")
    return rows


def _write(path, record):
    data = {k: v for k, v in record.items() if k != "image"}
    _atomic(path, json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8"))


def _read(folder, sample_id):
    if not re.fullmatch(r"[0-9a-f]{24}_[0-9]{9,}", sample_id):
        raise ValueError("无效的样本编号。")
    path, image = folder / f"{sample_id}.json", folder / f"{sample_id}.jpg"
    if path.is_symlink() or image.is_symlink() or not image.is_file():
        raise ValueError(f"样本文件缺失或无效：{sample_id}")
    record = json.loads(path.read_text(encoding="utf-8"))
    if (record["id"] != sample_id or record["frame"] != int(sample_id.split("_")[1])
            or type(record["reviewed"]) is not bool
            or not all(type(record[k]) is int and record[k] > 0 for k in ("width", "height"))):
        raise ValueError(f"样本信息无效：{sample_id}")
    record["boxes"] = _boxes(record["boxes"], record["width"], record["height"])
    if not isinstance(record.get("video"), str):
        raise ValueError(f"样本来源无效：{sample_id}")
    for field in ("attributes", "attribute_hints"):
        record[field] = _labels(record.get(field), len(record["boxes"]))
    record["image"] = str(image)
    return record


def list_samples(project):
    folder = _folder(project)
    records = [_read(folder, p.stem) for p in folder.glob("*.json")]
    # A video may have been renamed between interrupted imports.
    records.sort(key=lambda r: r["frame"])
    names = {}
    for record in records:
        key = record["id"].split("_")[0]
        record["video"] = names.setdefault(key, record["video"])
    return sorted(records, key=lambda r: (r["video"], r["id"].split("_")[0], r["frame"]))


def save_labels(project, sample_id, boxes, attributes=None, hints=None):
    """An empty reviewed annotation explicitly means a negative example."""
    folder = _folder(project)
    record = _read(folder, sample_id)
    boxes = _boxes(boxes, record["width"], record["height"])
    # A caller updating just the geometry must never transfer a tag to a different person.
    old = {tuple(b): label for b, label in zip(record["boxes"], record["attributes"])}
    tags = [old.get(tuple(b), "unknown") for b in boxes] if attributes is None else attributes
    record.update(boxes=boxes, attributes=_labels(tags, len(boxes)), attribute_hints=_labels(hints, len(boxes)))
    record["reviewed"] = True
    _write(folder / f"{sample_id}.json", record)
    return record


def _auto_frames(path, limit, report, stop):
    """Do not trust container frame counts or random seeks with long GOPs."""
    cap = cv2.VideoCapture(str(path))
    total = 0
    try:
        if not cap.isOpened():
            raise ValueError(f"无法打开视频：{path.name}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            fps = 25.0
            report(f"{path.name} · 帧率未知，仅按 25 fps 估算抽帧数量")
        report(f"{path.name} · 正在扫描完整录像")
        while cap.grab():
            _check(stop)
            total += 1
            if total % 1500 == 0:
                report(f"{path.name} · 已扫描 {total} 帧")
    finally:
        cap.release()
    if not total:
        raise ValueError(f"视频没有可解码的画面：{path.name}")
    count = min(total, limit, max(8, 1 + round((total - 1) / (2 * fps))))
    report(f"{path.name} · 全片 {total} 帧，均匀抽取 {count} 张")
    if count == 1:
        return [1 + total // 2]
    return [1 + round(i * (total - 1) / (count - 1)) for i in range(count)]


def extract_videos(project, videos, interval=None, limit=300, confidence=0.35,
                   weights=None, progress=None, stop=None, suggest=False,
                   return_samples=True, on_source=None):
    """Sample full clips or at a fixed interval. A source callback can skip a known digest.

    Batch callers may defer the project-wide JSON rescan until the last video.
    """
    if interval is not None and (not math.isfinite(interval) or interval < 0):
        raise ValueError("抽帧间隔应为 0（自动）或正数。")
    if type(limit) is not int or limit < 1:
        raise ValueError("每段上限须为正整数。")
    if not 0 < confidence <= 1:
        raise ValueError("置信度须大于 0 且不超过 1。")
    videos = [videos] if isinstance(videos, (str, Path)) else list(videos)
    if not videos:
        raise ValueError("请先选择本地视频。")
    _check(stop)
    folder = _folder(project)
    folder.mkdir(parents=True, exist_ok=True)
    report = progress or (lambda message: None)
    model = classifier = None
    if suggest:
        try:
            from attributes import get_classifier
            classifier = get_classifier(None)
        except Exception as exc:
            report(f"男女预标注不可用，仍可手动标注 · {exc}")
    for video in videos:
        _check(stop)
        path = Path(video).resolve()
        if not path.is_file():
            raise ValueError(f"找不到本地视频：{path}")
        report(f"正在检查 {path.name}")
        source = _source_id(path, stop, report)
        if on_source is not None and on_source(path, source) is False:
            report(f"{path.name} · 内容已导入，保留已有标注")
            continue
        targets = _auto_frames(path, limit, report, stop) if not interval else None
        _check(stop)
        cap = cv2.VideoCapture(str(path))
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            if not cap.isOpened() or (interval and (not math.isfinite(fps) or fps <= 0)):
                raise ValueError(f"无法打开视频或读取帧率：{path.name}")
            step = max(1.0, interval * fps) if interval else None
            index = count = added = 0
            while count < (len(targets) if targets else limit):
                _check(stop)
                if not cap.grab():
                    break
                index += 1
                if index != (targets[count] if targets else 1 + round(count * step)):
                    continue
                count += 1
                key = f"{source}_{index:09d}"
                label = folder / f"{key}.json"
                if label.exists():
                    _read(folder, key)
                    continue
                ok, frame = cap.retrieve()
                if not ok:
                    raise ValueError(f"{path.name} 第 {index} 帧解码失败。")
                if model is None:
                    model = get_detector(weights)
                predictions = model.detect(frame, confidence)
                h, w = frame.shape[:2]
                boxes = _boxes((row[:4] for row in predictions), w, h)
                try:
                    hints = attribute_suggestions(frame, boxes, classifier)
                except Exception as exc:
                    report(f"男女预标注失败，本次改用手动标注 · {exc}")
                    classifier, hints = None, None
                ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                if not ok:
                    raise ValueError("无法保存视频帧。")
                _check(stop)
                _atomic(folder / f"{key}.jpg", encoded.tobytes())
                _write(label, dict(id=key, video=path.name, frame=index, width=w, height=h,
                                   boxes=boxes, reviewed=False, attribute_hints=hints))
                added += 1
                report(f"{path.name} · 第 {index} 帧，预标注 {len(boxes)} 人")
            if not count:
                raise ValueError(f"视频没有可解码的画面：{path.name}")
            if targets and count != len(targets):
                raise ValueError(f"{path.name} 在抽帧时提前中断。请检查原视频后重试。")
            report(f"{path.name} · 新增 {added} 张，保留已有 {count - added} 张")
        finally:
            cap.release()
    _check(stop)
    return list_samples(project) if return_samples else []


def _split(records):
    """Hold out complete videos, or use a contiguous end block for one video."""
    if len(records) < 4:
        raise ValueError("至少需要 4 张不同的有效画面，默认只使用已确认的样本。")
    positives = sum(bool(r["boxes"]) for r in records)
    if not positives:
        raise ValueError("样本没有行人框，请先确认含行人的正样本。")
    groups = {}
    for r in records:
        groups.setdefault(r["id"].split("_")[0], []).append(r)
    target = max(1, round(len(records) * 0.2))
    if len(groups) > 1:
        # Prefer a validation video with people, leaving people in training.
        choices = []
        for key, group in groups.items():
            n = sum(bool(r["boxes"]) for r in group)
            if n < positives:
                choices.append((not n, abs(len(group) - target), key))
        held = min(choices)[2]
        val = groups.pop(held)
        # Imported YOLO photos each form an independent group. Reserve a
        # representative holdout even when hundreds of groups have one image.
        remaining = positives - sum(bool(r["boxes"]) for r in val)
        for key in sorted(groups, key=lambda k: (-len(groups[k]), k)):
            gap = target - len(val)
            if gap <= 0:
                break
            group = groups[key]
            if abs(gap - len(group)) >= gap:
                continue
            n = sum(bool(r["boxes"]) for r in group)
            if n < remaining:
                remaining -= n
                val.extend(groups.pop(key))
        return [r for group in groups.values() for r in group], val

    ordered = sorted(records, key=lambda r: r["frame"])
    gap = min(5, len(records) - 4, max(1, round(len(records) * 0.05)))
    choices = []
    for samples in (ordered, ordered[::-1]):
        val = samples[-target:]
        for buffer in (gap, 0):
            train = samples[:len(records) - target - buffer]
            if any(r["boxes"] for r in train):
                choices.append((any(r["boxes"] for r in val), buffer, train, val))
    _, _, train, val = max(choices, key=lambda item: item[:2])
    return train, val


def build_dataset(project, destination, include_unreviewed=False, stop=None):
    """Export a fresh, self-contained dataset. Do not mutate the review records."""
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(f"数据集目录已存在，请选择新目录：{destination}")
    unique = {}
    for r in list_samples(project):
        _check(stop)
        if not (r["reviewed"] or include_unreviewed):
            continue
        data = Path(r["image"]).read_bytes()
        digest = hashlib.sha256(data).digest()
        if digest in unique and (unique[digest]["reviewed"] or not r["reviewed"]):
            continue
        image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.shape[:2] != (r["height"], r["width"]):
            raise ValueError(f"样本图片无效或尺寸已变更：{r['id']}")
        unique[digest] = r
    train, val = _split(list(unique.values()))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        root = Path(tmp)
        for part, samples in (("train", train), ("val", val)):
            images, labels = root / "images" / part, root / "labels" / part
            images.mkdir(parents=True)
            labels.mkdir(parents=True)
            for row in samples:
                _check(stop)
                shutil.copyfile(row["image"], images / f"{row['id']}.jpg")
                w, h = row["width"], row["height"]
                lines = []
                for x1, y1, x2, y2 in row["boxes"]:
                    values = ((x1+x2)/(2*w), (y1+y2)/(2*h), (x2-x1)/w, (y2-y1)/h)
                    lines.append("0 " + " ".join(f"{v:.10g}" for v in values) + "\n")
                (labels / f"{row['id']}.txt").write_text("".join(lines), encoding="utf-8")
        path = json.dumps(destination.as_posix(), ensure_ascii=False)
        yaml = f"path: {path}\ntrain: images/train\nval: images/val\nnames:\n  0: person\n"
        (root / "data.yaml").write_text(yaml, encoding="utf-8")
        root.rename(destination)
    return destination / "data.yaml"
