"""Merge local Flow26 projects or named YOLO detection datasets without importing code."""

import hashlib
import math
import re
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from video_dataset import _atomic, _check, _folder, _write, list_samples


def _class_map(root):
    candidates = [root / n for n in ("data.yaml", "dataset.yaml", "data.yml", "dataset.yml", "classes.txt")]
    config = next((p for p in candidates if p.is_file()), None)
    if not config:
        yamls = list(root.glob("*.yaml"))
        if len(yamls) != 1:
            raise ValueError("请选择含 samples 的 Flow26 项目或含 data.yaml / classes.txt 的 YOLO 数据集目录。")
        config = yamls[0]
    if config.is_symlink() or config.stat().st_size > 1024 * 1024:
        raise ValueError("类别配置异常。")
    text = config.read_text(encoding="utf-8-sig")
    if config.suffix == ".txt":
        names = text.splitlines()
    else:
        import yaml
        doc = yaml.safe_load(text)
        names = doc.get("names") if isinstance(doc, dict) else None
    if isinstance(names, list):
        names = dict(enumerate(names))
    if not isinstance(names, dict) or not all(str(i).isdigit() and isinstance(s, str) for i, s in names.items()):
        raise ValueError("YOLO 数据集需要提供明确的 names 类别列表。")
    labels = {}
    for i, name in names.items():
        label = re.sub(r"[-_ ]", "", name.strip().lower())
        if label in ("person", "people", "pedestrian", "human", "unknownperson", "personunknown", "行人", "人"):
            labels[int(i)] = "unknown"
        elif label in ("man", "male", "men", "personmale", "maleperson", "男", "男性", "男人"):
            labels[int(i)] = "male"
        elif label in ("woman", "female", "women", "personfemale", "femaleperson", "女", "女性", "女人"):
            labels[int(i)] = "female"
        else:
            labels[int(i)] = None
    if len(labels) != len(names) or not any(labels.values()):
        raise ValueError("类别表没有明确的人体类别。支持 person、pedestrian、male、female、男、女。")
    # A generic "unknown" is only a person class in a people-only attribute dataset.
    if {"male", "female"} <= set(labels.values()) and all(
            labels[int(i)] or s.strip().lower() in ("unknown", "未判定") for i, s in names.items()):
        labels = {k: value or "unknown" for k, value in labels.items()}
    return labels


def _image_data(path):
    data = path.read_bytes()
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"无法读取图片：{path.name}")
    h, w = image.shape[:2]
    if not data.startswith(b"\xff\xd8"):
        ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            raise ValueError(f"无法转换图片：{path.name}")
        data = buf.tobytes()
    return data, w, h


def _yolo_rows(root, stop, report, stats):
    mapping = _class_map(root)
    report("导入人体类别 " + "、".join(f"{k} → {v}" for k, v in mapping.items() if v))
    layouts = [(root / "images", root / "labels")]
    layouts += [(root / part / "images", root / part / "labels")
                for part in ("train", "val", "valid", "test")]
    found = False
    for images, labels in layouts:
        if not images.is_dir() or not labels.is_dir():
            continue
        for path in sorted(images.rglob("*")):
            _check(stop)
            if path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp", ".bmp") or not path.is_file():
                continue
            found = True
            annotation = labels / path.relative_to(images).with_suffix(".txt")
            if path.resolve() != path or annotation.resolve() != annotation:
                raise ValueError("导入目录内不能包含图片或标注链接。")
            if not annotation.is_file():
                stats["missing"] += 1
                continue
            data, w, h = _image_data(path)
            boxes, attrs = [], []
            for n, line in enumerate(annotation.read_text(encoding="utf-8-sig").splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    cls, *values = line.split()
                    attr = mapping[int(cls)]
                    cx, cy, bw, bh = map(float, values)
                    if not all(math.isfinite(x) and 0 <= x <= 1 for x in (cx, cy, bw, bh)) or not bw or not bh:
                        raise ValueError
                    box = [max(0., cx-bw/2)*w, max(0., cy-bh/2)*h, min(1., cx+bw/2)*w, min(1., cy+bh/2)*h]
                except (ValueError, KeyError) as exc:
                    raise ValueError(f"{annotation.name} 第 {n} 行需要有效类别及四个归一化检测框坐标。") from exc
                if attr:
                    boxes.append(box)
                    attrs.append(attr)
            # Keep Flow26 exported frame IDs so a source video stays on one side of the split.
            if re.fullmatch(r"[0-9a-f]{24}_[0-9]{9,}", path.stem):
                key = path.stem
            else:
                key = hashlib.sha256(data).hexdigest()[:24] + "_000000001"
            yield dict(id=key, video=str(path.relative_to(root)), frame=int(key.split("_")[1]), width=w,
                       height=h, boxes=boxes, attributes=attrs, reviewed=True), data
    if not found:
        raise ValueError("未找到配套的 images / labels 目录和有效图片。")


def _project_rows(root, stop):
    for record in list_samples(root):
        _check(stop)
        data, w, h = _image_data(Path(record["image"]))
        if (w, h) != (record["width"], record["height"]):
            raise ValueError(f"原始图片尺寸已变更：{record['id']}")
        yield record, data


def _combine(old, new):
    """Promote a review or fill unknown labels on matching boxes. Reject any conflict."""
    if not new["reviewed"]:
        return old, "duplicate"
    if not old["reviewed"]:
        return dict(old, boxes=new["boxes"], attributes=new["attributes"], reviewed=True,
                    attribute_hints=["unknown"] * len(new["boxes"])), "updated"
    if len(old["boxes"]) != len(new["boxes"]):
        return old, "conflict"
    tags = old["attributes"].copy()
    remaining = set(range(len(new["boxes"])))
    for i, box in enumerate(old["boxes"]):
        candidates = [j for j in remaining if all(abs(a-b) < 0.01 for a, b in zip(box, new["boxes"][j]))]
        if len(candidates) != 1:
            return old, "conflict"
        j = candidates[0]
        remaining.remove(j)
        incoming = new["attributes"][j]
        if incoming == "unknown":
            continue
        if tags[i] not in ("unknown", incoming):
            return old, "conflict"
        tags[i] = incoming
    if tags == old["attributes"]:
        return old, "duplicate"
    return dict(old, attributes=tags), "updated"


def import_dataset(project, source, progress=None, stop=None):
    """Resume-safe merge. Each image precedes its atomic annotation, never an external weight."""
    _check(stop)
    report = progress or (lambda text: None)
    src, dest = Path(source).resolve(), Path(project).resolve()
    if src.name == "samples" and src.is_dir():
        src = src.parent
    if not src.is_dir() or src == dest:
        raise ValueError("请选择另一个项目或 YOLO 数据集目录。")
    folder = _folder(dest)
    stats = Counter()
    rows = (_project_rows(src, stop) if (src / "samples").is_dir()
            else _yolo_rows(src, stop, report, stats))
    known, ids = {}, set()
    for r in list_samples(dest):
        _check(stop)
        key = hashlib.sha256(Path(r["image"]).read_bytes()).digest()
        if key not in known or r["reviewed"]:
            known[key] = r
        ids.add(r["id"])
    folder.mkdir(parents=True, exist_ok=True)
    for n, (record, data) in enumerate(rows, 1):
        _check(stop)
        key = hashlib.sha256(data).digest()
        old = known.get(key)
        if old:
            merged, status = _combine(old, record)
            if status == "updated":
                _write(folder / (old["id"] + ".json"), merged)
                known[key] = merged
            stats[status] += 1
        elif record["id"] in ids:
            status = "conflict"
            stats[status] += 1
        else:
            status = "added"
            sample_id = record["id"]
            _atomic(folder / (sample_id + ".jpg"), data)
            _write(folder / (sample_id + ".json"), record)
            stats[status] += 1
            ids.add(sample_id)
            known[key] = record
        if status == "conflict":
            report(f"标注冲突，保留当前项目 · {record['video']} 第 {record['frame']} 帧")
        if n % 100 == 0:
            report(f"已处理 {n} 张 · 新增 {stats['added']} 张")
    report(f"新增 {stats['added']} · 补全 {stats['updated']} · 重复 {stats['duplicate']} · "
           f"冲突保留原标注 {stats['conflict']} · 缺标跳过 {stats['missing']}")
    return list_samples(dest)
