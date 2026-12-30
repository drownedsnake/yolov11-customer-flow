"""One-click local sampling and independent, reviewed-only detector / appearance updates."""
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np

import attributes
import video_dataset as data
from detector import get_detector
from train_local import train_project
from training_state import digest, latest_checkpoint


def _read(path):
    if path.is_symlink():
        raise ValueError("一键训练记录不得为链接。")
    try:
        value = json.loads(path.read_text(encoding="utf8"))
    except FileNotFoundError:
        return {}
    if not isinstance(value, dict):
        raise ValueError("一键训练记录无效。")
    return value


def _save(path, content):
    data._atomic(path, json.dumps(content, ensure_ascii=False, allow_nan=False).encode("utf8"))


def _fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _stamp(path):
    stat = path.stat()
    if not path.is_file():
        raise ValueError("找不到视频文件。")
    return [stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def _import(project, videos, weights, limit, budget, result, report, stop):
    """Avoid hashing unchanged recordings. Recheck by content after rename or change."""
    index = project / ".quick_sources.json"
    cache = _read(index)
    old = {r["id"] for r in result["samples"]}
    known = {key.split("_")[0] for key in old}
    partial = {entry["source"] for entry in cache.values() if not entry["complete"]}
    selected, pending = set(), []
    paths = dict.fromkeys(Path(f).resolve() for f in videos)
    for path in paths:
        data._check(stop)
        try:
            stamp = _stamp(path)
        except (ValueError, OSError) as exc:
            result["errors"].append(f"{path.name} · {exc}")
            continue
        key = _fingerprint(os.path.normcase(str(path)))
        rec = cache.get(key)
        if rec and rec["complete"] and rec["stamp"] == stamp and rec["source"] in known:
            selected.add(rec["source"])
            result["skipped"] += 1
        else:
            pending.append((path, key, stamp))
    n = len(pending)
    if n > budget:
        result["deferred"] = n - budget
        pending = pending[:budget]
    report(f"一键抽帧 · 选中 {len(paths)} 段，已导入 {result['skipped']} 段，本次最多 {budget} 张。")
    for i, (path, key, stamp) in enumerate(pending):
        data._check(stop)
        cap = min(limit, (i+1)*budget//len(pending) - i*budget//len(pending))
        report(f"录像 {i+1}/{len(pending)} · {path.name} · 最多 {cap} 张")

        def source_seen(_, source):
            selected.add(source)
            if source in known and source not in partial:
                result["skipped"] += 1
                cache[key] = dict(stamp=stamp, source=source, complete=True)
                return False
            # A stop or read failure must never make a partial import look finished.
            cache[key] = dict(stamp=stamp, source=source, complete=False)
            partial.add(source)
            _save(index, cache)
            return True

        try:
            data.extract_videos(project, [path], weights=weights, limit=cap, suggest=True,
                                progress=report, stop=stop, return_samples=False, on_source=source_seen)
            if _stamp(path) != stamp:
                raise ValueError("导入期间录像有变动，请待录像结束后重试。")
            source = cache[key]["source"]
            cache[key]["complete"] = True
            known.add(source)
            partial.discard(source)
            _save(index, cache)
        except InterruptedError:
            raise
        except (OSError, ValueError, RuntimeError, cv2.error) as exc:
            result["errors"].append(f"{path.name} · {exc}")
            report(result["errors"][-1])
    data._check(stop)
    if pending:
        result["samples"] = data.list_samples(project)
        result["added"] = sum(r["id"] not in old for r in result["samples"])
    # If all checked recordings failed before yielding a sample, don't start
    # an unrelated training run on older project data.
    return selected.intersection(r["id"].split("_")[0] for r in result["samples"])


def _inventory(project, result, report, stop):
    """Mirror the dataset builders' image and resized-crop deduplication exactly."""
    boxes = {}
    for row in result["samples"]:
        data._check(stop)
        if row["reviewed"]:
            boxes.setdefault(digest(row["image"]), sorted(row["boxes"]))
    detector = _fingerprint(boxes)
    result["unique"] = len(boxes)
    result["positive"] = sum(bool(b) for b in boxes.values())
    result["male"] = result["female"] = 0
    try:
        appearance = _crop_fingerprint(project, result, stop)
    except InterruptedError:
        raise
    except (OSError, ValueError, cv2.error) as exc:
        # A damaged classification photo must not block detection training.
        result["errors"].append(f"男女分类 · {exc}")
        appearance = None
    report(f"全部已确认数据去重后 · {len(boxes)} 张画面，男 {result['male']}、女 {result['female']}。")
    return detector, appearance


def _crop_fingerprint(project, result, stop):
    crops = {}
    for crop, tag, _ in attributes._crops(project):
        data._check(stop)
        if crop is None or crop.shape[0] < 32 or crop.shape[1] < 16:
            continue
        key = hashlib.sha256(cv2.resize(crop, (80, 160)).tobytes()).hexdigest()
        if key in crops and crops[key] != tag:
            raise ValueError("同一张行人图同时标为男和女，请更正冲突后继续分类训练。")
        if key not in crops:
            crops[key] = tag
            result[tag] += 1
    return _fingerprint(crops)


def _score(predictions, truth):
    """Greedy, one-to-one IoU matching in descending order of detection score."""
    match = 0
    remaining = list(truth)
    for x1, y1, x2, y2, _ in sorted(predictions, key=lambda r: -r[4]):
        best, index = 0., -1
        for j, (a, b, c, d) in enumerate(remaining):
            overlap = max(0., min(x2, c)-max(x1, a)) * max(0., min(y2, d)-max(y1, b))
            union = (x2-x1)*(y2-y1) + (c-a)*(d-b) - overlap
            if union > 0 and overlap/union > best:
                best, index = overlap/union, j
        if best >= .5:
            match += 1
            remaining.pop(index)
    return np.array([match, len(predictions)-match, len(remaining)], dtype=np.int64)


def check_detector(model, weights=None, progress=None, stop=None):
    """Compare the deployed operating point on the same validation frames."""
    report = progress or (lambda text: None)
    folder = Path(model).parents[2] / "dataset"
    images = sorted((folder / "images" / "val").glob("*.jpg"))
    detail = dict(activate=False, old_f1=None, new_f1=None, images=len(images), positives=0)
    records = []
    for image in images:
        data._check(stop)
        labels = (folder / "labels" / "val" / (image.stem + ".txt")).read_text(encoding="utf8")
        truth = []
        for row in labels.splitlines():
            _, x, y, w, h = map(float, row.split())
            truth.append([x-w/2, y-h/2, x+w/2, y+h/2])
        records.append((image, truth))
        detail["positives"] += int(bool(truth))
    if detail["positives"] < 3:
        detail["message"] = "含行人的验证图少于 3 张，候选已保存，暂不自动切换。"
        return detail
    report(f"正在对比新旧行人模型 · 同一验证集 {len(images)} 张")
    old, new = get_detector(weights), get_detector(model)
    totals = np.zeros((2, 3), np.int64)
    for i, (image, boxes) in enumerate(records, 1):
        data._check(stop)
        frame = attributes.decode(image)
        if frame is None:
            raise ValueError(f"无法读取验证图 {image.name}")
        h, w = frame.shape[:2]
        truth = np.asarray(boxes).reshape(-1, 4) * [w, h, w, h]
        for j, detector in enumerate((old, new)):
            totals[j] += _score(detector.detect(frame, .25), truth)
        if i % 25 == 0:
            report(f"行人模型对比 · {i}/{len(images)} 张")
    for prefix, (tp, fp, fn) in zip(("old", "new"), totals):
        detail[prefix+"_f1"] = float(2*tp / max(1, 2*tp+fp+fn))
        detail[prefix+"_recall"] = float(tp / max(1, tp+fn))
    detail["activate"] = (detail["new_f1"] > 0 and detail["new_f1"] >= detail["old_f1"]
                          and detail["new_recall"] >= detail["old_recall"])
    detail["message"] = (f"验证检测 F1 {detail['old_f1']:.3f} → {detail['new_f1']:.3f}，"
                         f"召回率 {detail['old_recall']:.3f} → {detail['new_recall']:.3f}。"
                         + ("已通过对比。" if detail["activate"] else "未通过对比，保留原模型。"))
    return detail


def _train_detector(project, weights, progress, stop, result, **options):
    if not weights:
        previous = latest_checkpoint(project)
        if previous:
            previous = previous.with_name("best.onnx")
            if previous.is_file():
                weights = previous
    candidate = Path(train_project(project, **options, include_unreviewed=False, candidate_only=True,
                                   device="auto", progress=progress, stop=stop))
    result["detector"] = candidate
    run = candidate.parents[2]
    result["validation"] = validation = check_detector(candidate, weights, progress, stop)
    _save(run / "quick_validation.json", validation)
    data._check(stop)
    if validation["activate"]:
        os.replace(run / "quick_candidate.json", run / "verified.json")
        result["activate"] = True
    return candidate


def _unchanged(project, info, signature):
    if not info or info.get("data") != signature:
        return False
    model = project / info["model"]
    return (model.resolve() == model and model.is_relative_to(project)
            and model.is_file() and digest(model) == info["sha256"])


def run_quick(project, videos=(), *, weights=None, progress=None, stop=None, limit=24, budget=480,
              epochs=10, imgsz=640, batch=4, attribute_epochs=20, initial="auto", trusted_digest=None):
    """With videos, pause for pending review. Without videos, train approved records only."""
    report = progress or (lambda text: None)
    if any(type(n) is not int or n < 1 for n in (limit, budget)):
        raise ValueError("每段抽帧上限及本轮总上限必须是正整数。")
    data._check(stop)
    project = Path(project).resolve()
    project.mkdir(parents=True, exist_ok=True)
    videos = [videos] if isinstance(videos, (str, Path)) else list(videos)
    rows = data.list_samples(project)
    result = dict(samples=rows, pending=[], detector=None, attributes=None, improved=False,
                  activate=False, validation={}, reviewed=0, male=0, female=0, unique=0, positive=0,
                  added=0, skipped=0, deferred=0, errors=[])
    selected = _import(project, videos, weights, limit, budget, result, report, stop) if videos else None
    todo = []
    for row in result["samples"]:
        data._check(stop)
        if row["reviewed"]:
            result["reviewed"] += 1
            for tag in row["attributes"]:
                if tag in attributes.TAGS:
                    result[tag] += 1
        elif selected is None or row["id"].split("_")[0] in selected:
            todo.append(row)
    todo.sort(key=lambda r: (not r["boxes"], -sum(h in attributes.TAGS for h in r["attribute_hints"])))
    result["pending"] = [r["id"] for r in todo]
    notes = []
    if result["deferred"]:
        notes.append(f"达到本轮上限，另有 {result['deferred']} 段可下次点击继续导入。")

    def finish(status):
        if result["errors"]:
            notes.append(f"遇到 {len(result['errors'])} 项异常 · {result['errors'][0]}")
        result.update(status=status, message="\n".join(notes))
        report(result["message"])
        return result

    if videos and todo:
        notes.insert(0, f"新增 {result['added']} 张，待审核 {len(todo)} 张。优先确认有人画面和男女标签，"
                        "继续时仅使用已确认数据，未审核建议不会自动入训。")
        return finish("review")
    if videos and not selected:
        return finish("error")
    history = project / ".quick_training.json"
    receipt = _read(history)
    detector, appearance = _inventory(project, result, report, stop)
    tasks = []
    for key, title, signature in (("detector", "行人检测", detector), ("attributes", "男女分类", appearance)):
        data._check(stop)
        if signature is None:
            continue
        if key == "detector" and (result["unique"] < 4 or not result["positive"]):
            notes.append(f"行人检测还需确认至少 4 张不同画面并含行人框，现有 {result['unique']} 张，"
                         f"其中含人 {result['positive']} 张。")
            tasks.append("insufficient")
            continue
        if key == "attributes" and min(result["male"], result["female"]) < 4:
            notes.append(f"男女分类需要各 4 张不同且有效的行人图，当前男 {result['male']}、女 {result['female']}。"
                         "可在已确认的人框补标或导入单人照。")
            tasks.append("insufficient")
            continue
        if _unchanged(project, receipt.get(key), signature):
            notes.append(f"{title} · 已确认数据未变，跳过重复训练。")
            tasks.append("unchanged")
            continue
        try:
            report(f"开始{title} · 回放本项目新旧已确认样本")
            if key == "detector":
                model = _train_detector(project, weights, report, stop, result, epochs=epochs, imgsz=imgsz,
                                        batch=batch, initial=initial, trusted_digest=trusted_digest)
                notes.append(result["validation"]["message"])
            else:
                model = Path(attributes.train_attributes(project, epochs=attribute_epochs, progress=report, stop=stop))
                result["attributes"] = model
                result["improved"] = bool(_read(model.parent / "verified.json")["improved"])
                notes.append("男女分类 · " + ("验证改善，已启用新模型。" if result["improved"]
                                               else "验证没有改善，保留原权重。"))
            receipt[key] = dict(data=signature, model=str(model.relative_to(project)), sha256=digest(model))
            _save(history, receipt)
            tasks.append("done")
        except InterruptedError:
            raise
        except Exception as exc:
            result["errors"].append(f"{title} · {exc}")
            report(result["errors"][-1])
    if result["errors"]:
        return finish("partial" if "done" in tasks else "error")
    if "insufficient" in tasks:
        return finish("partial" if "done" in tasks else "insufficient")
    return finish("done" if "done" in tasks else "unchanged")
