"""One-click local sampling and independent, reviewed-only detector / appearance updates."""
import hashlib
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np

import attributes
import video_dataset as data
from detector import DEFAULT_MODEL, get_detector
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
        if not attributes.usable_crop(crop):
            continue
        key = hashlib.sha256(cv2.resize(crop, (80, 160)).tobytes()).hexdigest()
        if key in crops and crops[key] != tag:
            raise ValueError("同一张行人图同时标为男和女，请更正冲突后继续分类训练。")
        if key not in crops:
            crops[key] = tag
            result[tag] += 1
    return _fingerprint(crops)


CONFIDENCE = .25
MATCH_IOU = .5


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
        if best >= MATCH_IOU:
            match += 1
            remaining.pop(index)
    return np.array([match, len(predictions)-match, len(remaining)], dtype=np.int64)


def _truth(path):
    boxes = []
    for n, row in enumerate(path.read_text(encoding="utf8").splitlines(), 1):
        if not row.strip():
            continue
        try:
            kind, x, y, w, h = map(float, row.split())
            box = [x-w/2, y-h/2, x+w/2, y+h/2]
            # The writer rounds normalized YOLO coordinates to ten significant digits.
            if (kind != 0 or not -1e-9 <= box[0] < box[2] <= 1+1e-9
                    or not -1e-9 <= box[1] < box[3] <= 1+1e-9 or box in boxes):
                raise ValueError
        except ValueError:
            raise ValueError(f"请检查验证标注 {path.name} 第 {n} 行，存在无效或重复行人框。") from None
        boxes.append(box)
    return boxes


def _training_run(path):
    path = Path(path).resolve()
    if path.parts[-3:] == ("run", "weights", "best.onnx"):
        return path.parents[2]
    return None


def _holdout(folder, stop):
    records = []
    seen = set()
    for image in sorted((folder / "images" / "val").glob("*.jpg")):
        data._check(stop)
        label = folder / "labels" / "val" / (image.stem + ".txt")
        if image.resolve() != image or label.resolve() != label or not label.is_file():
            raise ValueError(f"验证图片或标签缺失、路径无效：{image.name}")
        checksum = digest(image)
        if checksum in seen:
            raise ValueError("验证集含重复画面，请重新生成去重后的训练批次。")
        seen.add(checksum)
        records.append((image, checksum, _truth(label)))
    return records


def _check_split(folder, records, config, stop):
    held = {checksum for _, checksum, _ in records}
    train = list((folder / "images" / "train").glob("*.jpg"))
    if len(train) != config.get("train_images", len(train)):
        raise ValueError("训练集数量与训练记录不一致，请恢复原始数据集。")
    for image in train:
        data._check(stop)
        if image.resolve() != image or digest(image) in held:
            raise ValueError("训练集与验证集存在相同画面或无效路径，请重新划分数据集。")


def check_detector(model, weights=None, progress=None, stop=None, *, dataset=None):
    """Compare two actual ONNX detectors on one immutable reviewed holdout.

    Counts are per frame, before tracking. A tie is never a reason to switch.
    """
    start = time.perf_counter()
    report = progress or (lambda text: None)
    data._check(stop)
    folder = (Path(dataset) if dataset is not None else Path(model).parents[2] / "dataset").resolve()
    config = _read(folder.parent / "config.json")
    records = _holdout(folder, stop)
    detail = dict(activate=False, images=len(records), positives=sum(bool(row[2]) for row in records),
                  threshold=CONFIDENCE, iou=MATCH_IOU, hard_cases=[],
                  dataset_sha256=_fingerprint([(image.name, checksum, truth) for image, checksum, truth in records]))
    for prefix in ("old_", "new_"):
        for field in ("tp", "fp", "fn", "precision", "recall", "f1", "mae", "seconds", "sha256"):
            detail[prefix + field] = None

    def finish(message):
        data._check(stop)
        detail.update(message=message, seconds=time.perf_counter() - start)
        return detail

    if config.get("include_unreviewed") is not False:
        return finish("验证集包含未确认标注或缺少审核记录，保留原模型。")
    if detail["positives"] < 3:
        return finish("含行人的验证图少于 3 张，保留原模型。")
    if len(records) != config.get("val_images", len(records)):
        raise ValueError("验证集数量与训练记录不一致，请恢复原始数据集。")
    _check_split(folder, records, config, stop)
    baseline = Path(weights or DEFAULT_MODEL)
    detail["old_sha256"], detail["new_sha256"] = digest(baseline), digest(model)
    if detail["old_sha256"] == detail["new_sha256"]:
        return finish("两个模型内容相同，保留当前版本。")
    # If the held-out split moved, a local model may have trained on these frames.
    for path in (model, baseline):
        run = _training_run(path)
        if not run or not (run / "config.json").is_file() or run / "dataset" == folder:
            continue
        source = _read(run / "config.json")
        if path == model and source.get("include_unreviewed") is not False:
            return finish("候选模型使用了未确认标注，保留原模型。")
        _check_split(run / "dataset", records, source, stop)
    report(f"正在对比新旧行人模型 · 同一验证集 {len(records)} 张")
    detectors = (get_detector(weights), get_detector(model))
    totals = np.zeros((2, 4), np.int64)
    elapsed = [0., 0.]
    cases = []
    for i, (image, checksum, boxes) in enumerate(records, 1):
        data._check(stop)
        raw = image.read_bytes()
        if hashlib.sha256(raw).hexdigest() != checksum:
            raise ValueError(f"验证图已变更：{image.name}")
        frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError(f"无法读取验证图 {image.name}")
        h, w = frame.shape[:2]
        truth = np.asarray(boxes).reshape(-1, 4) * [w, h, w, h]
        row = dict(image=image.relative_to(folder).as_posix(), truth=len(boxes))
        for j, prefix in enumerate(("old", "new")):
            data._check(stop)
            tick = time.perf_counter()
            predictions = detectors[j].detect(frame, CONFIDENCE)
            elapsed[j] += time.perf_counter() - tick
            if len(predictions) and not np.isfinite(predictions).all():
                raise ValueError("检测输出有无效数值，已停止对比。")
            tp, fp, fn = map(int, _score(predictions, truth))
            totals[j] += (tp, fp, fn, abs(fp - fn))
            row.update({prefix+"_tp": tp, prefix+"_fp": fp, prefix+"_fn": fn})
        if row["old_fp"] or row["old_fn"] or row["new_fp"] or row["new_fn"]:
            cases.append(row)
        if i % 25 == 0:
            report(f"行人模型对比 · {i}/{len(records)} 张")
    if detail["old_sha256"] != digest(baseline) or detail["new_sha256"] != digest(model):
        raise ValueError("对比期间模型文件发生变化，请重新对比。")
    for j, prefix in enumerate(("old_", "new_")):
        tp, fp, fn, error = map(int, totals[j])
        metrics = dict(tp=tp, fp=fp, fn=fn, precision=tp/max(1, tp+fp), recall=tp/max(1, tp+fn),
                       f1=2*tp/max(1, 2*tp+fp+fn), mae=error/len(records), seconds=elapsed[j])
        detail.update({prefix + key: value for key, value in metrics.items()})
    cases.sort(key=lambda r: (-r["new_fn"], -r["new_fp"], -r["old_fn"], -r["old_fp"], r["image"]))
    detail["hard_cases"] = cases[:20]
    changes = (detail["new_f1"] - detail["old_f1"], detail["new_recall"] - detail["old_recall"],
               detail["old_mae"] - detail["new_mae"])
    detail["activate"] = detail["new_f1"] > 0 and min(changes) >= 0 and max(changes) > 0
    return finish(f"检测 F1 {detail['old_f1']:.3f} → {detail['new_f1']:.3f}，"
                  f"召回率 {detail['old_recall']:.3f} → {detail['new_recall']:.3f}，"
                  f"每帧人数平均绝对误差 {detail['old_mae']:.3f} → {detail['new_mae']:.3f}。"
                  + ("通过对比。" if detail["activate"] else "指标持平、回退或未检出行人，保留原模型。"))


def _active_start(project, weights):
    """Follow rollbacks. Do not resume a rejected or unrelated training run."""
    run = _training_run(weights) if weights else None
    if not run or run.parent != Path(project).resolve() / "training":
        return "base"
    info = _read(run / "verified.json")
    if not info.get("state_sha256"):
        return "base"
    state = Path(weights).resolve().with_name("person_state.npz")
    if state.resolve() != state or digest(state) != info["state_sha256"] or digest(weights) != info.get("sha256"):
        raise ValueError("当前模型或续训快照已变更，请选择其他版本。")
    return state


def _train_detector(project, weights, progress, stop, result, **options):
    if options.get("initial", "auto") == "auto":
        options["initial"] = _active_start(project, weights)
    options.setdefault("device", "auto")
    options.setdefault("include_unreviewed", False)
    candidate = Path(train_project(project, **options, candidate_only=True, progress=progress, stop=stop))
    result["detector"] = candidate
    run = candidate.parents[2]
    result["validation"] = validation = check_detector(candidate, weights, progress, stop)
    data._check(stop)
    result["activate"] = False
    marker = run / "quick_candidate.json"
    if validation["activate"]:
        checked = digest(candidate)
        if _read(marker).get("sha256") != checked or validation.get("new_sha256", checked) != checked:
            raise ValueError("候选模型已变更，未启用。")
    _save(run / "quick_validation.json", validation)
    data._check(stop)
    if validation["activate"]:
        os.replace(marker, run / "verified.json")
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
