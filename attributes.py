"""On-device appearance estimates, versioned models and reviewed person crops."""
import hashlib
import json
import os
from datetime import datetime
from functools import lru_cache
from pathlib import Path
import sys
import tempfile

import cv2
import numpy as np

from prepare_attributes import BASE
from storage import settings_dir

ACTIVE = settings_dir() / "active-attributes.json"
EXTRA = BASE.with_name("person-attributes-0238.onnx")
BALANCED = BASE.with_name("attributes-balanced.onnx")
TAGS = ("male", "female")
NAMES = {"male": "男", "female": "女", "unknown": "未判定"}


def active_model():
    try:
        state = json.loads(ACTIVE.read_text(encoding="utf8"))
        if not isinstance(state, dict):
            return None
        builtins = {"balanced": BALANCED, "0238": EXTRA}
        p = builtins[state["builtin"]] if "builtin" in state else Path(state["file"])
        if p.is_absolute() and p.is_file() and p.suffix.lower() == ".onnx":
            return p
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return None


def _set_active(path):
    if ACTIVE.resolve() != ACTIVE:
        raise ValueError("男女模型设置不能保存到链接目录。")
    if path is None:
        ACTIVE.unlink(missing_ok=True)
    else:
        path = Path(path).resolve()
        get_classifier(path)
        builtins = {BALANCED: "balanced", EXTRA: "0238"}
        _json(ACTIVE, {"builtin": builtins[path]} if path in builtins else {"file": str(path)})


def _json(p, content):
    p.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=p.parent, delete=False) as f:
        tmp = Path(f.name)
        f.write(json.dumps(content, indent=2, ensure_ascii=False).encode())
    try:
        os.replace(tmp, p)
    finally:
        tmp.unlink(missing_ok=True)


def _cancel(stop):
    if stop is not None and stop.is_set():
        raise InterruptedError("已停止，继续使用原模型。")


class Appearance:
    def __init__(self, path):
        from ort_local import ort
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = 1
        opt.inter_op_num_threads = 1
        self.path = path
        self.use_cues = Path(path).resolve() == BALANCED.resolve()
        self.personal = Path(path).resolve() not in (BASE.resolve(), EXTRA.resolve(), BALANCED.resolve())
        self.session = ort.InferenceSession(str(path), sess_options=opt, providers=["CPUExecutionProvider"])
        meta = self.session.get_modelmeta().custom_metadata_map
        self.pp = meta.get("backbone") == "pphuman-1280"
        if (meta.get("format") != "flow26-appearance-1" or self.session.get_inputs()[0].name != ("rgb" if self.pp else "bgr")
                or [x.name for x in self.session.get_outputs()] != ["male", "features"]):
            raise ValueError("需要 Flow26 男女分类模型，请勿在此处选择行人检测模型。")

    def run(self, crops, output="male"):
        if getattr(self, "pp", False):
            from orientation import preprocess
            return self.session.run([output], {"rgb": preprocess(crops)})[0]
        data = np.stack([cv2.resize(c, (80, 160), interpolation=cv2.INTER_LINEAR) for c in crops])
        x = np.ascontiguousarray(data.transpose(0, 3, 1, 2), dtype=np.float32)
        return self.session.run([output], {"bgr": x})[0]

    def predict(self, crops):
        result = [("unknown", 0.0)] * len(crops)
        quality = [crop_quality(c, getattr(self, "pp", False)) for c in crops]
        valid = [i for i, q in enumerate(quality) if q]
        for j in range(0, len(valid), 24):
            ids = valid[j:j+24]
            batch = [crops[i] for i in ids]
            scores = self.run(batch).ravel()
            if getattr(self, "use_cues", False):
                from appearance_cues import refine
                scores = refine(self, batch, scores)
            for i, p in zip(ids, scores):
                if np.isfinite(p) and 0 <= p <= 1 and p != .5:
                    # Attenuate small, far-away crops instead of forcing a binary label.
                    confidence = .5 + abs(float(p) - .5) * quality[i]
                    result[i] = ("male" if p >= .5 else "female", confidence)
        return result


@lru_cache(maxsize=4)
def _classifier(path, stamp):
    return Appearance(path)


def get_classifier(path=None):
    p = Path(path or active_model() or BASE).resolve()
    if not p.is_file():
        raise FileNotFoundError("缺少男女分类权重，请重新安装 Flow26，或关闭男女统计。")
    return _classifier(p, p.stat().st_mtime_ns)


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verified(r):
    try:
        p = r / "attributes.onnx"
        meta = json.loads((r / "verified.json").read_text(encoding="utf8"))
        return p if p.is_file() and meta["sha256"] == _digest(p) else None
    except (TypeError, KeyError, OSError, ValueError):
        return None


def versions(project):
    d = Path(project) / "attribute_runs"
    return [p for r in sorted(d.glob("*"), reverse=True) if (p := _verified(r))]


def _heads(path):
    import onnx
    try:
        m = onnx.load(str(path), load_external_data=False)
    except Exception as exc:
        raise ValueError("文件损坏或不是 ONNX。新训练请到“训练样本”添加照片或标注录像。") from exc
    meta = {p.key: p.value for p in m.metadata_props}
    if meta.get("task") == "detect" or Path(path).name.lower() in ("best.onnx", "flow26n-person.onnx", "yolo26s.onnx") and meta.get("format") != "flow26-appearance-1":
        raise ValueError("这是行人检测权重，请在“模型与机位”中打开。男女分类训练请到“训练样本”添加照片或标注录像。")
    if meta.get("format") != "flow26-appearance-1":
        raise ValueError("无法作为分类模型导入。请从原项目 attribute_runs 下选择 attributes.onnx。要补充训练数据，请点“合入往期项目”或“选照片”。")
    keys = {"male_weight", "male_bias"}
    if any(a.external_data or a.data_location == onnx.TensorProto.EXTERNAL
           for a in m.graph.initializer if a.name in keys):
        raise ValueError("请选择包含完整权重的单文件 ONNX。")
    vals = {a.name: onnx.numpy_helper.to_array(a).copy() for a in m.graph.initializer if a.name in keys}
    if set(vals) != keys or vals["male_weight"].shape not in ((1, 256, 1, 1), (1, 2048, 1, 1), (1, 1280, 1, 1)) or vals["male_bias"].shape != (1,):
        raise ValueError("属性模型不兼容。请选择本软件导出的 attributes.onnx。")
    if any(not np.isfinite(v).all() for v in vals.values()):
        raise ValueError("属性权重中包含无效数值。")
    return vals


def _export(path, head):
    import onnx
    channels = head["male_weight"].shape[1]
    if channels == 1280:
        from prepare_alternates import pp_classifier
        model = pp_classifier()
    else:
        model = onnx.load(str(EXTRA if channels == 2048 else BASE))
    for param in model.graph.initializer:
        if param.name in head:
            param.CopyFrom(onnx.numpy_helper.from_array(np.asarray(head[param.name], np.float32), param.name))
    onnx.checker.check_model(model)
    path.write_bytes(model.SerializeToString())


def import_model(project, path):
    """Only copy the two known tensors into the trusted base graph."""
    head = _heads(path)
    r = _run_folder(project)
    p = r / "attributes.onnx"
    _export(p, head)
    get_classifier(p)
    _json(r / "verified.json", dict(sha256=_digest(p), source=str(path), imported=True))
    _set_active(p)
    return p


def _run_folder(project):
    folder = Path(project).resolve() / "attribute_runs"
    folder.mkdir(parents=True, exist_ok=True)
    if folder.resolve() != folder:
        raise ValueError("属性训练输出目录不能是链接。")
    return Path(tempfile.mkdtemp(dir=folder, prefix=datetime.now().strftime("%Y%m%d-%H%M%S-%f-")))


def decode(path):
    return cv2.imdecode(np.frombuffer(Path(path).read_bytes(), np.uint8), cv2.IMREAD_COLOR)


def import_photos(project, folder, label, stop=None, progress=None):
    if label not in TAGS:
        raise ValueError("请选择男或女。")
    root = Path(project).resolve() / "attribute_photos"
    dest = root / label
    if dest.resolve() != dest:
        raise ValueError("目标目录不能是链接。")
    dest.mkdir(parents=True, exist_ok=True)
    n = dup = invalid = conflicts = 0
    other = "male" if label == "female" else "female"
    if isinstance(folder, (tuple, list)):
        files = map(Path, folder)
    else:
        folder = Path(folder)
        files = [folder] if folder.is_file() else folder.rglob("*")
    for file in files:
        _cancel(stop)
        if root in file.resolve().parents or not file.is_file() or file.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            continue
        try:
            image = decode(file)
            if not usable_crop(image):
                invalid += 1
                continue
            data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
        except (cv2.error, OSError):
            invalid += 1
            continue
        name = hashlib.sha256(data).hexdigest() + ".jpg"
        if (root / other / name).exists():
            conflicts += 1
            if conflicts == 1:
                first = f"{file.name} 已在{NAMES[other]}样本中，文件名 {name}"
            dup += 1
            continue
        if (dest / name).exists():
            dup += 1
            continue
        with tempfile.NamedTemporaryFile(dir=dest, delete=False) as tmp:
            tmp.write(data)
        os.replace(tmp.name, dest / name)
        n += 1
        if progress and n % 100 == 0:
            progress(f"已导入 {n} 张")
    if conflicts and progress:
        progress(f"{conflicts} 张图片与已有分类冲突，保留原样本。{first}。如需更正，请移除原分类下的该文件再导入。")
    return n, dup, invalid


def usable_crop(crop):
    return (isinstance(crop, np.ndarray) and crop.ndim == 3 and crop.shape[2] == 3
            and crop.shape[0] >= 32 and crop.shape[1] >= 16)


def crop_quality(crop, pp=False):
    if not usable_crop(crop):
        return 0.
    h, w = crop.shape[:2]
    if pp:
        return min(1., w/48) if h >= 36 and .9 <= h/w <= 6 else 0.
    return min(1., w/80) if h >= 72 and w >= 32 and 1.10 < h/w < 5.0 else 0.


def sample_inventory(project, stop=None):
    """Count exactly the same resized, labelled pixels as the feature extractor."""
    from video_dataset import list_samples
    stats = dict.fromkeys(("male", "female", "photo_male", "photo_female", "video_male", "video_female",
                           "small", "invalid", "unknown", "duplicates", "pending", "conflicts"), 0)
    seen = {}
    rows = list_samples(project)
    for row in rows:
        if not row["reviewed"]:
            stats["pending"] += 1
        else:
            stats["unknown"] += sum(tag not in TAGS for tag in row["attributes"])
    for crop, tag, group in _crops(project, rows=rows, stop=stop):
        _cancel(stop)
        if not usable_crop(crop):
            stats["invalid" if crop is None or not crop.size else "small"] += 1
            continue
        key = hashlib.sha256(cv2.resize(crop, (80, 160)).tobytes()).digest()
        origin = "photo_" if group.startswith("photo-") else "video_"
        if key in seen:
            previous = seen[key]
            if previous and previous[1] != tag:
                stats[previous[0]+previous[1]] -= 1
                stats[previous[1]] -= 1
                stats["conflicts"] += 1
                seen[key] = None
            else:
                stats["duplicates"] += 1
            continue
        seen[key] = (origin, tag)
        stats[tag] += 1
        stats[origin+tag] += 1
    return stats


def _crops(project, rows=None, stop=None):
    from video_dataset import list_samples
    for row in list_samples(project) if rows is None else rows:
        _cancel(stop)
        if not row["reviewed"]:
            continue
        tags = row.get("attributes") or []
        if not any(t in TAGS for t in tags):
            continue
        image = decode(row["image"])
        if image is None:
            raise ValueError(f"无法读取标注图片 {row['id']}")
        for box, tag in zip(row["boxes"], tags):
            if tag in TAGS:
                x, y, x2, y2 = map(round, box)
                yield image[y:y2, x:x2], tag, row["id"].split("_")[0]
    for tag in TAGS:
        for p in sorted((Path(project) / "attribute_photos" / tag).glob("*.jpg")):
            _cancel(stop)
            try:
                item = decode(p) if p.resolve() == p else None
            except (OSError, cv2.error):
                item = None
            yield item, tag, "photo-" + p.stem


def _split(labels, groups):
    """Hold out whole videos where possible, otherwise hold out distinct crops per class."""
    by_group = {}
    for i, g in enumerate(groups):
        by_group.setdefault(g, []).append(i)
    y = np.asarray(labels, np.int32)
    totals = np.bincount(y, minlength=2)
    if min(totals) < 4:
        raise ValueError(f"至少需要男女各 4 张已确认且不同的行人图。当前男 {totals[1]}、女 {totals[0]}。")
    rng = np.random.default_rng(261)
    val, selected = [], np.zeros(2, int)
    for g in rng.permutation(list(by_group)):
        ids = by_group[g]
        counts = np.bincount(y[ids], minlength=2)
        if min(totals-selected-counts) >= 2 and np.any((counts > 0) & (selected < totals * .2)):
            val.extend(ids)
            selected += counts
    grouped = min(selected) > 0
    if not grouped:
        val = []
        for c in range(2):
            ids = rng.permutation(np.flatnonzero(y == c))
            val.extend(ids[:max(1, len(ids)//5)])
    return np.setdiff1d(np.arange(len(y)), val), np.asarray(sorted(val)), grouped


def _features(project, run, stop, report):
    base = get_classifier(active_model() or BASE)
    quality, deployed = [], []
    seen, labels, groups, pending = {}, [], [], []
    ignored = 0
    with (run / "features.f32").open("wb") as out:
        def flush():
            feature = base.run(pending, "features")
            if not np.isfinite(feature).all():
                raise ValueError("行人图片特征包含无效数据。")
            feature.tofile(out)
            # A local head runs without the bundled second pass. Require it
            # to beat the classifier the user actually has on this split.
            if getattr(base, "use_cues", False) is True:
                for tag, score in base.predict(pending):
                    deployed.append(score if tag == 'male' else 1-score if tag == 'female' else .5)
            pending.clear()
        for crop, label, group in _crops(project):
            _cancel(stop)
            if not usable_crop(crop):
                ignored += 1
                continue
            resized = cv2.resize(crop, (80, 160))
            key = hashlib.sha256(resized.tobytes()).digest()
            if key in seen:
                if seen[key] != label:
                    raise ValueError("发现完全相同的裁剪图被标成不同类别，请先更正标注。")
                ignored += 1
                continue
            seen[key] = label
            quality.append(crop_quality(crop, getattr(base, "pp", False) is True))
            labels.append(int(label == "male"))
            groups.append(group)
            pending.append(crop if getattr(base, "pp", False) is True else resized)
            if len(pending) >= 24:
                flush()
                report(f"已提取 {len(labels)} 个已确认样本的特征…")
        if pending:
            flush()
    train, val, grouped = _split(labels, groups)
    np.savez(run / "split.npz", y=np.asarray(labels, np.float32), train=train, val=val, quality=np.array(quality),
             deployed=np.asarray(deployed))
    report(f"男女模型 · 训练 {len(train)}，验证 {len(val)}，去重或尺寸过小跳过 {ignored}")
    if not grouped:
        report("视频来源不足，改按不同裁剪图划分，验证可能偏乐观。")
    return dict(male=sum(labels), female=len(labels)-sum(labels), train=len(train), val=len(val),
                ignored=ignored, grouped=bool(grouped))


def train_attributes(project, progress=None, stop=None, epochs=20, **kwargs):
    from train_local import _run_child, _select_device
    run = _run_folder(project)
    report = progress or (lambda s: None)
    try:
        _cancel(stop)
        prev = active_model() or BASE
        meta = _features(project, run, stop, report)
        if prev != (active_model() or BASE):
            raise ValueError("当前分类模型已变更，请重新开始训练。")
        np.savez(run / "initial.npz", **_heads(prev))
        report(f"从 {prev.name} 继续训练，回放本项目已确认的历史样本。")
        binary = Path(sys.executable)
        if binary.name.lower() == "pythonw.exe":
            binary = binary.with_name("python.exe")
        env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", OMP_NUM_THREADS="2")
        env.pop("PYTHONHOME", None)
        env.pop("PYTHONPATH", None)
        hw = _select_device("auto", binary, run, env, report, stop)
        for attempt in range(2):
            _cancel(stop)
            _json(run / "options.json", dict(device=hw["device"], grouped=meta["grouped"], epochs=max(1, min(int(epochs), 200))))
            log = run / (hw["device"] + ".log")
            code = _run_child(binary, "attribute_worker.py", run, run,
                              dict(env, CUDA_VISIBLE_DEVICES=hw.get("visible", "-1")), log, stop, report)
            if code == 0:
                break
            if hw["device"] != "cuda":
                raise RuntimeError(f"属性训练失败，请查看 {log}")
            report("显卡任务异常，保留日志并用 CPU 重新训练。")
            hw = {"device": "cpu", "name": "CPU"}
        _cancel(stop)
        scores = json.loads((run / "metrics.json").read_text(encoding="utf8"))
        output = run / "attributes.onnx"
        with np.load(run / "best.npz", allow_pickle=False) as f:
            _export(output, dict(f))
        with np.load(run / "split.npz") as f:
            first = int(f["val"][0])
        with np.load(run / "best.npz") as f:
            shape = (256, 10, 5) if f["male_weight"].shape[1] == 256 else (f["male_weight"].shape[1], 1, 1)
            features = np.memmap(run / "features.f32", mode="r", dtype=np.float32).reshape(-1, *shape)
            score = np.max((features[first] * f["male_weight"][0]).sum(0)) + f["male_bias"][0]
        del features
        if not np.isfinite(score) or abs(float(score)-scores["first_score"]) > 0.002:
            raise ValueError("分类权重检查失败。")
        attr = get_classifier(output)
        if not np.isfinite(attr.run([np.zeros((160, 80, 3), np.uint8)])).all():
            raise ValueError("导出检查未通过。")
        _cancel(stop)
        if prev != (active_model() or BASE):
            scores.update(improved=False, reason="训练期间模型已变更，未覆盖当前选择。")
        _json(run / "verified.json", dict(meta, **scores, device=hw, source=str(prev), sha256=_digest(output)))
        if scores["improved"]:
            _set_active(output)
        report(scores["reason"])
        return output
    finally:
        for name in ("features.f32", "split.npz", "initial.npz", "best.npz"):
            (run / name).unlink(missing_ok=True)
