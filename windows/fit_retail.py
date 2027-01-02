"""Reproduce the dual-scale video head offline. No downloads or changes to active models.

From the project root, with NumPy 2.2.6, SciPy 1.18.1, scikit-learn 1.10.0:
  python windows/fit_retail.py --features FEATURES --tracks METADATA --output reproduced.json
The fit uses a single BLAS thread. The feature directory contains full/ and
upper/ subdirectories. Each contains pa-more.npz (6,000 additional crops in
deterministic rank order, keys x/y/index) and the following arrays:
  pa-train{0,1,2}.npz and shop.npz, each with x[N,512] float32 unit embeddings and
  y[N] (1=male, 0=female). PA archives also contain index[N] (source file names).
  baseline-train.npy and extra-train.npy, float32 arrays [N,3,512] padded with zeros.
The matching METADATA files baseline-train.json and extra-train.json are arrays of
{clip, track, target, best}. best lists up to three [priority,...] entries sorted
by decreasing priority, aligned with axis 1 in the .npy file. Empty tracks are omitted
from the fit. See generate() for local extraction. No logits or predictions are labels.

To extract all features from local originals first (also requires pyarrow and the
packaged retail-vision.onnx), replace --features and --tracks with:
  --raw DATA --cache NEW_DIRECTORY
DATA contains train.parquet, malltrain.json (MALL-VLM train detections), oi/ and
jaad/. Place JAAD_2.0 annotations under jaad/ (revision d2feeac998366e47ecc54e5533c8a3fa61141dda)
and corresponding video_*.mp4 under jaad/JAAD_clips/. Only official training
trajectories are used. PA-100K uses the train file pinned in sample_pa100k.py.

Use oi/<ImageID>.jpg and the Open Images annotation CSVs (see retail_boxes),
or oi/picked.json, an ordered map from ImageID to
{"box":[[label,xmin,ymin,xmax,ymax], ...]} with normalised coordinates.
To prepare the map from Open Images V7, use validation then test in original bbox
CSV order. These source images form a separate Flow26 training set only. Never
evaluate on them. Retain CC BY 2.0 photos with human-confirmed image tags
Shopping mall, Retail, Supermarket, Department store, Grocery store or Shopping.
Use Man (/m/04yx4, male) and Woman (/m/03bt1vf, female) boxes excluding IsGroupOf,
IsDepiction and IsInside. Minimum normalised width .025 and height .09.
Keep original order of first occurrence of each ImageID, then box order per ID.
There are 93 photos before pixel filtering, 88 after. Keep originals, labels,
and feature caches outside the repository. Only fitted coefficients are exported.
"""
import argparse
import csv
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import retail_head as head


def digest(lines):
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def pa_features(data, cache, extract=None, *, extra=False, exclude=()):
    import pyarrow.parquet as pq
    mall = json.loads((data / "malltrain.json").read_bytes())
    heights = {r["image_id"]: r["height"] for r in mall["frames"]}
    scales = [r["bbox"][3] * 720 / heights[r["image_id"]]
              for r in mall["detections"] if r["label"] == "person"]
    if mall["info"]["split"] != "train" or len(scales) != 76029:
        raise ValueError("Expected MALL-VLM train box sizes only")
    # Heights simulate person scale. No demographics inferred from MALL-VLM.
    views = ("Front", "Side", "Back")
    cols = ["image", "image_name", "Age18-60", "AgeLess18", "AgeOver60", "Female", *views, "split"]
    items = []
    for batch in pq.ParquetFile(data / "train.parquet").iter_batches(512, columns=cols):
        for r in batch.to_pylist():
            if (r["split"] != "train" or r["Age18-60"] != 1 or r["AgeLess18"] or
                    r["AgeOver60"] or sum(r[v] for v in views) != 1):
                continue
            key = digest([("flow243:" if extra else "flow242:") + r["image_name"]])
            if int(key[:8], 16) % (5 if extra else 30) == 0:
                items.append((key, r))
    seen, counts, rows = set(exclude), Counter(), []
    for key, r in sorted(items):
        y, v = 1-r["Female"], next(v for v in views if r[v] == 1)
        if counts[y, v] >= (1000 if extra else 300):
            continue
        im = cv2.imdecode(np.frombuffer(r["image"]["bytes"], np.uint8), cv2.IMREAD_COLOR)
        h, w = im.shape[:2]
        sig = hashlib.sha256(cv2.resize(im, (80, 160)).tobytes()).digest()
        if not (h >= 36 and w >= 20 and 1.1 <= h/w <= 5.5) or sig in seen:
            continue
        seen.add(sig)
        counts[y, v] += 1
        target = int(np.clip(round(scales[int(key[8:16], 16) % len(scales)]), 48, 288))
        if target < h:
            im = cv2.resize(im, (max(20, round(w*target/h)), target), interpolation=cv2.INTER_AREA)
        rows.append((head.embedding(im) if extract is None else extract(im, v), y, r["image_name"]))
    if extra:
        x, y, names = zip(*rows)
        np.savez(cache / "pa-more.npz", x=x, y=y, index=names)
        return seen
    for i in range(3):
        x, y, names = zip(*rows[i::3])
        np.savez(cache / f"pa-train{i}.npz", x=x, y=y, index=names)
    return seen


def retail_boxes(folder):
    manifest = folder / "picked.json"
    if manifest.is_file():
        return json.loads(manifest.read_bytes())
    tags = {"Shopping mall", "Retail", "Supermarket", "Department store", "Grocery store", "Shopping"}
    labels = {"/m/04yx4": "male", "/m/03bt1vf": "female"}
    with (folder / "open-class.csv").open(encoding="utf8", newline="") as f:
        names = dict(csv.reader(f))
    people = {}
    for part in ("validation", "test"):
        fold = "val" if part == "validation" else part
        with (folder / f"oidv7-{fold}-annotations-human-imagelabels.csv").open(encoding="utf8", newline="") as f:
            rows = csv.reader(f)
            next(rows)
            ids = {k for k, _, tag, value in rows if float(value) == 1 and names.get(tag) in tags}
        with (folder / f"{part}-images-with-rotation.csv").open(encoding="utf8", newline="") as f:
            ids &= {r["ImageID"] for r in csv.DictReader(f)
                    if r["License"] == "https://creativecommons.org/licenses/by/2.0/"}
        with (folder / f"{part}-annotations-bbox.csv").open(encoding="utf8", newline="") as f:
            for row in csv.DictReader(f):
                k, tag = row["ImageID"], row["LabelName"]
                if (k not in ids or tag not in labels
                        or any(row[a] == "1" for a in ("IsGroupOf", "IsDepiction", "IsInside"))):
                    continue
                x, y, r, b = (float(row[a]) for a in ("XMin", "YMin", "XMax", "YMax"))
                if r-x >= .025 and b-y >= .09:
                    people.setdefault(k, {"box": []})["box"].append([labels[tag], x, y, r, b])
    return people


def shop_features(folder, cache, embed=head.embedding):
    seen, x, y = set(), [], []
    for key, row in retail_boxes(folder).items():
        if len(key) != 16 or any(c not in "0123456789abcdef" for c in key):
            raise ValueError("Invalid Open Images file ID")
        im = cv2.imread(str(folder / (key + ".jpg")))
        height, width = im.shape[:2]
        for label, left, top, right, bottom in row["box"]:
            if label not in ("male", "female") or not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
                raise ValueError("Invalid person annotation")
            crop = im[int(top*height):round(bottom*height), int(left*width):round(right*width)]
            h, w = crop.shape[:2]
            sig = hashlib.sha256(crop.tobytes()).digest()
            if h < 36 or w < 20 or not 1.15 <= h/w <= 5.5 or sig in seen:
                continue
            seen.add(sig)
            x.append(embed(crop))
            y.append(int(label == "male"))
    np.savez(cache / "shop.npz", x=x, y=y)


def top_crops(folder, clip, labels):
    """Replay the two-hit confirmation and sampling cadence in presence.ScreenCounter."""
    from presence import _crop
    by_frame = defaultdict(list)
    xml = ET.parse(folder / "annotations" / (clip + ".xml"))
    for track in xml.findall("track"):
        key = track.findtext('box/attribute[@name="id"]')
        if track.get("label") != "pedestrian" or key not in labels:
            continue
        for box in track.findall("box"):
            if box.get("outside") == "0":
                xy = tuple(float(box.get(a)) for a in ("xtl", "ytl", "xbr", "ybr"))
                by_frame[int(box.get("frame"))].append((key, *xy))
    video = cv2.VideoCapture(str(folder / "JAAD_clips" / (clip + ".mp4")), cv2.CAP_FFMPEG,
                             (cv2.CAP_PROP_N_THREADS, 1))
    hits, last, best = Counter(), {}, defaultdict(list)
    try:
        interval = max(1, round(video.get(cv2.CAP_PROP_FPS)/3))
        for i in range(int(xml.findtext("meta/task/size"))):
            ok, frame = video.read()
            if not ok:
                raise ValueError(f"Missing or incomplete video {clip}")
            for rec in by_frame[i]:
                key = rec[0]
                if hits[key] == 1 and last[key] != i-1:
                    hits[key] = 0
                    best[key].clear()
                last[key] = i
                hits[key] += 1
                if hits[key] > 3 and hits[key] % interval:
                    continue
                sample = _crop(frame, rec, by_frame[i])
                if sample is None:
                    continue
                image, quality, completeness = sample
                priority = quality * completeness
                if priority > 0 and image.shape[1] >= 20:
                    best[key].append((float(priority), image))
                    best[key].sort(key=lambda pair: -pair[0])
                    del best[key][3:]
    finally:
        video.release()
    return {k: best[k] if hits[k] >= 2 else [] for k in labels}


def jaad_features(folder, cache, embed=head.embedding):
    ids = (folder / "split_ids/default/train.txt").read_text().split()
    labels = {}
    for clip in ids:
        if not (clip.startswith("video_") and clip[6:].isdigit()) or clip == "video_0031":
            continue  # official ZIP CRC mismatch on 0031
        attrs = ET.parse(folder / "annotations_attributes" / (clip + "_attributes.xml"))
        labels[clip] = {e.get("id"): e.get("gender") for e in attrs.getroot()
                        if e.get("age") == "adult" and e.get("gender") in ("male", "female")}
    ranked = sorted(labels, key=lambda name: (-len(labels[name]), name))
    for prefix, clips in (("baseline", ranked[:15]), ("extra", ranked[15:60])):
        rows, vectors = [], []
        for clip in clips:
            picks = top_crops(folder, clip, labels[clip])
            for key, target in labels[clip].items():
                z = np.zeros((3, 512), np.float32)
                for j, (_, crop) in enumerate(picks[key]):
                    z[j] = embed(crop)
                rows.append(dict(clip=clip, track=key, target=target, best=[[q] for q, _ in picks[key]]))
                vectors.append(z)
        np.save(cache / (prefix + "-train.npy"), vectors)
        (cache / (prefix + "-train.json")).write_text(json.dumps(rows), encoding="utf8")


def generate(data, cache):
    cv2.setNumThreads(1)
    cache.mkdir(parents=True, exist_ok=False)
    for key, embed in (("full", head.embedding),
                       ("upper", lambda crop: head.embedding(head.upper_crop(crop)))):
        region = cache / key
        region.mkdir()
        seen = pa_features(data, region, lambda im, _: embed(im))
        pa_features(data, region, lambda im, _: embed(im), extra=True, exclude=seen)
        shop_features(data / "oi", region, embed)
        jaad_features(data / "jaad", region, embed)


def source(folder, tracks):
    # Ordered training IDs prevent accidental split swaps or mixing up rows.
    xs, ys, names = [], [], []
    for i in range(3):
        with np.load(folder / f"pa-train{i}.npz", allow_pickle=False) as shard:
            xs.append(shard["x"])
            ys.append(shard["y"])
            names.extend(shard["index"])
    if digest(names) != "699d9676e54429d837f55e34f286100d62d86fa819112a7f1dc1ef5f04502b8c":
        raise ValueError("Unexpected PA train selection or order")
    with np.load(folder / "pa-more.npz", allow_pickle=False) as more:
        if digest(more["index"]) != "a8e45c2d13177b9595446e70c371ae655bf470911fac8192cea58856d3ab8009":
            raise ValueError("Unexpected additional PA training split")
        xs.append(more["x"])
        ys.append(more["y"])
    groups = [(np.concatenate(xs), np.concatenate(ys))]
    with np.load(folder / "shop.npz", allow_pickle=False) as shop:
        groups.append((shop["x"], shop["y"]))
    vectors, labels = [], []
    for prefix, expected in (
        ("baseline", "3aad6a823edd4a30f14329d8b45182bdb93a9e451752cae10cebe7b07eaf424e"),
        ("extra", "3cf0f9ba21ccf66323380a29c6f6a2b998cd6baa81bc90b94103639f08490ad5"),
    ):
        rows = json.loads((tracks / (prefix + "-train.json")).read_bytes())
        ids = [f"{r['clip']}/{r['track']}/{r['target']}" for r in rows]
        values = np.load(folder / (prefix + "-train.npy"), allow_pickle=False)
        if digest(ids) != expected or values.shape != (len(rows), 3, 512):
            raise ValueError("Unexpected JAAD train selection, order or dimensions")
        for row, stack in zip(rows, values, strict=True):
            if not row["best"]:
                continue
            priority = np.asarray([b[0] for b in row["best"]], np.float64)
            if len(priority) > 3 or not np.all(np.isfinite(priority) & (priority > 0)):
                raise ValueError("Invalid JAAD crop priorities")
            vectors.append(np.average(stack[:len(priority)], axis=0, weights=priority**2))
            labels.append(int(row["target"] == "male"))
    groups.append((np.stack(vectors), np.asarray(labels)))
    return groups


def fit(groups):
    """Fit one logistic head. Source weights affect training only, never visitor quotas."""
    from sklearn.linear_model import LogisticRegression
    from threadpoolctl import threadpool_limits
    xs, ys, weights = [], [], []
    # PA crops, retail photos, then one vector per usable JAAD track.
    sizes = ((7800, 3900), (189, 109), (160, 70))
    for (x, y), factor, (n, positive) in zip(groups, (1, 6, 18), sizes, strict=True):
        if (x.shape != (n, 512) or y.shape != (n,) or not np.isfinite(x).all()
                or not np.isin(y, [0, 1]).all() or y.sum() != positive):
            raise ValueError("Training features, labels or source counts do not match")
        xs.extend(x)
        ys.extend(y)
        weights.extend(factor * .5 / np.where(y == 1, y.mean(), 1-y.mean()))
    data = np.asarray(xs, np.float64)
    with threadpool_limits(limits=1, user_api="blas"):
        mean = np.average(data, axis=0, weights=weights)
        model = LogisticRegression(max_iter=500, solver="lbfgs", tol=1e-7)
        # scikit-learn 1.10 renamed the inverse penalty C to the penalty alpha.
        model.set_params(**({"alpha": 10.} if "alpha" in model.get_params() else {"C": .1}))
        model.fit((data-mean)*10, ys, sample_weight=np.asarray(weights))
        weight = model.coef_.ravel() * 10
        bias = float(model.intercept_[0] - mean @ weight)
    return dict(encoder_sha256=head.SHA, positive="male", weight=weight.tolist(), bias=bias)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--features", type=Path, help="Existing offline feature directory")
    mode.add_argument("--raw", type=Path, help="Local dataset directory")
    parser.add_argument("--tracks", type=Path, help="JAAD metadata directory (defaults to --features)")
    parser.add_argument("--cache", type=Path, help="New local feature directory for --raw")
    parser.add_argument("--output", type=Path, required=True, help="New JSON file, never overwritten")
    args = parser.parse_args()
    if args.raw:
        if not args.cache or args.tracks:
            parser.error("--raw requires --cache and cannot use --tracks")
        generate(args.raw, args.cache)
        folder = args.cache
    else:
        if args.cache:
            parser.error("--cache is only for raw extraction")
        folder = args.features
    params = fit(source(folder / "full", args.tracks or folder / "full"))
    upper = fit(source(folder / "upper", args.tracks or folder / "upper"))
    params.update(schema=2, upper_weight=upper["weight"], upper_bias=upper["bias"])
    with args.output.open("x", encoding="utf8", newline="\n") as out:
        out.write(json.dumps(params, separators=(",", ":"), allow_nan=False) + "\n")
    print("SHA-256", hashlib.sha256(args.output.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
