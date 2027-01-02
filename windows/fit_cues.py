"""Offline only. Use PA100K folds prepared by sample_pa100k.py outside the project."""
import argparse
import csv
import hashlib
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import attributes
import appearance_cues as cues
import silhouette
from windows import sample_pa100k as sample


def crops(folder, part, shard, shards):
    sample.ROOT = folder
    pf = sample.source(part)
    with (folder/'sample.csv').open(encoding='utf8') as f:
        seen = {r['feature_input_sha256'] for r in csv.DictReader(f)}
    for batch in pf.iter_batches(512, columns=sample.COLS+['image']):
        for row in batch.to_pylist():
            if (row['split'] != part or row['Age18-60'] != 1 or row['AgeLess18'] or row['AgeOver60']
                    or sum(row[a] for a in sample.ANGLES) != 1):
                continue
            if part == 'train' and int(sample.rank(row)[:8],16) % 5:
                continue
            image = cv2.imdecode(np.frombuffer(row['image']['bytes'], np.uint8), cv2.IMREAD_COLOR)
            if not attributes.usable_crop(image):
                continue
            sig = hashlib.sha256(cv2.resize(image, (80,160)).tobytes()).hexdigest()
            if sig in seen:
                continue
            seen.add(sig)
            if int(sig[:8],16) % shards != shard:
                continue
            yield image, int(row['image_name'].split('.')[0]), 1 - row['Female'], next(i for i,a in enumerate(sample.ANGLES) if row[a])


def batches(folder, part, shard, shards):
    pool = []
    for row in crops(folder, part, shard, shards):
        pool.append(row)
        if len(pool) == 24:
            yield pool
            pool = []
    if pool:
        yield pool


def collect(folder, output, shard, shards):
    model = attributes.get_classifier(attributes.BALANCED)
    rows, heads = [], []
    for batch in batches(folder, 'train', shard, shards):
        images = [r[0] for r in batch]
        base = model.run(images).ravel()
        mirror = model.run([cv2.flip(x, 1) for x in images]).ravel()
        features = model.run([cues.head_crop(x) for x in images], 'features').reshape(len(batch), -1)
        for (im, idx, male, _), b, f, vec in zip(batch, base, mirror, features, strict=True):
            rows.append([idx, male, b, f, *silhouette.features(im)])
            heads.append(np.r_[np.float32(idx), vec])
    np.save(output/f'train-{shard}.npy', rows)
    np.save(output/f'head-train-{shard}.npy', heads)
    print(shard, len(rows), flush=True)


def compare(folder, part, shard, shards):
    # Compare the original 2.4.0 head with the packaged decision rule.
    old, new = (attributes.Appearance(attributes.BALANCED) for _ in range(2))
    old.use_cues = False
    counts = np.zeros((2, 3, 2, 3), int)
    for batch in batches(folder, part, shard, shards):
        images = [r[0] for r in batch]
        for k, model in enumerate((old, new)):
            for (_, _, male, view), (tag, score) in zip(batch, model.predict(images), strict=True):
                guess = int(tag == 'male') if score >= .70 else 2
                counts[k, view, male, guess] += 1
    print("Rows: female, male. Columns: female, male, unknown")
    for name, result in zip(('2.4.0', '2.4.1'), counts):
        print(name, part, shard, result.sum(axis=0).tolist(), dict(zip(sample.ANGLES, result.tolist())))


def fit(output):
    import json
    from sklearn.linear_model import LogisticRegression

    def load(prefix):
        return np.concatenate([np.load(path) for path in sorted(output.glob(prefix + '-*.npy'))])

    x, upper = load('train'), load('head-train')
    if len(x) != 14718 or not np.array_equal(x[:,0], upper[:,0]) or len(np.unique(x[:,0])) != len(x):
        raise ValueError('Expected the complete training fold only')
    features = x[:,4:]
    good = features[:,0] > 0
    mean = features[good,1:].mean(axis=0)
    scale = features[good,1:].std(axis=0)
    z = np.clip((features[:,1:] - mean)/scale,-3,3)*features[:,0:1]
    raw = np.clip(x[:,2:4],1.e-6,1-1.e-6)
    logits = np.log(raw/(1-raw)).mean(axis=1)
    labels = x[:,1]
    def logistic(data, reg):
        return LogisticRegression(C=reg, class_weight='balanced', max_iter=500).fit(data, labels)
    shape = logistic(np.c_[logits,z], .01)
    head = logistic(upper[:,1:].astype(np.float64), .001)
    preset = dict(schema=1, shape_names=silhouette.NAMES[1:], mean=mean.tolist(), scale=scale.tolist(),
                  shape=shape.coef_[0,1:].tolist(), intercept=shape.intercept_.tolist(), upper=head.coef_[0].tolist(),
                  upper_bias=head.intercept_.tolist(), train=len(x), train_male=int(labels.sum()))
    cues.PRESET.write_text(json.dumps(preset, indent=2, allow_nan=False)+'\n', encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('action', choices=('collect', 'fit', 'val', 'test'))
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--shards', type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards:
        parser.error('Invalid shard')
    if args.output.resolve().is_relative_to(ROOT) or args.folder.resolve().is_relative_to(ROOT):
        parser.error('Keep photos and features outside the repository')
    args.output.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    if args.action == 'fit':
        fit(args.output)
    elif args.action == 'collect':
        collect(args.folder, args.output, args.shard, args.shards)
    else:
        compare(args.folder, args.action, args.shard, args.shards)
