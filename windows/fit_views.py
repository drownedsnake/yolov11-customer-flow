"""Fit three regularised, weak outline classifiers. No test data is used.

Use --raw DIR (same PA train.parquet and MALL-VLM train JSON as fit_retail.py)
to produce three local training shards, or --features to reuse the shards.
Requires the packaged instance and semantic segmentation weights.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import silhouette


def collect(root, cache):
    from windows import fit_retail
    cache.mkdir(parents=True, exist_ok=False)
    def row(im, view):
        vector = silhouette.outline_vector(im)
        return np.r_[vector if vector is not None else np.zeros(8), silhouette.VIEWS.index(view.lower())]
    fit_retail.pa_features(root, cache, extract=row)
    for i in range(3):
        with np.load(cache/f"pa-train{i}.npz", allow_pickle=False) as part:
            x = part['x']
            np.savez(cache/f"shape-train{i}.npz", x=x[:, :8], view=x[:, 8].astype(int),
                     y=part['y'], index=part['index'])


def read(cache, part="train"):
    items = []
    for i in range(3):
        with np.load(cache/f"shape-{part}{i}.npz", allow_pickle=False) as shard:
            items.append(tuple(shard[k] for k in ('x', 'y', 'view', 'index')))
    return tuple(np.concatenate(a) for a in zip(*items, strict=True))


def fit(cache):
    from sklearn.linear_model import LogisticRegression
    from threadpoolctl import threadpool_limits
    x, y, view, names = read(cache)
    if (x.shape != (1800, 8) or len(set(names)) != len(y) or not np.isfinite(x).all()
            or any(((view == i) & (y == k)).sum() != 300 for i in range(3) for k in range(2))):
        raise ValueError("Expected 1,800 distinct PA training crops with known labels and views")
    out = {"columns": list(silhouette.NAMES[1:])}
    for i, pose in enumerate(silhouette.VIEWS):
        take = (view == i) & (x[:, 0] > 0)
        data = x[take]
        mu = data.mean(axis=0)
        scale = np.maximum(data.std(axis=0), .01)
        z = np.clip((data-mu)/scale, -3., 3.)
        with threadpool_limits(1):
            model = LogisticRegression(C=.05, class_weight="balanced", tol=1e-8).fit(z, y[take])
        out[pose] = dict(mean=mu.tolist(), scale=scale.tolist(), weight=model.coef_[0].tolist(),
                         bias=float(model.intercept_[0]), count=len(z))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.raw:
        collect(args.raw, args.features)
    with args.output.open("x", encoding="utf8", newline="\n") as f:
        json.dump(fit(args.features), f, separators=(",", ":"))
        f.write("\n")
