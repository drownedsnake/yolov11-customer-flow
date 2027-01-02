"""Fit one local appearance head. Frozen partition and no test-based model selection.
Run from repo root: python windows/train_balanced.py PATH_TO_PA_SUBSET [--test]
Requires train/val/test/{male,female} folders and the PA-100K manifest.
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import attributes as attr
from attribute_worker import fit
from balanced_attributes import evaluate


def load(folder, subsets):
    seen = set()
    with (folder / "sample.csv").open(encoding="utf8") as stream:
        for row in csv.DictReader(stream):
            part = row["split"]
            tag = "female" if row["Female"] == "1" else "male"
            if (tag != row["label"] or row["Female"] not in ("0", "1") or
                    [row[k] for k in ("AgeLess18", "Age18-60", "AgeOver60")] != ["0", "1", "0"] or
                    row["feature_input_sha256"] in seen):
                raise ValueError("Inconsistent PA-100K manifest")
            seen.add(row["feature_input_sha256"])
            if part not in subsets:
                continue
            filename = folder / part / tag / Path(row["image_name"]).name
            if hashlib.sha256(filename.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError("Wrong sample checksum")
            yield attr.decode(filename), int(tag == "male"), part


def evaluate_model(dataset, model):
    clf = attr.get_classifier(model)
    predictions = []
    for i in range(0, len(dataset), 16):
        batch = [x for x, _, _ in dataset[i:i+16]]
        predictions.extend(.5 if tag == "unknown" else p if tag == "male" else 1-p
                           for tag, p in clf.predict(batch))
    return evaluate([y for _, y, _ in dataset], predictions)


def run(folder, test=False):
    if test:
        dataset = list(load(folder, {"test"}))
        for p in (attr.BASE, attr.BALANCED):
            print(p.name, json.dumps(evaluate_model(dataset, p), indent=2))
        return
    from prepare_alternates import pp_classifier
    dataset = list(load(folder, {"train", "val"}))
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        initial = work / "pp.onnx"
        initial.write_bytes(pp_classifier().SerializeToString())
        base = attr.get_classifier(initial)
        y, quality, train, val = [], [], [], []
        with (work/"features.f32").open("wb") as output:
            for start in range(0, len(dataset), 24):
                batch = dataset[start:start+24]
                base.run([x for x, _, _ in batch], "features").tofile(output)
                for image, label, part in batch:
                    (train if part == "train" else val).append(len(y))
                    y.append(label)
                    quality.append(attr.crop_quality(image, True))
        if (len(train),len(val)) != (800,200):
            raise ValueError("Expected the documented 800/200 train/val sets.")
        np.savez(work/"split.npz", y=np.asarray(y, np.float32), train=train, val=val, quality=quality)
        np.savez(work/"initial.npz", **attr._heads(initial))
        (work/"options.json").write_text(json.dumps(dict(epochs=35, device="cpu", grouped=True)))
        fit(work)
        print((work/"progress.txt").read_text(encoding="utf8"))
        metrics = json.loads((work/"metrics.json").read_text())
        print(metrics)
        with np.load(work/"best.npz") as data:
            candidate = work / "candidate.onnx"
            attr._export(candidate, dict(data))
        # New preset selection compares against the shipped 2.3.3 single-crop
        # classifier. The optimizer also reports its distinct starting point
        # (an unmodified PP-Human head) for reproducibility.
        valid = [dataset[i] for i in val]
        prior = evaluate_model(valid, attr.BASE)
        current = evaluate_model(valid, candidate)
        print("2.3.3 validation", prior, "candidate validation", current)
        if any(current[k]["recall"] <= prior[k]["recall"] or current[k]["wrong"] > prior[k]["wrong"]
               for k in ("female", "male")):
            raise ValueError("No two-class improvement over the shipped preset.")
        attr.BALANCED.write_bytes(candidate.read_bytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    run(args.directory, args.test)
