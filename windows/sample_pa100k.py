"""Build local PA-100K benchmark folds. No image is redistributed.
Source: Xihui Liu et al. HydraPlus-Net: Attentive Deep Features for Pedestrian Analysis.
CC BY 4.0, https://github.com/xh-liu/HydraPlus-Net
"""
import csv
import hashlib
import argparse
import re
from collections import Counter
from pathlib import Path
from urllib.request import urlopen
from shutil import copyfileobj

import cv2
import numpy as np
import pyarrow.parquet as pq


ROOT: Path
REPO = "https://huggingface.co/datasets/tuandunghcmut/PA-100K"
REV = "a06cc5e8fddd6a45c03b48cb8074fc852692d24e"
SHA = {
    "train": "ba814bf8edf3467d371851ef7dd05b69ba0b4d43bca3e6ccc07c4c10f32dc254",
    "val": "3fca351cd62b378e4525a963b8cad9652d8b358a001e73a9bdf3d166d8928ddc",
    "test": "8982351b439a7df41a6b6ce902b36b0a1265a53c5738a7b4f295e54bb654a033",
}
ANGLES = ("Front", "Side", "Back")
COLS = ["image_name", "split", "Female", "Age18-60", "AgeLess18", "AgeOver60", *ANGLES]
ROWS = {"train": 80000, "val": 10000, "test": 10000}
SEED = "flow26-pedestrians-01"


def source(split):
    file = ROOT / "data" / f"{split}-00000-of-00001.parquet"
    url = f"{REPO}/resolve/{REV}/data/{file.name}"
    if not file.exists():
        file.parent.mkdir(exist_ok=True)
        with urlopen(url, timeout=120) as response, file.open("xb") as f:
            copyfileobj(response, f)
    with file.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA[split]:
            raise ValueError(f"{split} source checksum mismatch")
    return pq.ParquetFile(file)


def rank(record):
    return hashlib.sha256(f"{SEED}:{record['split']}:{record['image_name']}".encode()).hexdigest()


def process(split, seen, manifest):
    file = source(split)
    raw = file.read(columns=COLS).to_pylist()
    assert len(raw) == ROWS[split]
    assert all(row["split"] == split and re.fullmatch(r"[0-9]{6}\.jpg", row["image_name"]) for row in raw)
    assert all(row["Female"] in (0, 1) for row in raw)
    assert len({row["image_name"] for row in raw}) == len(raw)
    allowed = [(i, row) for i, row in enumerate(raw)
               if row["Age18-60"] == 1 and row["AgeLess18"] == row["AgeOver60"] == 0
               and all(row[key] in (0, 1) for key in ANGLES) and sum(row[key] for key in ANGLES) == 1]
    print(split, "all", dict(Counter(row["Female"] for row in raw)),
          "18–60, single view", dict(Counter(row["Female"] for _, row in allowed)), flush=True)
    targets = (134, 133, 133) if split == "train" else (34, 33, 33)
    images = file.read(columns=["image"])["image"]
    for gender, label in enumerate(("male", "female")):
        out = ROOT / split / label
        out.mkdir(parents=True, exist_ok=True)
        for angle, target in zip(ANGLES, targets):
            group = [(i, row) for i, row in allowed if row["Female"] == gender and row[angle]]
            count = 0
            for i, row in sorted(group, key=lambda pair: rank(pair[1])):
                image = images[i].as_py()
                name, content = row["image_name"], image["bytes"]
                assert name == image["path"] and content[:2] == b"\xff\xd8"
                frame = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
                if frame is None or frame.shape[0] < 32 or frame.shape[1] < 16:
                    continue
                signature = hashlib.sha256(cv2.resize(frame, (80,160)).tobytes()).hexdigest()
                if signature in seen:
                    continue
                seen.add(signature)
                # Keep original JPEGs unchanged. Never put the source files in the project.
                (out / name).write_bytes(content)
                manifest.append({**row, "label": label, "view": angle,
                                 "sha256": hashlib.sha256(content).hexdigest(),
                                 "feature_input_sha256": signature})
                count += 1
                if count == target:
                    break
            assert count == target
        assert len(list(out.glob("*.jpg"))) == sum(targets)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Use a separate private directory outside the repository")
    ROOT = parser.parse_args().directory.resolve()
    if ROOT.is_relative_to(Path(__file__).resolve().parents[1]):
        parser.error("Do not store original images in the application source tree.")
    ROOT.mkdir(parents=True, exist_ok=True)
    if any((ROOT / name).exists() for name in (*ROWS, "sample.csv")):
        parser.error("Please use a fresh directory for the sampled images.")
    seen, manifest = set(), []
    for split in ("test","val","train"):
        process(split, seen, manifest)
    assert len(manifest) == len({row["image_name"] for row in manifest}) == len(seen) == 1200
    with (ROOT/"sample.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)
    print("Sampled", dict(Counter((row["split"], row["label"], row["view"]) for row in manifest)))
