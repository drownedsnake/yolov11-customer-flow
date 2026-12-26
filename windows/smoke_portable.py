"""Exercise the installed, stand-alone app on generated test fixtures without downloading data."""
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.update(TCL_LIBRARY=str(ROOT / "python/tcl/tcl8.6"), TK_LIBRARY=str(ROOT / "python/tcl/tk8.6"))
sys.path.insert(0, str(ROOT))


def check(tmp):
    import tkinter as tk

    import cv2
    import numpy as np

    from detector import get_detector
    from local_app import App
    from train_local import train_project
    from training_ui import Training
    from video_dataset import extract_videos, save_labels

    root = tk.Tk()
    root.withdraw()
    App(root)
    training = tk.Toplevel(root)
    Training(training, lambda model: None, None)
    root.update_idletasks()
    root.destroy()
    project = tmp / "门店 样本"
    clips = []
    for n in (5, 11):
        clip = tmp / f"sample-{n}.avi"
        writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"MJPG"), 4, (192, 192))
        assert writer.isOpened()
        for i in range(n):
            frame = np.full((192, 192, 3), n * 10 + i, dtype=np.uint8)
            x = 10 + 8 * i
            cv2.rectangle(frame, (x, 20), (x + 34, 135), (200, 220, 70), -1)
            writer.write(frame)
        writer.release()
        clips.append(clip)
    samples = extract_videos(project, clips, limit=4, progress=print)
    assert len(samples) == 8
    for item in samples:
        x = 10 + 8 * (item["frame"] - 1)
        save_labels(project, item["id"], [[x, 20, x + 34, 135]])
    try:
        result = train_project(project, epochs=1, imgsz=192, batch=2, progress=print)
    except Exception:
        for log in project.rglob("train.log"):
            print(log.read_text(encoding="utf-8", errors="replace")[-2200:])
        raise
    assert result.is_file() and result.with_suffix(".pt").is_file()
    get_detector(result).detect(frame, 0.25)
    print("Windows portable training and ONNX reload passed.")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        check(Path(tmp))
