"""End-to-end portable runtime checks on generated fixtures, never user data.

Run with python -s -B windows/smoke_v2.py. Pass --no-gui on headless hosts.
This checks wiring and file integrity, not detection or classification accuracy.
"""

import json
import multiprocessing as mp
import os
import sys
import tempfile
from contextlib import chdir
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def make_clips(folder):
    import cv2
    import numpy as np

    folder.mkdir()
    paths = []
    for name, n, width, height in (("门口 2.avi", 7, 192, 192), ("门口 10.avi", 11, 320, 240)):
        target = folder / name
        # Use ASCII only for the encoder. Check Unicode paths on actual reads.
        writer = cv2.VideoWriter("fixture.avi", cv2.VideoWriter_fourcc(*"MJPG"), 5, (width, height))
        try:
            assert writer.isOpened(), "MJPG encoding is unavailable"
            for i in range(n):
                frame = np.full((height, width, 3), n * 8 + i, np.uint8)
                x = 12 + 8*i
                cv2.rectangle(frame, (x, 24), (x+44, 148), (200, 220, 70), -1)
                writer.write(frame)
        finally:
            writer.release()
        Path("fixture.avi").rename(target)
        paths.append(target)
    return paths


def exercise_windows(tmp, paths, project):
    import time
    import tkinter as tk
    from tkinter import messagebox
    from unittest.mock import patch

    import local_app
    import storage
    from attributes_ui import open_attributes
    from openpyxl import load_workbook
    from training_ui import Training

    root = tk.Tk()
    errors = []
    report = storage.reports_dir() / "checkbox.xlsx"
    root.report_callback_exception = lambda kind, value, tb: errors.append(f"{kind.__name__}: {value}")

    def unexpected_dialog(title, message, **kwargs):
        raise AssertionError(f"{title}: {message} (inputs={paths!r}, output={report})")

    def diagnostic():
        rows = [(app.table.set(i, "clip"), app.table.set(i, "state")) for i in app.table.get_children()]
        return (f"inputs={paths!r}, output={report}, checked={app.checked}, "
                f"run_videos={getattr(app, 'run_videos', None)!r}, rows={rows!r}, "
                f"button={app.action.state()}, status={app.status.cget('text')!r}, errors={errors!r}")

    try:
        with patch.object(local_app, "ACTIVE_MODEL", storage.settings_dir() / "active.json"), patch.object(
                messagebox, "showerror", side_effect=unexpected_dialog), patch.object(
                messagebox, "showwarning", side_effect=unexpected_dialog):
            app = local_app.App(root)
            root.update()
            assert app.weights is None and app.current_model.cget("text") == "YOLO26s"
            assert app.data_folder.winfo_viewable()
            with patch.object(app, "show_directory") as show:
                app.data_folder.invoke()
                show.assert_called_once_with(storage.DATA_ROOT)
            assert app.credit.winfo_viewable() and app.credit.cget("text") == "copyright@drownedsnake"
            assert app.credit.winfo_width() >= app.credit.winfo_reqwidth()
            assert app.brand.winfo_viewable() and app.logo.width() == 40
            assert app.question.winfo_viewable() and app.question.winfo_width() >= app.question.winfo_reqwidth()
            with patch("local_app.webbrowser.open", return_value=True) as browser:
                app.question.invoke()
                browser.assert_called_once_with("https://github.com/drownedsnake/yolov11-customer-flow/issues/new?labels=question", new=2)
            with patch("local_app.webbrowser.open", side_effect=OSError), \
                    patch.object(messagebox, "askyesno", return_value=True), \
                    patch.object(root, "clipboard_clear") as clear, patch.object(root, "clipboard_append") as copy:
                app.question.invoke()
                clear.assert_called_once_with()
                copy.assert_called_once_with(local_app.QUESTION_URL)
            app.load_videos(paths, paths[0].parent)
            root.update()
            assert app.videos == paths and app.first.size == (192, 192), diagnostic()
            table_left = app.table.winfo_rootx()
            canvas_right = app.canvas.winfo_rootx() + app.canvas.winfo_width()
            assert app.table.winfo_viewable() and table_left >= canvas_right, (
                f"Expected list right of preview, {table_left=} {canvas_right=}. {diagnostic()}")
            assert app.checked == {0, 1} and not app.action.instate(["disabled"]), diagnostic()
            assert app.screen and app.settings()["line"] == [] and app.counts["背面"].winfo_viewable()
            app.preset(False, example=True)
            assert app.exclusion and app.settings()["exclude_roi"] == app.exclusion
            app.full_frame()
            assert not app.settings()["exclude_roi"] and not app.settings()["roi"]
            app.count_mode.set("crossing")
            app.change_count_mode()
            root.update()
            assert app.settings()["line"] and app.counts["正向"].winfo_viewable()
            app.count_mode.set("screen")
            app.change_count_mode()
            root.update()
            app.mark_all("none")
            assert not app.checked and app.action.instate(["disabled"]), diagnostic()
            app.mark_all("all")
            assert app.checked == {0, 1} and not app.action.instate(["disabled"]), diagnostic()
            app.table.selection_set("1")
            app.select_row()
            root.update()
            assert app.video == paths[1] and app.first.size == (320, 240), diagnostic()
            app.custom.set(True)
            app.scope()
            app.points = [(10, 170), (150, 120), (300, 170)]
            app.region = [(0, 0), (319, 0), (319, 239), (0, 239)]
            app.save_gate()
            assert app.overrides[str(paths[1])] == app.current_gate(), diagnostic()

            # Preview selection must not decide which clips are processed.
            app.toggle_row(1)
            first_only = app.settings()
            assert app.checked == {0} and first_only["videos"] == paths[:1], diagnostic()
            assert not first_only["overrides"], diagnostic()
            app.mark_all("invert")
            options = app.settings()
            assert app.checked == {1} and options["videos"] == paths[1:], diagnostic()
            assert options["overrides"] == {str(paths[1]): dict(app.current_gate(), line=[])}, diagnostic()
            assert options["count_mode"] == "screen" and options["line"] == []
            # Start directly from the action button. Nothing is written before explicit save.
            app.action.invoke()
            assert app.running and app.output is None and app.report_dialog is None, diagnostic()
            deadline = time.monotonic() + 180
            while app.running:
                root.update()
                if errors or time.monotonic() >= deadline:
                    app.stop.set()
                    raise AssertionError(f"GUI job failed or timed out. {diagnostic()}")
                time.sleep(.02)
            assert app.run_videos == paths[1:] and not errors, diagnostic()
            assert [r["video"] for r in app.results] == [paths[1].name], diagnostic()
            assert app.results[0]["model"] == "yolo26s.onnx", diagnostic()
            skipped = app.table.set("0", "state")
            assert "跳过" in skipped or "未选" in skipped, diagnostic()
            assert "完成" in app.table.set("1", "state"), diagnostic()
            assert app.credit.winfo_viewable() and app.credit.cget("text") == "copyright@drownedsnake"
            assert app.output is None and not report.exists(), diagnostic()
            dialog = app.report_dialog
            assert dialog.win.winfo_exists() and "back" not in dialog.fields, diagnostic()
            dialog.fields["place"].set("门口")
            dialog.fields["date_label"].set("2026-12-25")
            dialog.fields["start"].set("08:30")
            assert Path(dialog.fields["path"].get()).parent == storage.monthly_reports()
            external = paths[0].parent / "禁止外写.xlsx"
            dialog.fields["path"].set(str(external))
            dialog.save_button.invoke()
            assert not dialog.busy and not external.exists()
            dialog.fields["path"].set("")
            dialog.save_button.invoke()
            assert not dialog.busy and "保存位置" in dialog.notice.cget("text"), diagnostic()
            dialog.cancel()
            root.update()
            assert not app.export.instate(["disabled"]) and not report.exists(), diagnostic()
            with patch.object(messagebox, "askyesno", return_value=False):
                app.close()
                assert root.winfo_exists() and app.results, diagnostic()
            app.export.invoke()
            root.update()
            dialog = app.report_dialog
            assert dialog.fields["place"].get() == "门口" and dialog.fields["start"].get() == "08:30"
            with patch("save_report.filedialog.asksaveasfilename", return_value=str(report)):
                dialog.browse()
            assert not report.exists()
            with patch("save_report.write_flow_report", side_effect=PermissionError):
                dialog.save_button.invoke()
                while dialog.busy and not errors and time.monotonic() < deadline:
                    root.update()
                    time.sleep(.02)
                assert not dialog.busy and not report.exists() and "无法写入" in dialog.notice.cget("text")
            dialog.save_button.invoke()
            while dialog.busy and not errors and time.monotonic() < deadline:
                root.update()
                time.sleep(.02)
            assert not errors and app.output == report and report.is_file() and report.stat().st_size, diagnostic()
            book = load_workbook(report, read_only=True, data_only=True)
            try:
                assert "出现明细" in book.sheetnames and "过线明细" not in book.sheetnames, book.sheetnames
                assert "门口 2026-12-25" in book["汇总"]["A1"].value
                assert book["视频明细"]["C3"].value == "2026-12-25 08:30:00"
                names = [row[0] for row in list(book["视频明细"].values)[2:]]
                assert names == [paths[1].name], f"Excel rows={names!r}. {diagnostic()}"
            finally:
                book.close()
            print(f"Checked clip only: {diagnostic()}", flush=True)
            from quick_ui import QuickTraining
            assert app.split_labels["forward"].winfo_viewable() and app.split_labels["reverse"].winfo_viewable()
            assert app.results[0]["screen_direction"] == "down"
            assert "男" in app.split_labels["forward"].cget("text") and "女" in app.split_labels["reverse"].cget("text")
            quick_project = storage.training_project()
            quick = QuickTraining(tk.Toplevel(root), app.use_model, None, paths[1:], quick_project)
            assert quick.credit.cget("text") == "copyright@drownedsnake"
            quick.begin(paths[1:])
            while quick.task and not errors and time.monotonic() < deadline:
                root.update()
                time.sleep(.02)
            assert not errors and not quick.task and quick.pending and quick.samples, diagnostic()
            assert quick.question.winfo_viewable()
            with patch("local_app.webbrowser.open", return_value=True) as browser:
                quick.question.invoke()
                browser.assert_called_once_with(local_app.QUESTION_URL, new=2)
            assert all(row["video"] == paths[1].name for row in quick.samples)
            quick.buttons[-1].invoke()
            root.update()
            assert quick.reviewed == 1 and len(quick.pending) == len(quick.samples) - 1, diagnostic()
            quick.close()
            print("One-click import and annotation passed.", flush=True)
            window = tk.Toplevel(root)
            trainer = Training(window, lambda p: None, None)
            root.update()
            while trainer.task and not errors and time.monotonic() < deadline:
                root.update()
                time.sleep(.02)
            assert not errors and trainer.project == quick_project and len(trainer.samples) == len(quick.samples)
            assert trainer.question.winfo_viewable()
            with patch("local_app.webbrowser.open", return_value=True) as browser:
                trainer.question.invoke()
                browser.assert_called_once_with(local_app.QUESTION_URL, new=2)
            window.destroy()
            window = open_attributes(root, project)
            root.update()
            window.destroy()
            root.update_idletasks()
            assert not errors, errors
            assert set(paths[0].parent.iterdir()) == set(paths)
    finally:
        root.destroy()
    print("Desktop app loaded the clips and both training windows.", flush=True)


def train_appearance(tmp, project):
    import cv2
    import numpy as np
    from attributes import TAGS, _set_active, get_classifier, import_photos, train_attributes, versions

    rng = np.random.default_rng(837)
    previous = None
    for step in (1, 2):
        for label in TAGS:
            folder = tmp / f"照片 {label}"
            folder.mkdir(exist_ok=True)
            count = 5 if step == 1 else 1
            for i in range(count):
                pixels = rng.integers(0, 90, (160, 80, 3), dtype=np.uint8)
                pixels[:, :, int(label == "male")] += 100
                ok, encoded = cv2.imencode(".png", pixels)
                assert ok
                (folder / f"样本-{step}-{i}.png").write_bytes(encoded.tobytes())
            # The second import includes the earlier photos. They must not duplicate.
            assert import_photos(project, folder, label) == (count, 0 if step == 1 else 5, 0)
        model = train_attributes(project, epochs=2, progress=print)
        meta = json.loads((model.parent / "verified.json").read_text(encoding="utf8"))
        assert model.is_file() and len(versions(project)) == step
        assert meta["male"] == meta["female"] == 4 + step
        if previous:
            assert previous.is_file() and Path(meta["source"]) == previous
        predictions = get_classifier(model).predict([pixels, pixels])
        assert len(predictions) == 2 and all(0 <= score <= 1 for _, score in predictions)
        _set_active(model)  # Explicitly choose this candidate for the incremental round.
        previous = model
    print("Two rounds of appearance training, deduplication, replay and ONNX reload passed.", flush=True)
    return previous


def train_person(paths, project):
    import numpy as np
    from detector import get_detector
    from train_local import train_project
    from training_state import latest_checkpoint
    from video_dataset import extract_videos, save_labels

    samples = extract_videos(project, paths, limit=4, suggest=True, progress=print)
    assert len(samples) == 8
    for sample in samples:
        x = 12 + 8*(sample["frame"]-1)
        save_labels(project, sample["id"], [[x, 24, x+44, 148]], attributes=["unknown"])
    model = train_project(project, epochs=1, imgsz=192, batch=2, progress=print)
    assert model.is_file() and model.with_suffix(".pt").is_file()
    assert latest_checkpoint(project) == model.with_name("person_state.npz")
    get_detector(model).detect(np.zeros((192, 192, 3), np.uint8), .25)
    print("Detector training, data-only checkpoint and ONNX reload passed.", flush=True)
    return model


def inspect_batch(tmp, paths, person, appearance):
    from openpyxl import load_workbook

    from batch_flow import list_videos, run_batch
    from reporting import write_flow_report

    assert list_videos(paths[0].parent) == paths
    custom = dict(line=[(10, 170), (150, 120), (300, 170)], reference_size=(320, 240),
                  roi=[(0, 0), (319, 0), (319, 239), (0, 239)])
    states = []
    rows = run_batch(paths, [(0, 110), (100, 70), (191, 110)], reference_size=(192, 192),
                     roi=[(1, 1), (188, 1), (184, 188), (1, 188)], workers=2,
                     root=paths[0].parent, start_time=datetime(2026, 12, 30, 23, 59, 59),
                     progress=lambda info: states.append(info["state"]), weights=person,
                     attribute_model=appearance, classify=True, overrides={str(paths[1]): custom})
    assert states.count("done") == 2, [row.get("error") for row in rows]
    assert [row["video"] for row in rows] == [p.name for p in paths]
    assert [row["decoded_frames"] for row in rows] == [7, 11]
    assert rows[1]["line"] == "10,170,150,120,300,170"
    assert all(row["roi"] and row["male"] + row["female"] + row["unknown"] == row["total_crossings"]
               for row in rows)
    # A synthetic clip may contain no automatic detections. Exercise manual
    # additions through the same ledger that the review window writes.
    rows[0]["additions"] = [(paths[0].name, "reverse", None, 2, .2, None, None, None, "female", None)]
    import storage
    report = write_flow_report(rows, storage.monthly_reports() / "客流汇总.xlsx", place="门店",
                               adjust=True, back_direction="reverse")
    book = load_workbook(report, read_only=True, data_only=True)
    try:
        assert book.sheetnames[0] == "汇总"
        assert {"2026-12-30", "2026-12-31", "视频明细", "过线明细"} <= set(book.sheetnames)
        detail = list(book["视频明细"].values)
        assert [record[0] for record in detail[2:]] == [p.name for p in paths]
        assert detail[2][7] == rows[0]["total_crossings"] + 1
        assert detail[2][9] == rows[0]["female"] + 1
        assert any(record[12] == "补录" for record in list(book["过线明细"].values)[2:])
    finally:
        book.close()
    print("Batch processing, per-camera gates, timed events and Excel reload passed.", flush=True)


def check(tmp, gui):
    from unittest.mock import patch

    if (ROOT / "python/tcl").is_dir():
        os.environ.update(TCL_LIBRARY=str(ROOT / "python/tcl/tcl8.6"),
                          TK_LIBRARY=str(ROOT / "python/tcl/tk8.6"))
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", PIP_NO_INDEX="1",
                      PYTHONDONTWRITEBYTECODE="1", YOLO_CONFIG_DIR=str(tmp / "settings"),
                      MPLCONFIGDIR=str(tmp / "mpl"), TORCH_HOME=str(tmp / "torch"))
    if os.name == "nt":
        # Import the CPU build before OpenCV. The actual trainers choose
        # their own isolated runtime in subprocesses.
        import torch
        print("Portable PyTorch", torch.__version__)
    import attributes
    import storage

    with patch.object(storage, "DATA_ROOT", tmp / "Flow26Data"), patch.object(tempfile, "tempdir", tempfile.tempdir), \
            patch.object(attributes, "ACTIVE", tmp / "Flow26Data/Settings/active-attributes.json"):
        storage.prepare_desktop()
        project = storage.ensure_project(storage.projects_dir() / "门店 测试")
        clips = make_clips(tmp / "测试录像")
        before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in clips}
        if gui:
            exercise_windows(tmp, clips, project)
        try:
            appearance = train_appearance(tmp, project)
            person = train_person(clips, project)
            inspect_batch(tmp, clips, person, appearance)
            assert appearance.is_relative_to(project / "attribute_runs")
            assert person.is_relative_to(project / "training")
            assert {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in clips[0].parent.iterdir()} == before
            print("Installation data folders verified. Source recordings unchanged.", flush=True)
        except Exception:
            for log in project.rglob("*.log"):
                print(log.name, log.read_text(encoding="utf8", errors="replace")[-1600:])
            raise


if __name__ == "__main__":
    mp.freeze_support()
    with tempfile.TemporaryDirectory() as folder:
        temp = Path(folder).resolve()
        with chdir(temp):
            check(temp, "--no-gui" not in sys.argv)
