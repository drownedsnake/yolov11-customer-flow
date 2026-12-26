"""Evaluate matched, directional counts without dropping unpaired videos."""

import argparse
import csv
import re
from io import StringIO
from pathlib import Path, PurePosixPath
from zipfile import BadZipFile

DIRECTIONS = ("forward", "reverse")
METRICS = ("forward_absolute_error", "reverse_absolute_error", "total_true",
           "total_absolute_error", "count_error_rate")


def read_rows(path):
    ext = path.suffix.lower()
    if ext == ".xlsx":
        from openpyxl import load_workbook

        book = load_workbook(path, read_only=True, data_only=True)
        try:
            return list(book.worksheets[0].values)
        finally:
            book.close()
    if ext == ".xls":
        try:
            import xlrd
        except ImportError as exc:
            raise ValueError("读取旧版 .xls 请安装 xlrd，或另存为 .xlsx / .csv") from exc
        with xlrd.open_workbook(str(path)) as book:
            sheet = book.sheet_by_index(0)
            return [sheet.row_values(i) for i in range(sheet.nrows)]
    if ext != ".csv":
        raise ValueError(f"仅支持 .csv、.xlsx、.xls 文件：{path}")
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        text = path.read_text(encoding="gb18030")
    return list(csv.reader(StringIO(text), strict=True))


def read_counts(path):
    rows = iter(read_rows(path))
    fields = [str(v or "").strip() for v in next(rows, ())]
    while fields and not fields[-1]:
        fields.pop()
    missing = {"video", *DIRECTIONS} - set(fields)
    if missing:
        raise ValueError(f"{path} 缺少列 {sorted(missing)}")
    if "" in fields or len(set(fields)) != len(fields):
        raise ValueError(f"{path} 存在空白或重复列名")

    records = {}
    for i, values in enumerate(rows, start=2):
        if all(cell is None for cell in values):
            continue
        if any(v not in (None, "") for v in values[len(fields):]):
            raise ValueError(f"{path} 第 {i} 行数据多于表头列数")
        row = dict.fromkeys(fields)
        row.update(zip(fields, values))
        name = row["video"]
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"{path} 第 {i} 行 video 缺失或无效")
        # Keep subdirectories so two cameras may use the same basename.
        video = PurePosixPath(name.strip().replace("\\", "/")).as_posix()
        if video in records:
            raise ValueError(f"{path} 第 {i} 行 video 重复：{video}")
        row["video"] = video
        for key in DIRECTIONS:
            value = str(row[key]).strip()
            if not re.fullmatch(r"[0-9]+(?:\.0+)?", value):
                raise ValueError(f"{path} 第 {i} 行 {key} 必须为非负整数：{value!r}")
            row[key] = int(value.split(".")[0])
        records[video] = row
    if not records:
        raise ValueError(f"{path} 没有视频记录")
    return records


def compare(predictions, truth):
    if predictions.keys() != truth.keys():
        no_truth = sorted(predictions.keys() - truth.keys())
        no_prediction = sorted(truth.keys() - predictions.keys())
        raise ValueError(f"视频不匹配。缺少人工标注 {no_truth}，缺少预测 {no_prediction}")

    # Match the original merge: retain metadata and suffix only shared fields.
    shared = (next(iter(predictions.values())).keys() & next(iter(truth.values())).keys()) - {"video"}
    merged = []
    for video, pred in predictions.items():
        row = {}
        for source, suffix in ((pred, "_pred"), (truth[video], "_true")):
            for key, value in source.items():
                column = key + suffix if key in shared else key
                if column != "video" and (column in row or column in METRICS):
                    raise ValueError(f"输出列名冲突：{column}")
                row[column] = value
        for key in DIRECTIONS:
            row[f"{key}_absolute_error"] = abs(pred[key] - truth[video][key])
        total = row["total_true"] = row["forward_true"] + row["reverse_true"]
        error = row["total_absolute_error"] = row["forward_absolute_error"] + row["reverse_absolute_error"]
        row["count_error_rate"] = error / total if total else None
        merged.append(row)

    total_true = sum(row["total_true"] for row in merged)
    total_error = sum(row["total_absolute_error"] for row in merged)
    return merged, total_error / total_true if total_true else None


def evaluate(predictions, ground_truth, output):
    predictions, ground_truth, output = map(Path, (predictions, ground_truth, output))
    if output.resolve() in (predictions.resolve(), ground_truth.resolve()):
        raise ValueError("输出文件不能覆盖输入文件")
    rows, weighted = compare(read_counts(predictions), read_counts(ground_truth))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return len(rows), weighted


def main():
    parser = argparse.ArgumentParser(description="Compare model counts with manual ground truth")
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--ground-truth", required=True)
    parser.add_argument("--output", default="outputs/evaluation.csv")
    args = parser.parse_args()
    try:
        count, weighted = evaluate(args.predictions, args.ground_truth, args.output)
    except (OSError, ValueError, csv.Error, BadZipFile) as exc:
        parser.error(str(exc))
    rate = f"{weighted:.2%}" if weighted is not None else "N/A"
    print(f"videos={count} weighted_count_error_rate={rate}")


if __name__ == "__main__":
    main()
