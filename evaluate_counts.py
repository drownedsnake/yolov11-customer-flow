import argparse
from pathlib import Path
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description="Compare model counts with manual ground truth")
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--ground-truth", required=True)
    parser.add_argument("--output", default="outputs/evaluation.csv")
    args = parser.parse_args()
    pred = pd.read_excel(args.predictions) if args.predictions.endswith((".xlsx", ".xls")) else pd.read_csv(args.predictions)
    truth = pd.read_csv(args.ground_truth)
    required = {"video", "forward", "reverse"}
    for name, frame in (("predictions", pred), ("ground truth", truth)):
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{name} missing columns: {sorted(missing)}")
    merged = pred.merge(truth, on="video", suffixes=("_pred", "_true"), validate="one_to_one")
    for direction in ("forward", "reverse"):
        merged[f"{direction}_absolute_error"] = (merged[f"{direction}_pred"] - merged[f"{direction}_true"]).abs()
    merged["total_true"] = merged["forward_true"] + merged["reverse_true"]
    merged["total_absolute_error"] = merged["forward_absolute_error"] + merged["reverse_absolute_error"]
    merged["count_error_rate"] = merged["total_absolute_error"] / merged["total_true"].replace(0, pd.NA)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(output, index=False)
    total_true = merged["total_true"].sum()
    weighted_error = merged["total_absolute_error"].sum() / total_true if total_true else float("nan")
    print(f"videos={len(merged)} weighted_count_error_rate={weighted_error:.2%}")


if __name__ == "__main__":
    main()
