"""Compare a complete run to the stored pilot means, SDs and paired intervals."""

import argparse
import csv
import math
from pathlib import Path

REFERENCE = Path(__file__).resolve().parent / "reference"
METRICS = ("MSE", "SCR@25+", "SCR@50+", "SCR@100+")


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def archived_key(row):
    setting = row["setting"]
    if setting == "local_quick":
        setting = "default"
    elif setting.startswith("graph_gamma_"):
        setting = setting.removeprefix("graph_")
    return "cit-" + row["dataset"], setting


def check_number(observed, expected, atol, key):
    if not observed or not expected:
        if observed == expected:
            return 0.
        raise ValueError(f"{key}: {observed!r} != {expected!r}")
    delta = abs(float(observed) - float(expected))
    if not math.isfinite(delta) or delta > atol:
        raise ValueError(f"{key}: {observed} != {expected}, absolute error {delta:.6g}")
    return delta


def verify(run, atol):
    means = {(row["dataset"], row["setting"], row["method"]): row
             for row in read_csv(run / "all_model_metrics.csv")}
    published = read_csv(REFERENCE / "means_and_sd.csv")
    if len(means) * len(METRICS) != len(published):
        raise ValueError("Expected a complete two-dataset run of all nine settings")
    mean_error = sd_error = 0.
    for row in published:
        key = (*archived_key(row), row["method"])
        actual = means[key]
        metric = row["metric"]
        if actual[f"{metric}_origins"] != row["months"]:
            raise ValueError(f"{key} {metric}: mismatched valid origins")
        mean_error = max(mean_error, check_number(actual[f"{metric}_mean"], row["mean"], atol, (*key, metric)))
        sd_error = max(sd_error, check_number(actual[f"{metric}_sd"], row["monthly_sd"], atol, (*key, metric)))
    intervals = {(row["dataset"], row["setting"], row["benchmark"], row["metric"]): row
                 for row in read_csv(run / "paired_intervals.csv")}
    expected = read_csv(REFERENCE / "paired_intervals.csv")
    if len(intervals) != len(expected):
        raise ValueError("Incomplete paired interval results")
    fields = ("delta_favoring_ours", "ci95_low", "ci95_high", "family95_low", "family95_high")
    coverage = (("paired_origins", "paired_months"), ("draws", "resamples"), ("block_length", "block_size"),
                ("family_size", "bonferroni_family_size"), ("ci95_status", "ci95_result"),
                ("family95_status", "family95_result"))
    interval_error = 0.
    available = 0
    for row in expected:
        key = (*archived_key(row), row["benchmark"], row["metric"])
        actual = intervals[key]
        for new, old in coverage:
            if actual[new] != row[old]:
                raise ValueError(f"{key}: {new}: {actual[new]} != {row[old]}")
        for field in fields:
            interval_error = max(interval_error, check_number(actual[field], row[field], atol, (*key, field)))
        available += bool(row["ci95_low"])
    return len(published), len(expected), available, mean_error, sd_error, interval_error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path(".runs/hep/full"))
    parser.add_argument("--atol", type=float, default=1e-10)
    args = parser.parse_args()
    if not math.isfinite(args.atol) or args.atol < 0:
        parser.error("--atol must be finite and nonnegative")
    score_rows, paired_rows, available, mean_error, sd_error, interval_error = verify(args.run, args.atol)
    print(f"{score_rows} means/SDs and {paired_rows} paired rows verified ({available} with CIs)")
    print(f"Max absolute discrepancies: means={mean_error:.6g}, SDs={sd_error:.6g}, paired fields={interval_error:.6g}")


if __name__ == "__main__":
    main()
