"""Forecast the influence of existing theorems in a dated proof graph."""

import argparse
import csv
import heapq
import json
import math
import platform
from collections import Counter, defaultdict, deque
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import sklearn
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import average_precision_score, ndcg_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits


FEATURES = (
    "past_degree",
    "recent_uses",
    "previous_uses",
    "recent_growth",
    "age_days",
    "age_left_censored",
    "past_premises",
    "past_descendants",
    "field",
)
LOG_FEATURES = {
    "past_degree", "recent_uses", "previous_uses", "age_days",
    "past_premises", "past_descendants",
}
FOREST_PARAMS = {
    "n_estimators": 160,
    "max_depth": 10,
    "min_samples_leaf": 4,
    "random_state": 72026,
    "n_jobs": 1,
}
POISSON_PARAMS = {"alpha": 0.2, "max_iter": 1000}
SHARED_COLUMNS = (
    "cutoff", "horizon_end", "theorem", "field", "past_degree", "recent_uses",
    "previous_uses", "recent_growth", "age_days", "age_left_censored",
    "past_premises", "past_descendants", "low_degree",
)
RESULT_COLUMNS = {
    "direct": ("direct_actual", "direct_rf", "direct_expected"),
    "cascade": ("cascade_actual", "cascade_discounted", "cascade_rf"),
    "unexpected": (
        "direct_actual", "direct_expected", "surprise_actual",
        "surprise_forecast_gap", "surprise_forecast_oof", "surprise_recent_gap",
    ),
}


def read_inputs(data_dir):
    config = json.loads((data_dir / "config.json").read_text(encoding="utf-8-sig"))
    baseline = date.fromisoformat(config["baseline_as_of"])
    horizon = timedelta(days=config["horizon_days"])
    if horizon <= timedelta(0):
        raise ValueError("horizon_days must be positive")

    train_cutoffs = [date.fromisoformat(value) for value in config["train_cutoffs"]]
    test_cutoffs = [date.fromisoformat(value) for value in config["test_cutoffs"]]
    cutoffs = train_cutoffs + test_cutoffs
    if not train_cutoffs or not test_cutoffs or cutoffs[0] < baseline:
        raise ValueError("Provide training and test cutoffs on or after the baseline")
    if any(first + horizon > second for first, second in zip(cutoffs, cutoffs[1:])):
        raise ValueError("Train and test windows must be chronological and nonoverlapping")
    observation_end = config.get("observation_end", config.get("observed_through"))
    if observation_end:
        observed_through = date.fromisoformat(observation_end)
        if cutoffs[-1] + horizon > observed_through:
            raise ValueError("The final horizon exceeds the recorded observation period")

    introduced = {}
    fields = {}
    with (data_dir / "theorems.csv").open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            name = row["theorem"]
            if name in introduced:
                raise ValueError(f"Repeated theorem: {name}")
            introduced[name] = date.fromisoformat(row["introduced_at"]) if row["introduced_at"] else None
            fields[name] = row["field"] or "Unknown"

    outgoing = defaultdict(set)
    incoming = defaultdict(set)
    with (data_dir / "edges.csv").open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            source, target = row["prerequisite"], row["theorem"]
            if source not in introduced or target not in introduced:
                raise ValueError(f"Edge endpoint missing from theorems.csv: {source} -> {target}")
            source_date = introduced[source] or baseline
            target_date = introduced[target] or baseline
            if source_date > target_date and source_date > baseline:
                raise ValueError(f"Prerequisite appeared after the dependent theorem: {source} -> {target}")
            outgoing[source].add(target)
            incoming[target].add(source)

    # Day-level timestamps permit ties, so also verify the graph itself is acyclic.
    indegree = {name: len(incoming[name]) for name in introduced}
    ready = [name for name, degree in indegree.items() if degree == 0]
    seen = 0
    while ready:
        current = ready.pop()
        seen += 1
        for dependent in outgoing[current]:
            indegree[dependent] -= 1
            if indegree[dependent] == 0:
                ready.append(dependent)
    if seen != len(introduced):
        raise ValueError("The proof dependency graph has a cycle")

    return config, baseline, horizon, train_cutoffs, test_cutoffs, introduced, fields, outgoing, incoming


def distances(start, outgoing, eligible):
    """Return shortest forward edge distances inside an eligible node set."""
    distance = {start: 0}
    pending = deque([start])
    while pending:
        current = pending.popleft()
        for neighbor in outgoing[current]:
            if neighbor in eligible and neighbor not in distance:
                distance[neighbor] = distance[current] + 1
                pending.append(neighbor)
    distance.pop(start)
    return distance


def make_window(cutoff, horizon, baseline, introduced, fields, outgoing, incoming, gamma, low_degree):
    end = cutoff + horizon
    known = {name for name, added in introduced.items() if added is None or added <= cutoff}
    future = {name for name, added in introduced.items() if added is not None and cutoff < added <= end}
    eligible = known | future
    rows = []
    for name in sorted(known):
        past = outgoing[name] & known
        dated = [introduced[dependent] for dependent in past if introduced[dependent] is not None]
        recent = sum(max(cutoff - horizon, baseline) < day <= cutoff for day in dated)
        previous = sum(max(cutoff - 2 * horizon, baseline) < day <= cutoff - horizon for day in dated)
        future_distances = distances(name, outgoing, eligible)
        future_steps = [step for target, step in future_distances.items() if target in future]
        direct = len(outgoing[name] & future)
        discounted = math.fsum(gamma ** (step - 1) for step in future_steps)
        assert direct == future_steps.count(1)
        assert direct <= discounted <= len(future_steps)
        rows.append({
            "cutoff": cutoff.isoformat(),
            "horizon_end": end.isoformat(),
            "theorem": name,
            "field": fields[name],
            "past_degree": len(past),
            "recent_uses": recent,
            "previous_uses": previous,
            "recent_growth": recent - previous,
            "age_days": (cutoff - (introduced[name] or baseline)).days,
            "age_left_censored": int(introduced[name] is None),
            "past_premises": len(incoming[name] & known),
            "past_descendants": len(distances(name, outgoing, known)),
            "low_degree": int(len(past) <= low_degree),
            "direct_actual": direct,
            "cascade_actual": len(future_steps),
            "cascade_discounted": discounted,
        })
    if not rows:
        raise ValueError(f"No existing theorems at cutoff {cutoff}")
    return rows, len(future)


def feature_matrix(rows):
    numeric = [
        [
            math.log1p(row[name]) if name in LOG_FEATURES else row[name]
            for name in FEATURES[:-1]
        ] + [row["field"]]
        for row in rows
    ]
    return np.asarray(numeric, dtype=object)


def fit_and_predict(train, test, target, kind):
    y = np.array([row[target] for row in train], dtype=float)
    if y.min() == y.max():
        return np.full(len(test), y[0])
    if kind == "poisson":
        numeric_transformation = StandardScaler()
        estimator = PoissonRegressor(**POISSON_PARAMS)
    else:
        numeric_transformation = "passthrough"
        estimator = RandomForestRegressor(**FOREST_PARAMS)
    preprocessing = ColumnTransformer([
        ("numeric", numeric_transformation, list(range(len(FEATURES) - 1))),
        ("field", OneHotEncoder(handle_unknown="ignore"), [len(FEATURES) - 1]),
    ])
    model = make_pipeline(preprocessing, estimator)
    with threadpool_limits(limits=1):
        model.fit(feature_matrix(train), y)
        return model.predict(feature_matrix(test))


def train_residual_forest(training_windows):
    """Create chronological out-of-fold residual targets for the surprise forecaster."""
    past_rows = []
    residual_rows = []
    for rows in training_windows:
        if past_rows:
            expected = fit_and_predict(past_rows, rows, "direct_actual", "poisson")
            residual_rows.extend(
                dict(row, residual_target=math.log1p(row["direct_actual"]) - math.log1p(mean))
                for row, mean in zip(rows, expected, strict=True)
            )
        past_rows.extend(rows)
    return past_rows, residual_rows


def add_predictions(rows, training_rows, residual_rows):
    expected = fit_and_predict(training_rows, rows, "direct_actual", "poisson")
    direct_pred = fit_and_predict(training_rows, rows, "direct_actual", "forest")
    cascade_pred = fit_and_predict(training_rows, rows, "cascade_actual", "forest")
    residual_pred = (
        fit_and_predict(residual_rows, rows, "residual_target", "forest")
        if residual_rows else [None] * len(rows)
    )
    for row, mean, direct, cascade, residual in zip(
        rows, expected, direct_pred, cascade_pred, residual_pred, strict=True
    ):
        log_expected = math.log1p(mean)
        row.update(
            direct_rf=float(direct),
            cascade_rf=float(cascade),
            direct_expected=float(mean),
            surprise_actual=math.log1p(row["direct_actual"]) - log_expected,
            surprise_forecast_gap=math.log1p(direct) - log_expected,
            surprise_forecast_oof=float(residual) if residual is not None else None,
            surprise_recent_gap=math.log1p(row["recent_uses"]) - log_expected,
        )


def top_rows(rows, target, k):
    return heapq.nsmallest(k, rows, key=lambda row: (-row[target], row["theorem"]))


def rank_metrics(rows, target, score, k, compute_mae):
    if not rows or rows[0][score] is None:
        return None
    y = np.array([row[target] for row in rows], dtype=float)
    predicted = np.array([row[score] for row in rows], dtype=float)
    positive = y > 0
    top = top_rows(rows, score, k)
    hits = sum(row[target] > 0 for row in top)
    rank_k = len(top)
    return {
        "k": rank_k,
        "ndcg_at_k": (
            float(ndcg_score([np.maximum(y, 0)], [predicted], k=rank_k))
            if len(rows) > 1 and positive.any() else None
        ),
        "average_precision": float(average_precision_score(positive, predicted)) if positive.any() else None,
        "precision_at_k": hits / rank_k,
        "recall_at_k": hits / int(positive.sum()) if positive.any() else None,
        "spearman": correlation(y, predicted),
        "mae": float(np.mean(abs(y - predicted))) if compute_mae else None,
    }


def correlation(first, second):
    if len(set(first)) < 2 or len(set(second)) < 2:
        return None
    return float(spearmanr(first, second).statistic)


def describe(values):
    if not values:
        return {"n": 0}
    ar = np.asarray(values)
    return {
        "n": len(values),
        "positive": int((ar > 0).sum()),
        "zero": int((ar == 0).sum()),
        "negative": int((ar < 0).sum()),
        "sum": float(ar.sum()),
        "mean": float(ar.mean()),
        "median": float(np.median(ar)),
        "max": float(ar.max()),
        "min": float(ar.min()),
    }


def summarize_cohort(rows, k):
    method_scores = {
        "direct_actual": ("past_degree", "recent_uses", "direct_expected", "direct_rf"),
        "cascade_actual": ("past_degree", "recent_uses", "past_descendants", "direct_expected", "cascade_rf"),
        "surprise_actual": ("surprise_recent_gap", "surprise_forecast_gap", "surprise_forecast_oof"),
    }
    columns = (
        "theorem", "past_degree", "recent_uses", "direct_actual", "direct_expected",
        "cascade_actual", "cascade_discounted", "surprise_actual",
    )
    top = {
        target: [
            {column: row[column] for column in columns}
            for row in top_rows([row for row in rows if row[target] > 0], target, k)
        ]
        for target in method_scores
    }
    pairwise = {}
    targets = tuple(method_scores)
    for index, first in enumerate(targets):
        for second in targets[index + 1:]:
            pairwise[f"{first}__{second}"] = correlation(
                [row[first] for row in rows], [row[second] for row in rows]
            )
    return {
        "n_candidates": len(rows),
        "distributions": {
            label: describe([row[label] for row in rows])
            for label in (*method_scores, "cascade_discounted", "direct_expected")
        },
        "metrics": {
            target: {
                score: rank_metrics(
                    rows, target, score, k,
                    (target == "direct_actual" and score != "past_degree")
                    or (target == "cascade_actual" and score == "cascade_rf")
                    or (target == "surprise_actual" and score == "surprise_forecast_oof"),
                )
                for score in scores
            }
            for target, scores in method_scores.items()
        },
        "pairwise_spearman": pairwise,
        "top_observed": top,
    }


def write_csvs(output_dir, windows):
    for key, extra in RESULT_COLUMNS.items():
        with (output_dir / f"{key}.csv").open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(
                file, fieldnames=(*SHARED_COLUMNS, *extra), extrasaction="ignore",
            )
            writer.writeheader()
            writer.writerows(row for window in windows for row in window)


def run(data_dir, output_dir):
    (
        config, baseline, horizon, train_cutoffs, test_cutoffs, introduced, fields, outgoing, incoming,
    ) = read_inputs(data_dir)
    gamma = float(config.get("cascade_gamma", 0.5))
    low_degree = int(config.get("low_degree_max", 2))
    k = int(config.get("rank_k", 10))
    if not 0 < gamma <= 1 or low_degree < 0 or k < 1:
        raise ValueError("Expected 0 < cascade_gamma <= 1, low_degree_max >= 0, rank_k >= 1")

    def window(cutoff):
        return make_window(
            cutoff, horizon, baseline, introduced, fields, outgoing, incoming, gamma, low_degree,
        )

    training_windows = [window(cutoff) for cutoff in train_cutoffs]
    training_rows, residual_rows = train_residual_forest([rows for rows, _ in training_windows])
    windows = []
    test_summary = []
    for cutoff in test_cutoffs:
        rows, future_total = window(cutoff)
        add_predictions(rows, training_rows, residual_rows)
        windows.append(rows)
        test_summary.append({
            "cutoff": cutoff.isoformat(),
            "horizon_end": (cutoff + horizon).isoformat(),
            "new_theorem_count": future_total,
            "all": summarize_cohort(rows, k),
            "low_degree": summarize_cohort([row for row in rows if row["low_degree"]], k),
        })

    edge_count = sum(map(len, outgoing.values()))
    summary = {
        "dataset": {
            "theorem_count": len(introduced),
            "edge_count": edge_count,
            "baseline_theorem_count": sum(added is None or added <= baseline for added in introduced.values()),
            "unknown_age_count": sum(added is None for added in introduced.values()),
            "field_counts": dict(sorted(Counter(fields.values()).items())),
        },
        "config": dict(config, cascade_gamma=gamma, low_degree_max=low_degree, rank_k=k),
        "software": {"python": platform.python_version(), "numpy": np.__version__, "scikit-learn": sklearn.__version__},
        "models": {
            "feature_names": list(FEATURES),
            "log1p_features": sorted(LOG_FEATURES),
            "field_encoding": "training-only one hot, unknown categories mapped to all zeros",
            "direct_expected": {
                "algorithm": "Poisson regression with log link and L2 penalty",
                "params": POISSON_PARAMS,
                "numeric_standardization": True,
                "target": "direct_actual",
            },
            "direct_rf_and_cascade_rf": {
                "algorithm": "two independent random forest regressors",
                "params": FOREST_PARAMS,
                "targets": ["direct_actual", "cascade_actual"],
            },
            "surprise_forecast_oof": {
                "algorithm": "random forest regressor on rolling past-only Poisson log residuals",
                "params": FOREST_PARAMS,
                "target": "log1p(direct_actual) - log1p(Poisson mean from earlier folds)",
            },
            "surprise_forecast_gap": "log1p(direct_rf) - log1p(direct_expected)",
            "surprise_recent_gap": "log1p(recent_uses) - log1p(direct_expected)",
            "constant_target_fallback": "constant predictor equal to the training target value",
        },
        "evaluation": {
            "target_window": "(cutoff, cutoff + horizon_days]",
            "recent_window": "(cutoff - horizon_days, cutoff], truncated at baseline_as_of",
            "low_degree": f"past_degree <= {low_degree}",
            "ndcg": "linear nonnegative target gain, predictor ties averaged",
            "average_precision": "positive target vs all other targets, threshold ties grouped",
            "precision_recall": "positive target at k, ties broken by theorem name",
            "fitting": "one frozen train-only set of models for all held-out cutoffs",
        },
        "training": {
            "row_count": len(training_rows),
            "residual_row_count": len(residual_rows),
            "windows": [
                {
                    "cutoff": cutoff.isoformat(),
                    "horizon_end": (cutoff + horizon).isoformat(),
                    "candidate_count": len(rows),
                    "new_theorem_count": future_total,
                    "direct_positive_count": sum(row["direct_actual"] > 0 for row in rows),
                    "cascade_positive_count": sum(row["cascade_actual"] > 0 for row in rows),
                }
                for cutoff, (rows, future_total) in zip(train_cutoffs, training_windows, strict=True)
            ],
        },
        "test_windows": test_summary,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csvs(output_dir, windows)
    with (output_dir / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")
    print(
        f"{len(introduced):,} theorems, {edge_count:,} edges, "
        f"{len(training_rows):,} training rows, {sum(map(len, windows)):,} held-out rows"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    run(args.data, args.output)
