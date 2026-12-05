"""Construct causal Surprise labels and benchmark annual importance forecasts."""

import argparse
import csv
import json
from importlib.metadata import version
from pathlib import Path
from statistics import mean

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import PoissonRegressor, Ridge
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from threadpoolctl import threadpool_limits


TARGETS = ("direct_impact", "cascade_impact", "unexpected_impact")
KS = (10, 50, 100)
SEED = 72026
ORIGINS = {
    "warm_up": (2015, 2016),
    "train": (2017, 2018, 2019, 2020),
    "validation": (2021, 2022),
    "test": (2023, 2024),
}
GRAPH = ("degree", "in_degree", "descendant_count", "pagerank", "topological_depth")
GROWTH = (
    "degree_growth_1", "degree_growth_2",
    "degree_growth_1_missing", "degree_growth_2_missing",
)
AGE = ("age", "age_missing", "left_censored")
DOMAIN = ("chapter", "section")
EXPECTATION_NUMERIC = ("degree", *GROWTH, *AGE)
BOOST_FEATURES = {
    "boost_graph": (GRAPH, ()),
    "boost_time": ((*GROWTH, *AGE), ()),
    "boost_graph_time_only": ((*GRAPH, *GROWTH, *AGE), ()),
    "boost_full": ((*GRAPH, *GROWTH, *AGE), DOMAIN),
    "boost_full_no_age": ((*GRAPH, *GROWTH), DOMAIN),
}
POISSON_PARAMS = {"alpha": 0.1, "max_iter": 200, "tol": 1e-6}
BOOST_PARAMS = {
    "learning_rate": 0.08, "max_iter": 80, "max_bins": 128, "min_samples_leaf": 30,
    "l2_regularization": 0.1, "early_stopping": False, "random_state": SEED,
}
BOOST_LEAF_GRID = (15, 31)
METRIC_COLUMNS = (
    "year", "horizon", "split", "target", "method", "n_candidates", "all_zero_target",
    "constant_target", "spearman", "mae",
    *(f"{key}_at_{k}" for k in KS for key in ("precision", "ndcg")),
)


def numbers(frame, columns, *, log_fields=(), fill_missing=False):
    values = frame.loc[:, list(columns)].to_numpy(dtype=np.float64, na_value=np.nan, copy=True)
    for index, name in enumerate(columns):
        if name in log_fields:
            column = values[:, index]
            values[:, index] = np.sign(column) * np.log1p(np.abs(column))
    return np.nan_to_num(values, nan=0.0) if fill_missing else values


def categories(frame, columns):
    return frame.loc[:, list(columns)].astype("string").fillna("[missing]").to_numpy(dtype=object)


def fit_expectation(train, predict):
    values = train["direct_impact"].to_numpy(dtype=float)
    if np.ptp(values) == 0:
        return np.full(len(predict), values[0]), None
    log_fields = ("degree", "degree_growth_1", "degree_growth_2", "age")
    scale = StandardScaler()
    encode = OneHotEncoder(handle_unknown="ignore", min_frequency=20, max_categories=128)
    train_num = scale.fit_transform(
        numbers(train, EXPECTATION_NUMERIC, log_fields=log_fields, fill_missing=True),
    )
    pred_num = scale.transform(
        numbers(predict, EXPECTATION_NUMERIC, log_fields=log_fields, fill_missing=True),
    )
    train_cat = encode.fit_transform(categories(train, DOMAIN))
    pred_cat = encode.transform(categories(predict, DOMAIN))
    model = PoissonRegressor(**POISSON_PARAMS)
    model.fit(sparse.hstack((train_num, train_cat), format="csr"), values)
    expected = model.predict(sparse.hstack((pred_num, pred_cat), format="csr"))
    if not np.isfinite(expected).all() or (expected < 0).any():
        raise ValueError("Poisson expectation is nonfinite or negative")
    return expected, int(model.n_iter_)


def rolling_labels(panel):
    expected = pd.Series(np.nan, index=panel.index, dtype=float)
    ledger = []
    for horizon, section in panel.groupby("horizon", sort=True):
        by_origin = section.groupby("year", sort=True)
        for year, evaluate in by_origin:
            train = section.loc[(section["year"] < year) & (section["endpoint_year"] <= year)]
            status = {
                "year": int(year),
                "horizon": int(horizon),
                "label_rows": len(evaluate),
                "training_rows": len(train),
                "training_origins": sorted(int(y) for y in train["year"].unique()),
                "training_latest_endpoint": int(train["endpoint_year"].max()) if len(train) else None,
                "status": "missing_no_completed_origin",
            }
            if len(train):
                print(f"Poisson H={horizon} at {year}: {len(train):,} matured rows", flush=True)
                values, iterations = fit_expectation(train, evaluate)
                expected.loc[evaluate.index] = values
                status.update(
                    status="fitted" if iterations is not None else "constant_direct_support",
                    iterations=iterations,
                    mean_expected=float(np.mean(values)),
                    mean_actual=float(evaluate["direct_impact"].mean()),
                )
            ledger.append(status)
    result = panel.copy(deep=False)
    result["expected_direct_impact"] = expected
    result["unexpected_impact"] = np.log1p(result["direct_impact"]) - np.log1p(expected)
    return result, ledger


def boost_inputs(train, evaluate, numeric, categorical):
    left, right = numbers(train, numeric), numbers(evaluate, numeric)
    if not categorical:
        return left, right, None
    encode = OrdinalEncoder(
        handle_unknown="use_encoded_value", unknown_value=np.nan, max_categories=64,
    )
    train_cat = encode.fit_transform(categories(train, categorical))
    pred_cat = encode.transform(categories(evaluate, categorical))
    return (
        np.column_stack((left, train_cat)),
        np.column_stack((right, pred_cat)),
        list(range(len(numeric), len(numeric) + len(categorical))),
    )


def boost_forecast(left, right, categorical_mask, target_values, target, leaf_count):
    known = np.isfinite(target_values)
    values = target_values[known]
    if not len(values):
        raise ValueError(f"Missing training labels for {target}")
    if np.ptp(values) == 0:
        return np.full(len(right), values[0])
    model = HistGradientBoostingRegressor(
        loss="squared_error" if target == "unexpected_impact" else "poisson",
        max_leaf_nodes=leaf_count,
        categorical_features=categorical_mask,
        **BOOST_PARAMS,
    )
    return model.fit(left[known], values).predict(right)


def age_degree_forecast(train, evaluate, target):
    columns = ("age", "age_missing", "degree")
    age_degree = ("age", "degree")
    encode = StandardScaler()
    left = encode.fit_transform(numbers(train, columns, log_fields=age_degree, fill_missing=True))
    right = encode.transform(numbers(evaluate, columns, log_fields=age_degree, fill_missing=True))
    raw = train[target].to_numpy(dtype=float)
    known = np.isfinite(raw)
    count_target = target != "unexpected_impact"
    values = np.log1p(raw[known]) if count_target else raw[known]
    scores = Ridge(alpha=1.0).fit(left[known], values).predict(right)
    return np.expm1(np.maximum(scores, 0.0)) if count_target else scores


def metrics_by_year(rows, scores, target, method, split, *, regression):
    scores = np.asarray(scores, dtype=float)
    if scores.shape != (len(rows),) or not np.isfinite(scores).all():
        raise ValueError(f"Invalid prediction values for {method}/{target}")
    output = []
    for year, idx in rows.groupby("year", sort=True).indices.items():
        candidates = rows.iloc[idx]
        observed = candidates[target].to_numpy(dtype=float)
        predicted = scores[idx]
        theorem_ids = candidates["theorem_id"].to_numpy(dtype=np.int64)
        if not np.isfinite(observed).all():
            raise ValueError(f"Missing {target} evaluation labels at {year}")
        actual_order = np.lexsort((theorem_ids, -observed))
        predicted_order = np.lexsort((theorem_ids, -predicted))
        gain = np.exp(observed) if target == "unexpected_impact" else observed
        zero_actual = not observed.any()
        constant_actual = np.ptp(observed) == 0
        record = {
            "year": int(year),
            "horizon": 1,
            "split": split,
            "target": target,
            "method": method,
            "n_candidates": len(observed),
            "all_zero_target": zero_actual,
            "constant_target": constant_actual,
            "spearman": (
                None if constant_actual or np.ptp(predicted) == 0
                else float(spearmanr(observed, predicted).statistic)
            ),
            "mae": float(np.abs(observed - predicted).mean()) if regression else None,
        }
        for k in KS:
            limit = min(k, len(observed))
            actual_top, predicted_top = actual_order[:limit], predicted_order[:limit]
            discount = np.log2(np.arange(2, limit + 2))
            ideal_dcg = np.sum(gain[actual_top] / discount)
            record[f"precision_at_{k}"] = len(set(actual_top) & set(predicted_top)) / limit
            record[f"ndcg_at_{k}"] = (
                None if zero_actual or not ideal_dcg
                else float(np.sum(gain[predicted_top] / discount) / ideal_dcg)
            )
        output.append(record)
    return output


def simple_rankings(rows):
    random = np.empty(len(rows))
    growth = rows["degree_growth_1"].to_numpy(dtype=float, na_value=np.nan, copy=True)
    for year, idx in rows.groupby("year", sort=True).indices.items():
        random[idx] = np.random.default_rng(SEED + int(year)).random(len(idx))
        observed = growth[idx]
        valid = np.isfinite(observed)
        missing_growth = np.min(observed[valid], initial=0.0) - 1
        growth[idx] = np.where(valid, observed, missing_growth)
    return {
        "random": random,
        "degree": rows["degree"].to_numpy(dtype=float),
        "descendants": rows["descendant_count"].to_numpy(dtype=float),
        "degree_growth": growth,
        "pagerank": rows["pagerank"].to_numpy(dtype=float),
    }


def validation_score(rows):
    values = [row[f"ndcg_at_{k}"] for row in rows for k in KS
              if row[f"ndcg_at_{k}"] is not None]
    return mean(values) if values else 0.0


def benchmark(importance):
    annual = importance.loc[importance["horizon"] == 1]
    required_origins = {year for origins in ORIGINS.values() for year in origins}
    if not required_origins <= set(annual["year"]):
        raise ValueError("Missing required H=1 chronological origins")
    train, valid, test = (
        annual.loc[annual["year"].isin(ORIGINS[name])].reset_index(drop=True)
        for name in ("train", "validation", "test")
    )
    if train["endpoint_year"].max() > valid["year"].min():
        raise ValueError("Selection training labels end after the validation cutoff")
    final = pd.concat((train, valid), ignore_index=True)
    if final["endpoint_year"].max() > test["year"].min():
        raise ValueError("Final fit would use outcomes after the first test origin")

    output_columns = (
        "year", "horizon", "endpoint_year", "theorem_id", "name", "age", "degree",
        "expected_direct_impact", *TARGETS,
    )
    predictions = test.loc[:, list(output_columns)].copy()
    metrics = []
    selection = []

    def collect(method, target, val_scores, test_scores, *, regression):
        metrics.extend(metrics_by_year(valid, val_scores, target, method, "validation",
                                       regression=regression))
        metrics.extend(metrics_by_year(test, test_scores, target, method, "test",
                                       regression=regression))
        predictions[f"pred__{target}__{method}"] = test_scores

    selected_options = {}
    for method, (numeric, categorical) in BOOST_FEATURES.items():
        left, right, mask = boost_inputs(train, valid, numeric, categorical)
        for target in TARGETS:
            print(f"Validation fit {method} for {target}", flush=True)
            options = []
            for leaf_count in BOOST_LEAF_GRID:
                val_scores = boost_forecast(left, right, mask, train[target].to_numpy(dtype=float),
                                            target, leaf_count)
                val_rows = metrics_by_year(valid, val_scores, target, method, "validation",
                                           regression=True)
                options.append((validation_score(val_rows), leaf_count, val_scores))
            _, selected, val_scores = max(options, key=lambda item: (item[0], -item[1]))
            selected_options[method, target] = (selected, val_scores)
            selection.append({
                "method": method, "target": target, "selected_max_leaf_nodes": selected,
                "validation_mean_ndcg_by_max_leaf_nodes": {
                    str(leaves): score for score, leaves, _ in options
                },
            })

    val_rankings, test_rankings = simple_rankings(valid), simple_rankings(test)
    for target in TARGETS:
        for method, scores in val_rankings.items():
            collect(method, target, scores, test_rankings[method], regression=False)
        collect("age_degree", target, age_degree_forecast(train, valid, target),
                age_degree_forecast(final, test, target), regression=True)

    for method, (numeric, categorical) in BOOST_FEATURES.items():
        final_left, final_right, final_mask = boost_inputs(final, test, numeric, categorical)
        for target in TARGETS:
            print(f"Frozen test fit {method} for {target}", flush=True)
            selected, val_scores = selected_options[method, target]
            test_scores = boost_forecast(final_left, final_right, final_mask,
                                         final[target].to_numpy(dtype=float), target, selected)
            collect(method, target, val_scores, test_scores, regression=True)
    metadata = {
        "horizon_years": 1,
        "origins": ORIGINS,
        "model_selection": {
            "objective": "Arithmetic mean of validation NDCG@10/50/100 across both origins",
            "tie_resolution": "Smaller max_leaf_nodes",
            "selection_fit_rows": len(train),
            "validation_rows": len(valid),
            "selection_training_latest_endpoint": int(train["endpoint_year"].max()),
            "choices": selection,
        },
        "frozen_final_fit": {
            "training_origins": sorted(int(y) for y in final["year"].unique()),
            "training_latest_endpoint": int(final["endpoint_year"].max()),
            "training_rows": len(final),
            "test_rows": len(test),
        },
        "baselines": {
            "random_seed_plus_origin": SEED,
            "degree_growth": "One-year growth, missing score below observed growth at the same origin",
            "age_degree": "Ridge (alpha=1) on log1p age and degree, plus age-missing flag",
            "ranking_baseline_mae": "Not defined for ranking-only scores",
        },
        "boosting": {
            "estimator": "HistGradientBoostingRegressor",
            "loss_by_target": {target: "squared_error" if target == "unexpected_impact"
                               else "poisson" for target in TARGETS},
            "params": BOOST_PARAMS,
            "leaf_grid": BOOST_LEAF_GRID,
            "features": BOOST_FEATURES,
            "categories": "Training-only encoding; rare categories pooled and unseen categories missing",
        },
        "metrics": {
            "ndcg_gain": {"direct_impact": "count", "cascade_impact": "count",
                          "unexpected_impact": "exp(unexpected_impact)"},
            "precision": "Exact overlap with observed top-K, divided by min(K, candidates)",
            "tie_resolution": "Numeric int64 theorem_id ascending for true and predicted order",
            "spearman": "Average ranks for ties; undefined for constant labels or scores",
            "all_zero_target": "Flagged explicitly; NDCG undefined",
        },
    }
    return metrics, predictions, metadata


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def write_parquet(path, frame):
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_parquet(temporary, index=False, compression="zstd")
    temporary.replace(path)


def run(data_dir, results_dir, *, labels_only=False, threads=2):
    path = data_dir / "panel.parquet"
    panel = pd.read_parquet(path)
    keys = ["year", "horizon", "theorem_id"]
    required = set(keys) | {
        "endpoint_year", "name", *EXPECTATION_NUMERIC, *DOMAIN, *GRAPH, *TARGETS[:2],
    }
    if missing := required - set(panel.columns):
        raise ValueError(f"Missing panel columns: {sorted(missing)}")
    if panel.duplicated(keys).any() or not (panel["endpoint_year"] == panel["year"] + panel["horizon"]).all():
        raise ValueError("Expected unique theorem-origin-horizon rows and endpoint year = year + horizon")
    counts = panel.loc[:, list(TARGETS[:2])].to_numpy(dtype=float)
    if not np.isfinite(counts).all() or (counts < 0).any() or (counts[:, 0] > counts[:, 1]).any():
        raise ValueError("Direct and Cascade must be finite counts with 0 <= Direct <= Cascade")
    panel = panel.sort_values(keys, ignore_index=True)

    results_dir.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=threads):
        importance, expectation_ledger = rolling_labels(panel)
        write_json(results_dir / "expectation_fit.json", {
            "model": "PoissonRegressor with log link",
            "params": POISSON_PARAMS,
            "features": [*EXPECTATION_NUMERIC, *DOMAIN],
            "rule": "Same horizon only, earlier origins with endpoint_year <= prediction origin",
            "fallback": "No completed prior origin leaves expectation and Surprise unavailable",
            "fits": expectation_ledger,
        })
        write_parquet(data_dir / "importance.parquet", importance)
        print(f"Published {len(importance):,} causal label rows to importance.parquet", flush=True)
        if labels_only:
            return
        metrics, predictions, metadata = benchmark(importance)

    write_parquet(results_dir / "predictions.parquet", predictions)
    with (results_dir / "prediction_metrics.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=METRIC_COLUMNS)
        writer.writeheader()
        writer.writerows(metrics)
    metadata["software"] = {name: version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn")}
    write_json(results_dir / "prediction_metadata.json", metadata)
    print(f"Wrote {len(importance):,} importance rows, {len(predictions):,} held-out predictions, "
          f"and {len(metrics):,} metrics rows", flush=True)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=root / "data")
    parser.add_argument("--results", type=Path, default=root / "results")
    parser.add_argument("--labels-only", action="store_true")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    run(args.data, args.results, labels_only=args.labels_only, threads=args.threads)
