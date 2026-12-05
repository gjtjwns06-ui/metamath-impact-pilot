"""Compare Poisson and NB2 expectations on the held-out one-year origins."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize
from scipy.stats import spearmanr
from sklearn.linear_model import PoissonRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from predict_importance import (
    DOMAIN, EXPECTATION_NUMERIC, ORIGINS, POISSON_PARAMS, categories, numbers,
)


LOG_FIELDS = ("degree", "degree_growth_1", "degree_growth_2", "age")
NB_OPTIONS = {"maxiter": 400, "gtol": 1e-6, "ftol": 1e-12}


def design_matrices(train, held_out):
    scale = StandardScaler()
    encoder = OneHotEncoder(handle_unknown="ignore", min_frequency=20, max_categories=128)
    train_num = scale.fit_transform(numbers(train, EXPECTATION_NUMERIC, log_fields=LOG_FIELDS, fill_missing=True))
    train_cat = encoder.fit_transform(categories(train, DOMAIN))
    test_num = scale.transform(numbers(held_out, EXPECTATION_NUMERIC, log_fields=LOG_FIELDS, fill_missing=True))
    test_cat = encoder.transform(categories(held_out, DOMAIN))
    return (
        sparse.hstack((train_num, train_cat), format="csr"),
        sparse.hstack((test_num, test_cat), format="csr"),
    )


def nb_objective(params, design, counts, log_dispersion, penalty):
    coefficients, intercept = params[:-1], params[-1]
    eta = design @ coefficients + intercept
    log_denominator = np.logaddexp(0, log_dispersion + eta)
    residual = np.exp(eta - log_denominator) - counts * np.exp(-log_denominator)
    # Count-only terms are constant while the training-derived dispersion is fixed.
    loss = np.mean((counts + np.exp(-log_dispersion)) * log_denominator - counts * eta)
    loss += penalty * np.dot(coefficients, coefficients) / 2
    gradient = np.empty(len(params))
    gradient[:-1] = design.T @ residual / len(counts) + penalty * coefficients
    gradient[-1] = residual.mean()
    return loss, gradient


def fit_fold(train, held_out):
    X, X_test = design_matrices(train, held_out)
    y = train["direct_impact"].to_numpy(dtype=float)
    poisson = PoissonRegressor(**POISSON_PARAMS).fit(X, y)
    train_mean = poisson.predict(X)
    mu_poisson = poisson.predict(X_test)
    published = held_out["expected_direct_impact"].to_numpy(dtype=float)
    np.testing.assert_allclose(mu_poisson, published, rtol=1e-8, atol=1e-10)

    dispersion = max(0.0, float((np.square(y - train_mean).sum() - y.sum()) / np.square(train_mean).sum()))
    if dispersion <= 1e-10:
        return mu_poisson, mu_poisson, 0.0, {
            "status": "poisson_limit",
            "poisson_iterations": int(poisson.n_iter_),
            "poisson_max_abs_difference_vs_published": float(np.abs(mu_poisson - published).max()),
        }
    initial = np.r_[poisson.coef_, poisson.intercept_]
    fit = minimize(
        nb_objective, initial, (X, y, np.log(dispersion), POISSON_PARAMS["alpha"]),
        method="L-BFGS-B", jac=True, options=NB_OPTIONS,
    )
    if not fit.success:
        raise RuntimeError(f"NB2 optimizer failed: {fit.message}")
    mu_nb = np.exp(X_test @ fit.x[:-1] + fit.x[-1])
    if not np.isfinite(mu_nb).all() or (mu_nb <= 0).any():
        raise RuntimeError("NB2 produced an invalid count expectation")
    return mu_poisson, mu_nb, dispersion, {
        "status": "fitted",
        "poisson_iterations": int(poisson.n_iter_),
        "poisson_max_abs_difference_vs_published": float(np.abs(mu_poisson - published).max()),
        "nb2_iterations": int(fit.nit),
        "nb2_gradient_max_abs": float(np.abs(fit.jac).max()),
        "nb2_optimizer_message": str(fit.message),
    }


def evaluate_fold(year, train, held_out):
    mu_poisson, mu_nb, dispersion, fit = fit_fold(train, held_out)
    observed = held_out["direct_impact"].to_numpy(dtype=float)
    ids = held_out["theorem_id"].to_numpy(dtype=np.int64)
    s_poisson = np.log1p(observed) - np.log1p(mu_poisson)
    s_nb = np.log1p(observed) - np.log1p(mu_nb)
    squared_poisson = np.square(observed - mu_poisson)
    squared_nb = np.square(observed - mu_nb)
    poisson_order = np.lexsort((ids, -s_poisson))
    nb_order = np.lexsort((ids, -s_nb))
    result = {
        "year": year,
        "horizon": 1,
        "training_rows": len(train),
        "latest_training_endpoint": int(train["endpoint_year"].max()),
        "held_out_candidates": len(held_out),
        "nb2_dispersion": dispersion,
        "mean_actual": float(observed.mean()),
        "mean_poisson": float(mu_poisson.mean()),
        "mean_nb2": float(mu_nb.mean()),
        "mae_poisson": float(np.abs(observed - mu_poisson).mean()),
        "mae_nb2": float(np.abs(observed - mu_nb).mean()),
        "pearson_poisson_scale_for_poisson": float(np.mean(squared_poisson / mu_poisson)),
        "pearson_poisson_scale_for_nb2": float(np.mean(squared_nb / mu_nb)),
        "pearson_nb2_scale_for_nb2": float(np.mean(squared_nb / (mu_nb + dispersion * np.square(mu_nb)))),
        "surprise_spearman": float(spearmanr(s_poisson, s_nb).statistic),
        "surprise_top10_overlap": int(np.intersect1d(poisson_order[:10], nb_order[:10]).size),
        "surprise_top100_overlap": int(np.intersect1d(poisson_order[:100], nb_order[:100]).size),
    }
    fit.update(
        year=year,
        train_origins=sorted(int(origin) for origin in train["year"].unique()),
        train_rows=len(train),
        latest_training_endpoint=result["latest_training_endpoint"],
        dispersion=dispersion,
    )
    return result, fit


def run(root):
    columns = [
        "year", "endpoint_year", "theorem_id", "direct_impact", "expected_direct_impact",
        *EXPECTATION_NUMERIC, *DOMAIN,
    ]
    annual = pd.read_parquet(
        root / "data" / "importance.parquet", columns=columns, filters=[("horizon", "=", 1)],
    )
    rows, fits = [], []
    with threadpool_limits(limits=1):
        for year in ORIGINS["test"]:
            train = annual.loc[(annual["year"] < year) & (annual["endpoint_year"] <= year)]
            held_out = annual.loc[annual["year"] == year]
            if train.empty or held_out.empty:
                raise ValueError(f"Missing matured training or held-out rows for {year}")
            row, fit = evaluate_fold(year, train, held_out)
            rows.append(row)
            fits.append(fit)
    results = root / "results"
    results.mkdir(parents=True, exist_ok=True)
    csv_path = results / "count_dispersion_sensitivity.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    provenance = {
        "input": "data/importance.parquet",
        "fit_rule": "H1 only; origin < test origin and endpoint_year <= test origin",
        "training_dispersion": "max(0, sum((y - train_Poisson_mean)^2 - y) / sum(train_Poisson_mean^2))",
        "nb2_variance": "mean + dispersion * mean^2",
        "nb2_fit": {
            "link": "log",
            "optimizer": "L-BFGS-B",
            "options": NB_OPTIONS,
            "l2_penalty": POISSON_PARAMS["alpha"],
            "penalty_scope": "coefficients only; intercept unpenalized; mean observation loss",
        },
        "numeric_features": list(EXPECTATION_NUMERIC),
        "categorical_features": list(DOMAIN),
        "numeric_preprocessing": "same training-only scaling, missing values, and signed-log features as primary Poisson",
        "categorical_preprocessing": "same training-only one-hot encoding as primary Poisson",
        "purpose": "expectation-model sensitivity for observed Surprise; frozen forecasting results left untouched",
        "fits": fits,
    }
    with (results / "count_dispersion_fit.json").open("w", encoding="utf-8") as file:
        json.dump(provenance, file, indent=2, ensure_ascii=False, allow_nan=False)
        file.write("\n")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    run(parser.parse_args().root)
