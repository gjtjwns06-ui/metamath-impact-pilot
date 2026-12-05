"""Analyze annual Metamath impact and render the study figures."""

import argparse
from itertools import combinations
from math import ceil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits


METRICS = {
    "direct_impact": "Direct",
    "cascade_impact": "Cascade",
    "unexpected_impact": "Unexpected",
}
GAMMAS = {
    "cascade_gamma_025": "gamma_025",
    "cascade_gamma_050": "gamma_050",
    "cascade_gamma_075": "gamma_075",
    "cascade_gamma_100": "gamma_100",
    "cascade_new_only": "new_only",
}
COLORS = ("#007d74", "#3c6f9e", "#aa5a32")
DEGREE_BINS = [-1, 0, 1, 4, 9, 24, 99, np.inf]
DEGREE_GROUPS = ["0", "1", "2–4", "5–9", "10–24", "25–99", "100+"]


def correlation(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a = a - a.mean()
    b = b - b.mean()
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / norm) if norm > 0 else np.nan


def rank_correlation(frame, a, b, control=None):
    columns = [a, b] if control is None else [a, b, control]
    data = frame[columns].dropna().to_numpy(dtype=float)
    if len(data) < 2:
        return np.nan
    ranks = rankdata(data, axis=0)
    left, right = ranks[:, 0], ranks[:, 1]
    if control is None:
        return correlation(left, right)
    adjustment = ranks[:, 2] - ranks[:, 2].mean()
    strength = np.dot(adjustment, adjustment)
    if strength:
        left = left - adjustment * np.dot(left - left.mean(), adjustment) / strength
        right = right - adjustment * np.dot(right - right.mean(), adjustment) / strength
    return correlation(left, right)


def top_rows(frame, metric, k):
    valid = frame[frame[metric].notna()]
    return valid.sort_values(
        [metric, "theorem_id"], ascending=[False, True], kind="stable",
    ).head(k)


def compare_ranks(frame, a, b):
    shared = frame.dropna(subset=[a, b])
    values = {"n": len(shared), "spearman": rank_correlation(shared, a, b)}
    for k in (10, 100):
        first = set(top_rows(shared, a, k)["theorem_id"])
        second = set(top_rows(shared, b, k)["theorem_id"])
        values[f"top_{k}_overlap_count"] = len(first & second)
        values[f"top_{k}_overlap_fraction"] = len(first & second) / len(first) if first else np.nan
    return values


def analyze_bias(panel, results):
    bias = []
    matched = []
    cohorts = []
    top = []
    pairwise = []
    deletions = []
    top_columns = [
        "theorem_id", "name", "statement", "first_year", "left_censored",
        "age", "age_missing", "degree", "future_present", *METRICS, "expected_direct_impact",
    ]
    for (year, horizon), group in panel.groupby(["year", "horizon"], sort=True):
        key = {"year": year, "horizon": horizon}
        present = group["future_present"].astype(bool)
        deletions.append({
            **key, "theorem_candidates": len(group), "future_absent": int((~present).sum()),
            "future_new_count": int(group["future_new_count"].iloc[0]),
            "absent_nonzero_direct": int((group.loc[~present, "direct_impact"] != 0).sum()),
            "absent_nonzero_cascade": int((group.loc[~present, "cascade_impact"] != 0).sum()),
        })
        for a, b in combinations(METRICS, 2):
            if group[[a, b]].notna().all(axis=1).any():
                pairwise.append({**key, "metric_a": a, "metric_b": b, **compare_ranks(group, a, b)})
        for metric in METRICS:
            valid = group[group[metric].notna()].copy()
            if valid.empty:
                continue
            ranked = top_rows(valid, metric, max(100, ceil(len(valid) / 100)))
            top100 = ranked.head(100).loc[:, top_columns].copy()
            top100.insert(0, "rank", np.arange(1, len(top100) + 1))
            top100.insert(0, "metric", metric)
            top100.insert(0, "horizon", horizon)
            top100.insert(0, "year", year)
            top.append(top100)

            top_one_percent = ranked.head(ceil(len(valid) / 100))
            fraction_early = valid["left_censored"].mean()
            top_fraction_early = top_one_percent["left_censored"].mean()
            threshold = top_one_percent[metric].iloc[-1]
            above = valid[valid[metric] > threshold]
            boundary = valid[valid[metric] == threshold]
            fractional_early = (
                above["left_censored"].sum()
                + (len(top_one_percent) - len(above)) * boundary["left_censored"].mean()
            ) / len(top_one_percent)
            bias.append({
                **key, "metric": metric, "candidates": len(valid),
                "age_known_count": int(valid["age"].notna().sum()),
                "positive_count": int((valid[metric] > 0).sum()),
                "mean_impact": valid[metric].mean(),
                "zero_count": int((valid[metric] == 0).sum()),
                "constant_scores": bool(valid[metric].nunique() == 1),
                "spearman_contribution_age": rank_correlation(valid, "age", metric),
                "spearman_first_observed_year": rank_correlation(valid, "first_year", metric),
                "spearman_degree": rank_correlation(valid, "degree", metric),
                "partial_spearman_age_given_degree": rank_correlation(valid, "age", metric, "degree"),
                "partial_spearman_degree_given_age": rank_correlation(valid, "degree", metric, "age"),
                "left_censored_share": fraction_early,
                "top_1pct_left_censored_share": top_fraction_early,
                "top_1pct_left_censored_share_tie_neutral": fractional_early,
                "top_1pct_boundary_ties": len(boundary),
                "top_1pct_censored_enrichment": (
                    top_fraction_early / fraction_early if fraction_early else np.nan
                ),
            })
            valid["degree_group"] = pd.cut(valid["degree"], DEGREE_BINS, labels=DEGREE_GROUPS)
            for band, rows in valid.groupby("degree_group", observed=True, sort=True):
                matched.append({
                    **key, "metric": metric, "degree_group": band, "candidates": len(rows),
                    "age_known_count": int(rows["age"].notna().sum()),
                    "spearman_age": rank_correlation(rows, "age", metric),
                    "partial_spearman_age_given_degree": rank_correlation(rows, "age", metric, "degree"),
                })
            top_counts = top_one_percent.groupby(["first_year", "left_censored"]).size()
            overall_rate = len(top_one_percent) / len(valid)
            for cohort, count in valid.groupby(["first_year", "left_censored"]).size().items():
                chosen = int(top_counts.get(cohort, 0))
                cohorts.append({
                    **key, "metric": metric, "first_year": cohort[0], "left_censored": cohort[1],
                    "candidate_count": count, "top_1pct_count": chosen,
                    "cohort_selection_rate": chosen / count, "enrichment_ratio": chosen / count / overall_rate,
                })
    tables = {
        "temporal_bias.csv": pd.DataFrame(bias),
        "bias_by_prior_degree.csv": pd.DataFrame(matched),
        "top_rank_birth_year.csv": pd.DataFrame(cohorts),
        "top_theorems.csv": pd.concat(top, ignore_index=True),
        "importance_similarity.csv": pd.DataFrame(pairwise),
        "future_absence.csv": pd.DataFrame(deletions),
    }
    for file, table in tables.items():
        table.to_csv(results / file, index=False, encoding="utf-8-sig")
    return tables["top_rank_birth_year.csv"], tables["importance_similarity.csv"]


def analyze_sensitivity(panel, results):
    horizons = []
    cascades = []
    for year, group in panel.groupby("year", sort=True):
        by_horizon = {h: rows for h, rows in group.groupby("horizon")}
        for h1, h2 in combinations(sorted(by_horizon), 2):
            columns = ["theorem_id", *METRICS]
            joined = by_horizon[h1][columns].merge(
                by_horizon[h2][columns], on="theorem_id", suffixes=("_a", "_b"), validate="one_to_one",
            )
            for metric in METRICS:
                a, b = f"{metric}_a", f"{metric}_b"
                values = compare_ranks(joined, a, b)
                if values["n"]:
                    horizons.append({
                        "year": year, "horizon_a": h1, "horizon_b": h2, "metric": metric,
                        **values, "mean_first": joined[a].mean(), "mean_second": joined[b].mean(),
                    })
        for horizon, rows in by_horizon.items():
            for col, variant in GAMMAS.items():
                if col not in rows:
                    continue
                values = compare_ranks(rows, "cascade_impact", col)
                if values["n"]:
                    cascades.append({
                        "year": year, "horizon": horizon, "variant": variant, **values,
                        "mean_raw_count": rows.loc[rows[col].notna(), "cascade_impact"].mean(),
                        "mean_variant_score": rows[col].mean(),
                    })
    pd.DataFrame(horizons).to_csv(results / "horizon_sensitivity.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(cascades).to_csv(results / "cascade_sensitivity.csv", index=False, encoding="utf-8-sig")


def save_figure(fig, path):
    fig.savefig(path, dpi=170, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def render_graph_growth(evolution, output):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2), layout="constrained")
    for ax, (column, title, scale, color) in zip(axes, [
        ("assertion_count", "Assertions", 1000, COLORS[0]),
        ("edge_count", "Proof dependency edges", 1_000_000, COLORS[1]),
        ("first_seen_theorem_count", "First observed theorems", 1000, COLORS[2]),
    ], strict=True):
        data = evolution if column != "first_seen_theorem_count" else evolution.iloc[1:]
        ax.plot(data["year"], data[column] / scale, marker="o", color=color, lw=2)
        ax.set(title=title, xlabel="Year-end snapshot", ylabel="Millions" if scale > 1000 else "Thousands")
        ax.grid(axis="y", alpha=.22)
        ax.set_xticks([2015, 2018, 2021, 2025])
    save_figure(fig, output / "graph_growth.png")


def render_age(last, output):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), layout="constrained")
    for ax, (metric, label) in zip(axes, METRICS.items(), strict=True):
        known = last.dropna(subset=["age", metric])
        y = np.log1p(known[metric]) if metric != "unexpected_impact" else known[metric]
        points = ax.hexbin(known["age"], y, gridsize=35, mincnt=1, bins="log", cmap="viridis")
        fig.colorbar(points, ax=ax, label="Theorems per cell")
        ax.set(xlabel="Years since attributed contribution", title=label,
               ylabel="log(1 + count)" if metric != "unexpected_impact" else "Unexpected score")
    fig.suptitle(f"Contribution age and impact in {last['year'].iloc[0]} → {last['endpoint_year'].iloc[0]}")
    save_figure(fig, output / "age_vs_importance.png")


def render_cohorts(cohorts, year, output):
    sampled = cohorts[(cohorts["year"] == year) & (cohorts["horizon"] == 1)]
    fig, ax = plt.subplots(figsize=(8.2, 4.1), layout="constrained")
    for (metric, label), color in zip(METRICS.items(), COLORS, strict=True):
        rows = sampled[sampled["metric"] == metric].sort_values("first_year")
        ax.plot(rows["first_year"], rows["enrichment_ratio"], label=label, color=color, marker="o", lw=1.8)
    ax.axhline(1, color="#555555", lw=1, ls="--")
    years = sorted(sampled["first_year"].unique())
    ax.set_xticks(years, [f"≤{y}" if y == years[0] else str(y) for y in years], rotation=35)
    ax.set(xlabel="First observed year", ylabel="Top 1% representation / candidate representation",
           title=f"Which cohorts appear at the top?  {year} → {year + 1}")
    ax.grid(axis="y", alpha=.2)
    ax.legend(frameon=False, ncol=3)
    save_figure(fig, output / "top_rank_birth_year.png")


def render_similarity(similarity, years, output):
    fig, axes = plt.subplots(1, len(years), figsize=(4.2 * len(years), 3.3), layout="constrained", squeeze=False)
    index = {m: i for i, m in enumerate(METRICS)}
    for ax, year in zip(axes[0], years, strict=True):
        data = similarity[(similarity["year"] == year) & (similarity["horizon"] == 1)]
        values = np.eye(len(index))
        for row in data.itertuples():
            i, j = index[row.metric_a], index[row.metric_b]
            values[i, j] = values[j, i] = row.spearman
        block = ax.imshow(values, cmap="RdBu", vmin=-1, vmax=1)
        for i in range(len(index)):
            for j in range(len(index)):
                ax.text(j, i, f"{values[i, j]:.2f}", ha="center", va="center",
                        color="white" if abs(values[i, j]) > .55 else "#202020")
        ax.set_xticks(range(len(index)), list(METRICS.values()))
        ax.set_yticks(range(len(index)), list(METRICS.values()))
        ax.set_title(f"{year} → {year + 1}")
    fig.colorbar(block, ax=list(axes[0]), label="Spearman correlation", fraction=.07)
    save_figure(fig, output / "importance_correlation.png")


def render_prediction_performance(path, output):
    metrics = pd.read_csv(path)
    test = metrics[metrics["split"] == "test"]
    methods = {
        "random": "Random",
        "degree": "Current degree",
        "descendants": "Descendants",
        "degree_growth": "Degree growth",
        "pagerank": "PageRank",
        "age_degree": "Age + degree regression",
        "boost_graph": "Boosting: graph",
        "boost_time": "Boosting: time",
        "boost_graph_time_only": "Boosting: graph + time",
        "boost_full": "Boosting: graph + time + field",
        "boost_full_no_age": "Boosting: graph + time, age omitted",
    }
    years = sorted(test["year"].unique())
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 5.2), layout="constrained", sharey=True)
    positions = np.arange(len(methods))
    offsets = np.linspace(-.14, .14, len(years))
    for ax, (target, title) in zip(axes, METRICS.items(), strict=True):
        subset = test[test["target"] == target]
        for idx, (year, offset) in enumerate(zip(years, offsets, strict=True)):
            rows = subset[subset["year"] == year].set_index("method").reindex(methods)
            ax.scatter(rows["ndcg_at_10"], positions + offset, s=31,
                       color=COLORS[idx % len(COLORS)], label=f"{year} → {year + 1}")
        ax.set(xlim=(-.025, 1.025), title=title, xlabel="NDCG@10")
        ax.set_yticks(positions, list(methods.values()))
        ax.grid(axis="x", alpha=.24)
    axes[-1].legend(frameon=False, loc="lower right")
    axes[0].invert_yaxis()
    fig.suptitle("Held-out prediction rankings, by evaluation year")
    save_figure(fig, output / "prediction_performance.png")


def run(root, descriptive_only):
    results, output = root / "results", root / "figures"
    results.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    panel = pd.read_parquet(root / "data" / "importance.parquet")
    if panel.duplicated(["year", "horizon", "theorem_id"]).any():
        raise ValueError("Duplicate candidate in an origin/horizon")
    with threadpool_limits(limits=1):
        cohorts, similarity = analyze_bias(panel, results)
        analyze_sensitivity(panel, results)
    h1 = panel[panel["horizon"] == 1]
    year = int(h1["year"].max())
    render_graph_growth(pd.read_csv(results / "graph_evolution.csv"), output)
    render_age(h1[h1["year"] == year], output)
    render_cohorts(cohorts, year, output)
    render_similarity(similarity, sorted(h1["year"].unique())[-2:], output)
    if not descriptive_only:
        render_prediction_performance(results / "prediction_metrics.csv", output)
    print(f"Analyzed {len(panel):,} annual candidate-horizon rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--descriptive-only", action="store_true")
    args = parser.parse_args()
    run(args.root, args.descriptive_only)
