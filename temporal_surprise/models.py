"""Count forecasts for the five CPU models in the final model comparison."""
import math

import numpy as np


def divide(x, y):
    return np.divide(x, y, out=np.zeros_like(x, dtype=np.float64), where=y > 0)


def historical_mean(data, t):
    months, size, present = data.window(t)
    return data.H * (data.importance[months, :size] * present).sum(axis=0) / present.sum(axis=0)


def linear_trend(data, t):
    months, size, present = data.window(t)
    history = data.importance[months, :size] * present
    length = present.sum(axis=0)
    mean = history.sum(axis=0) / length
    centered = months[:, None] - (t - (length - 1) / 2)
    slope = divide((centered * history).sum(axis=0), (length.astype(float)**3 - length)/12)
    return data.H * np.maximum(0, mean + (length + data.H)*slope/2)


def observed_volume(data, t):
    months, size, _ = data.window(t)
    return float(data.importance[months, :size].sum() * (data.H / data.L))


def fit_volume(data):
    realized = math.fsum(float(data.labels(t)[1].mean()) for t in data.train)
    expected = math.fsum(observed_volume(data, t) / int(data.counts[t]) for t in data.train)
    return {"scale": realized / expected if expected > 0 else 1.0,
            "training_origins": data.train, "parameters": 1}


def preferential_attachment(data, t, scale):
    weight = data.direct_cumulative[t, :data.counts[t]] + 1
    return weight * (scale * observed_volume(data, t) / weight.sum())


def citation_pagerank(source, target, size, damping=.85, tol=1e-12):
    degree = np.bincount(source, minlength=size)
    dangling = degree == 0
    score = np.full(size, 1.0 / size)
    for _ in range(200):
        incoming = np.bincount(target, weights=score[source] / degree[source], minlength=size)
        updated = damping * incoming + (1 - damping + damping * score[dangling].sum()) / size
        if np.abs(updated - score).sum() < tol:
            return updated / updated.sum()
        score = updated
    raise ArithmeticError("PageRank failed to converge to the fixed L1 tolerance")


def pagerank(data, t, scale):
    source, target = data.edges(t)
    return citation_pagerank(source, target, int(data.counts[t])) * (scale * observed_volume(data, t))


IMPULSE_FEATURES = ("log_age", "inverse_relative_age", "reference_importance", "recent_direct",
                    "lifetime_importance", "reference_count", "forecast_arrivals", "own_importance_impulse",
                    "own_direct_impulse", "incoming_neighbor_impulse", "incoming_neighbor_presence",
                    "young_own_importance_impulse", "young_own_direct_impulse", "young_incoming_neighbor_impulse")


def impulse_design(data, t):
    months, size, present = data.window(t)
    hist_i = data.importance[months, :size] * present
    hist_d = data.direct[months, :size] * present
    age = t - data.birth[:size]
    newness = data.L / (data.L + age)
    ref_i = np.log1p(data.H * divide(hist_i.sum(axis=0), present.sum(axis=0)))
    ref_d = np.log1p(data.H * divide(hist_d.sum(axis=0), present.sum(axis=0)))
    i_impulse = np.log1p(data.H * hist_i[-1]) - ref_i
    d_impulse = np.log1p(data.H * hist_d[-1]) - ref_d
    source, target = data.edges(t)
    degree = np.bincount(target, minlength=size)
    incoming = divide(np.bincount(target, weights=i_impulse[source], minlength=size), degree)
    arrivals = data.H * data.arrivals[months].mean()
    return np.column_stack((
        np.log1p(age), newness, ref_i, ref_d, np.log1p(data.importance_cumulative[t, :size]),
        np.log1p(data.outdegree[:size]), np.full(size, np.log1p(arrivals)), i_impulse, d_impulse,
        incoming, degree > 0, newness * i_impulse, newness * d_impulse, newness * incoming,
    ))


def _augment(features, active, center, scale):
    return np.column_stack((np.ones(len(features)), (features[:, active]-center)/scale))


def fit_ours(data, check):
    designs, targets = [], []
    for t in data.train:
        check()
        designs.append(impulse_design(data, t))
        targets.append(np.log1p(data.labels(t)[1]))
    center = np.mean([x.mean(axis=0) for x in designs], axis=0)
    scale = np.sqrt(np.mean([np.mean((x-center)**2, axis=0) for x in designs], axis=0))
    active = np.logical_or.reduce([np.any(x != designs[0][0], axis=0) for x in designs])
    center, scale = center[active], scale[active]
    matrix = np.concatenate([_augment(x, active, center, scale)/np.sqrt(len(x)) for x in designs])
    target = np.concatenate([y/np.sqrt(len(y)) for y in targets])
    coefficients, _, rank, _ = np.linalg.lstsq(matrix, target, rcond=None)
    return {"model": "R002_C03", "training_origins": data.train,
            "feature_names": list(IMPULSE_FEATURES), "retained": active.tolist(),
            "centers": center.tolist(), "scales": scale.tolist(),
            "coefficients_intercept_first": coefficients.tolist(), "numerical_rank": int(rank)}


def ours(data, t, fitted):
    features = impulse_design(data, t)
    matrix = _augment(features, fitted["retained"], fitted["centers"], fitted["scales"])
    return np.expm1(np.maximum(0, matrix @ fitted["coefficients_intercept_first"]))
