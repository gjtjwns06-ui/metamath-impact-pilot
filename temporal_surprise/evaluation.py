"""Deterministic origin metrics and paired confidence intervals from forecasts."""
import hashlib
import itertools
import json
import math

import numpy as np

from .io import read_csv

PREDICTION_FIELDS = ("dataset", "setting", "method", "seed", "origin", "paper_id",
                     "B", "Y", "S", "Y_hat", "S_hat")
EPS = 1e-12


def metric_names(ks):
    return ("MSE", *(f"SCR@{k}+" for k in ks))


def tie_keys(ids, role, dataset, origin):
    return np.array([
        hashlib.sha256(json.dumps([0, role, dataset, origin, 1, node], separators=(",", ":"))
                       .encode("utf-8")).hexdigest()
        for node in ids
    ], dtype="S64")


class OriginScore:
    """A reusable, label-only ranking for one evaluation origin."""

    def __init__(self, ids, true, dataset, origin, ks):
        if len(ids) < max(ks):
            raise ValueError(f"{dataset} at {origin}: fewer than {max(ks)} candidates")
        self.true = true
        self.ks = ks
        self.gain = np.maximum(true, 0)
        truth = np.lexsort((tie_keys(ids, "truth", dataset, origin), -true))
        self.oracle = {k: math.fsum(self.gain[truth[:k]]) for k in ks}
        self.pred_keys = tie_keys(ids, "prediction", dataset, origin)

    def score(self, predicted):
        order = np.lexsort((self.pred_keys, -predicted))
        output = {"MSE": float(np.mean((predicted-self.true)**2))}
        for k, oracle in self.oracle.items():
            output[f"SCR@{k}+"] = math.fsum(self.gain[order[:k]])/oracle if oracle > 0 else None
        return output


def load_forecasts(path, dataset, setting, method, seed, expected, ks, reference):
    """Check exact shared outcomes and score a complete reusable prediction file."""
    groups = {}
    for row in read_csv(path, PREDICTION_FIELDS):
        if (row["dataset"], row["setting"], row["method"], int(row["seed"])) != (dataset, setting, method, seed):
            raise ValueError(f"{path}: prediction identity differs from the manifest")
        origin = int(row["origin"])
        entry = row["paper_id"], *(float(row[name]) for name in ("B", "Y", "S", "Y_hat", "S_hat"))
        groups.setdefault(origin, []).append(entry)
    if set(groups) != set(expected):
        raise ValueError(f"{path}: prediction origins differ from the audited test origins")
    results = {}
    for t in sorted(groups):
        rows = sorted(groups[t], key=lambda row: row[0])
        ids = [row[0] for row in rows]
        if len(set(ids)) != len(ids) or len(ids) != expected[t]:
            raise ValueError(f"{path}: incorrect or duplicate candidate coverage at {t}")
        values = np.array([row[1:] for row in rows], dtype=np.float64)
        if not np.isfinite(values).all() or (values[:, (0, 1, 3)] < 0).any():
            raise ValueError(f"{path}: invalid count or surprise at {t}")
        baseline, actual, surprise, count, forecast = values.T
        ref = np.log1p(baseline)
        np.testing.assert_allclose(surprise, np.log1p(actual)-ref, atol=2e-15, rtol=0)
        np.testing.assert_allclose(forecast, np.log1p(count)-ref, atol=2e-15, rtol=0)
        if t not in reference:
            reference[t] = ids, values[:, :3].copy(), OriginScore(ids, surprise, dataset, t, ks)
        known_ids, known_labels, scorer = reference[t]
        if ids != known_ids or not np.array_equal(known_labels, values[:, :3]):
            raise ValueError(f"{path}: candidate IDs or actual values differ between models at {t}")
        results[t] = scorer.score(forecast)
    return results


def bootstrap(differences, block, family_size):
    """Circular block bootstrap with exact enumeration for small origin sequences."""
    n = len(differences)
    if n < 2 * block:
        return None
    n_blocks = math.ceil(n / block)
    threshold = 50_000
    if n_blocks * math.log(n) <= math.log(threshold):
        starts = np.asarray(list(itertools.product(range(n), repeat=n_blocks)))
        kind = "exhaustive"
    else:
        starts = np.random.default_rng(0).integers(0, n, size=(20_000, n_blocks))
        kind = "monte_carlo_seed_0"
    draws = []
    for sample in np.array_split(starts, math.ceil(len(starts)/512)):
        indices = ((sample[..., None]+np.arange(block)) % n).reshape(len(sample), -1)[:, :n]
        draws.append(differences[indices].mean(axis=1))
    means = np.concatenate(draws)
    tail = .05/(2*family_size)
    nominal = np.quantile(means, (.025, .975), axis=0)
    adjusted = np.quantile(means, (tail, 1-tail), axis=0)
    return nominal, adjusted, len(means), kind


def ci_status(low, high):
    if low is None:
        return "unavailable"
    if low > EPS:
        return "favors_ours"
    if high < -EPS:
        return "favors_benchmark"
    return "includes_zero"


def paired_results(monthly, metrics, methods, horizon, family_size):
    """Yield benchmark contrasts on the same valid origins for every metric."""
    origins = list(monthly["Ours"])
    block = max(2, horizon)
    for metric in metrics:
        origins_valid = [t for t in origins if monthly["Ours"][t][metric] is not None]
        if any([t for t in origins if monthly[method][t][metric] is not None] != origins_valid
               for method in methods):
            raise ValueError(f"{metric}: undefined evaluation origins differ across methods")
        observations = np.asarray([[monthly[method][t][metric] for method in methods]
                                   for t in origins_valid], dtype=float).reshape(-1, len(methods))
        direction = -1 if metric == "MSE" else 1
        differences = direction * (observations[:, -1:] - observations[:, :-1])
        contiguous = all(b-a == 1 for a, b in zip(origins_valid, origins_valid[1:]))
        sampled = bootstrap(differences, block, family_size) if contiguous else None
        for j, method in enumerate(methods[:-1]):
            lo = hi = alo = ahi = None
            draws, kind = 0, "unavailable"
            if sampled:
                nominal, adjusted, draws, kind = sampled
                lo, hi = (float(x) for x in nominal[:, j])
                alo, ahi = (float(x) for x in adjusted[:, j])
            yield {"metric": metric, "benchmark": method, "paired_origins": len(origins_valid),
                   "block_length": block, "draws": draws, "sampling": kind,
                   "delta_favoring_ours": float(differences[:, j].mean()) if origins_valid else None,
                   "ci95_low": lo, "ci95_high": hi, "ci95_status": ci_status(lo, hi),
                   "family_size": family_size, "family95_low": alo, "family95_high": ahi,
                   "family95_status": ci_status(alo, ahi)}
