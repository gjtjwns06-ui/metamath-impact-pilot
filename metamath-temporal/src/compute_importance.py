"""Compute annual Metamath graph features and exact future-use labels."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numba
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numba import njit
from scipy.sparse import csr_matrix


NODE_COLUMNS = (
    "year", "node_index", "theorem_id", "name", "kind", "statement", "contributed",
    "part", "chapter", "section", "first_year", "left_censored",
)
DISCOUNTS = (0.25, 0.5, 0.75)
GAMMA_COLUMNS = ("cascade_gamma_025", "cascade_gamma_050", "cascade_gamma_075")
PAGERANK_DAMPING = 0.85
PAGERANK_TOLERANCE = 1e-10
SECONDS_IN_YEAR = 365.2425 * 86400


@dataclass
class Snapshot:
    year: int
    sorted_ids: np.ndarray
    id_sort_order: np.ndarray
    degree: np.ndarray
    theorems: pa.Table
    theorem_ids: np.ndarray

    def locate(self, identities):
        """Find local nodes by persistent identities, using -1 for absent nodes."""
        insertion = np.searchsorted(self.sorted_ids, identities)
        positions = insertion.clip(max=len(self.sorted_ids) - 1)
        matched = (insertion < len(self.sorted_ids)) & (self.sorted_ids[positions] == identities)
        return np.where(matched, self.id_sort_order[positions], -1)


def to_numpy(table, name):
    return table[name].to_numpy(zero_copy_only=False)


def binary_adjacency(n, sources, targets):
    if sources.size and (sources.min() < 0 or targets.min() < 0 or sources.max() >= n or targets.max() >= n):
        raise ValueError("Edge endpoint exceeds the snapshot's local node indices")
    graph = csr_matrix((np.ones(len(sources), dtype=np.uint8), (sources, targets)), shape=(n, n))
    graph.data.fill(1)
    return graph


@njit(cache=True)
def kahn_order(indptr, indices, in_degree):
    """Compute a topological order and longest path from a source to each node."""
    n = len(in_degree)
    pending = in_degree.copy()
    queue = np.empty(n, dtype=np.int32)
    depth = np.zeros(n, dtype=np.int32)
    size = 0
    for node in range(n):
        if pending[node] == 0:
            queue[size] = node
            size += 1
    head = 0
    while head < size:
        source = queue[head]
        head += 1
        for position in range(indptr[source], indptr[source + 1]):
            target = indices[position]
            depth[target] = max(depth[target], depth[source] + 1)
            pending[target] -= 1
            if pending[target] == 0:
                queue[size] = target
                size += 1
    return queue[:size], depth


def descendant_counts(graph, order, allowed=None):
    """Exact DAG reachability via Python's compact integer bitsets.

    Under a restriction, only the start may lie outside the allowed set.
    """
    pointers = graph.indptr.tolist()
    neighbors = graph.indices.tolist()
    extended = [0] * graph.shape[0]
    counts = np.empty(graph.shape[0], dtype=np.int32)
    bit_index = 0
    for source in order[::-1].tolist():
        reached = 0
        for position in range(pointers[source], pointers[source + 1]):
            reached |= extended[neighbors[position]]
        counts[source] = reached.bit_count()
        if allowed is None or allowed[source]:
            extended[source] = reached | (1 << bit_index)
            bit_index += 1
    return counts


def reverse_pagerank(graph, in_degree):
    """PageRank flows from a proof to the earlier assertions it uses."""
    n = graph.shape[0]
    transition = graph.astype(np.float64)
    rank = np.full(n, 1.0 / n)
    dangling = in_degree == 0
    divisor = np.maximum(in_degree, 1)
    for _ in range(500):
        prior = rank
        rank = PAGERANK_DAMPING * (transition @ (prior / divisor))
        rank += ((1 - PAGERANK_DAMPING) + PAGERANK_DAMPING * prior[dangling].sum()) / n
        if np.abs(rank - prior).sum() <= PAGERANK_TOLERANCE:
            return rank
    raise RuntimeError("Reverse PageRank failed to converge")


@njit(cache=True)
def reverse_bfs_impacts(indptr, indices, roots, cohorts, n_cohorts, weights):
    """Count exact shortest distances to each endpoint-new theorem in its cohort."""
    n = len(indptr) - 1
    direct = np.zeros((n_cohorts, n), dtype=np.int32)
    cascade = np.zeros((n_cohorts, n), dtype=np.int32)
    discounted = np.zeros((n_cohorts, len(weights), n))
    seen = np.zeros(n, dtype=np.int32)
    distance = np.empty(n, dtype=np.int32)
    queue = np.empty(n, dtype=np.int32)
    for root_index in range(len(roots)):
        root = roots[root_index]
        cohort = cohorts[root_index]
        stamp = root_index + 1
        seen[root] = stamp
        queue[0] = root
        distance[root] = 0
        head = 0
        tail = 1
        while head < tail:
            dependent = queue[head]
            head += 1
            steps = distance[dependent] + 1
            for position in range(indptr[dependent], indptr[dependent + 1]):
                prerequisite = indices[position]
                if seen[prerequisite] == stamp:
                    continue
                seen[prerequisite] = stamp
                distance[prerequisite] = steps
                queue[tail] = prerequisite
                tail += 1
                if steps == 1:
                    direct[cohort, prerequisite] += 1
                cascade[cohort, prerequisite] += 1
                for gamma in range(len(weights)):
                    discounted[cohort, gamma, prerequisite] += weights[gamma, steps - 1]
    return direct, cascade, discounted


def future_labels(graph, reverse, order, depth, endpoint, span, theorem_mask, first_year):
    """Return horizon arrays; reuse birth-cohort contributions across horizons."""
    cohort = endpoint - first_year
    targets = np.flatnonzero(theorem_mask & (cohort >= 0) & (cohort < span))
    powers = np.asarray(DISCOUNTS)[:, None] ** np.arange(max(1, int(depth.max())))[None, :]
    direct, cascade, discounted = reverse_bfs_impacts(
        reverse.indptr, reverse.indices, targets, cohort[targets], span, powers,
    )
    direct = direct.cumsum(axis=0, dtype=np.int32)
    cascade = cascade.cumsum(axis=0, dtype=np.int32)
    discounted = discounted.cumsum(axis=0)
    for slot in range(span):
        allowed = theorem_mask & (first_year > endpoint - slot - 1)
        new_only = descendant_counts(graph, order, allowed)
        yield {
            "future_new_count": int(allowed.sum()),
            "direct_impact": direct[slot],
            "cascade_impact": cascade[slot],
            **dict(zip(GAMMA_COLUMNS, discounted[slot], strict=True)),
            "cascade_gamma_100": cascade[slot],
            "cascade_new_only": new_only,
        }


def append_arrays(table, arrays):
    for name, values in arrays.items():
        table = table.append_column(name, values)
    return table


def add_historical_features(table, year, degree, in_degree, descendants, rank, depth, history):
    contributed = to_numpy(table, "contributed")
    last_second = datetime(year + 1, 1, 1, tzinfo=timezone.utc).timestamp() - 1
    age_missing = (contributed == -1) | (contributed > last_second)
    ages = (last_second - contributed) / SECONDS_IN_YEAR
    arrays = {
        "age": pa.array(ages, mask=age_missing),
        "age_missing": pa.array(age_missing),
        "degree": pa.array(degree),
        "in_degree": pa.array(in_degree),
        "descendant_count": pa.array(descendants),
        "pagerank": pa.array(rank),
        "topological_depth": pa.array(depth),
    }
    ids = to_numpy(table, "theorem_id")
    for lag in (1, 2):
        earlier = history.get(year - lag)
        previous_locations = earlier.locate(ids) if earlier is not None else np.full(len(table), -1)
        missing = previous_locations == -1
        growth = np.zeros(len(table), dtype=np.int32)
        if earlier is not None:
            growth[~missing] = degree[~missing] - earlier.degree[previous_locations[~missing]]
        arrays[f"degree_growth_{lag}"] = pa.array(growth, mask=missing)
        arrays[f"degree_growth_{lag}_missing"] = pa.array(missing)
    return append_arrays(table, arrays)


def add_horizon_labels(previous, future, future_label, horizon):
    # A theorem remains in the origin cohort even if its identity is absent at the endpoint.
    locations = future.locate(previous.theorem_ids)
    present = locations >= 0
    n = len(present)
    arrays = {
        "horizon": pa.array(np.full(n, horizon, dtype=np.int8)),
        "endpoint_year": pa.array(np.full(n, future.year, dtype=np.int16)),
        "future_present": pa.array(present),
        "future_new_count": pa.array(np.full(n, future_label["future_new_count"], dtype=np.int32)),
    }
    for name, full_values in future_label.items():
        if name == "future_new_count":
            continue
        values = np.zeros(n, dtype=full_values.dtype)
        values[present] = full_values[locations[present]]
        arrays[name] = pa.array(values)
    return append_arrays(previous.theorems, arrays)


def distribution(prefix, values):
    if not len(values):
        return {f"{prefix}_{key}": None for key in ("mean", "p50", "p90", "p95", "p99", "max")}
    quantiles = np.quantile(values, (0.5, 0.9, 0.95, 0.99))
    return {
        f"{prefix}_mean": float(values.mean()),
        **{f"{prefix}_p{p}": float(q) for p, q in zip((50, 90, 95, 99), quantiles, strict=True)},
        f"{prefix}_max": int(values.max()),
    }


def edge_identity_codes(graph, ids):
    if ids.min() < 0 or ids.max() >= 2**32:
        raise ValueError("Assertion IDs must fit uint32 for edge transition counts")
    identities = ids.astype(np.uint64)
    sources = np.repeat(identities, np.diff(graph.indptr))
    return (sources << np.uint64(32)) | identities[graph.indices]


def evolution_record(snapshot, previous, graph, degree, descendants, theorem_mask, first_year,
                     edge_codes, previous_edge_codes):
    births = theorem_mask & (first_year == snapshot.year)
    entered = missing = returned = added_edges = removed_edges = None
    if previous is not None:
        unseen = ~np.isin(snapshot.theorem_ids, previous.theorem_ids, assume_unique=True)
        entered = int(unseen.sum())
        missing = int((~np.isin(previous.theorem_ids, snapshot.theorem_ids, assume_unique=True)).sum())
        returned = int((unseen & (first_year[theorem_mask] < snapshot.year)).sum())
        retained_edges = np.intersect1d(edge_codes, previous_edge_codes, assume_unique=True).size
        added_edges = len(edge_codes) - retained_edges
        removed_edges = len(previous_edge_codes) - retained_edges
    return {
        "year": snapshot.year,
        "assertion_count": graph.shape[0],
        "edge_count": graph.nnz,
        "theorem_count": len(snapshot.theorem_ids),
        "new_theorem_count": int(births.sum()) if previous is not None else None,
        "first_seen_theorem_count": int(births.sum()),
        "absent_previous_theorem_count": entered,
        "returned_theorem_count": returned,
        "disappeared_theorem_count": missing,
        "added_edge_count": added_edges,
        "removed_edge_count": removed_edges,
        **distribution("all_degree", degree),
        **distribution("theorem_degree", degree[theorem_mask]),
        **distribution("all_descendant", descendants),
        **distribution("theorem_descendant", descendants[theorem_mask]),
    }


def working_set_bytes():
    try:
        import psutil
    except ImportError:
        return None
    memory = psutil.Process().memory_info()
    return getattr(memory, "peak_wset", memory.rss)


def compute_panel(data_dir, panel_path, results_dir, first, last, max_horizon):
    if not first < last or not 1 <= max_horizon <= 3:
        raise ValueError("Select at least two years and a maximum horizon between one and three")
    history = {}
    previous_edge_codes = None
    evolution = []
    profiles = []
    start_time = perf_counter()
    n_rows = 0
    panel_path.parent.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    pending_panel = panel_path.with_suffix(".tmp.parquet")
    writer = None
    try:
        for year in range(first, last + 1):
            started = perf_counter()
            filters = [("year", "=", year)]
            nodes = pq.read_table(data_dir / "nodes.parquet", columns=list(NODE_COLUMNS), filters=filters)
            edges = pq.read_table(data_dir / "edges.parquet", columns=["source", "target"], filters=filters)
            if not len(nodes):
                raise ValueError(f"Missing {year} snapshot")
            if not np.array_equal(to_numpy(nodes, "node_index"), np.arange(len(nodes))):
                nodes = nodes.sort_by("node_index")
                if not np.array_equal(to_numpy(nodes, "node_index"), np.arange(len(nodes))):
                    raise ValueError(f"Nondense node_index at {year}")
            ids = to_numpy(nodes, "theorem_id")
            id_order = np.argsort(ids)
            sorted_ids = ids[id_order]
            if (np.diff(sorted_ids) == 0).any():
                raise ValueError(f"Repeated assertion identity at {year}")
            theorem_mask = to_numpy(nodes, "kind") == "theorem"
            first_year = to_numpy(nodes, "first_year")
            if (first_year > year).any():
                raise ValueError(f"Unobserved first-year identity at {year}")
            graph = binary_adjacency(len(nodes), to_numpy(edges, "source"), to_numpy(edges, "target"))
            del edges
            reverse = graph.T.tocsr()
            degree = np.diff(graph.indptr)
            in_degree = np.diff(reverse.indptr)
            order, depth = kahn_order(graph.indptr, graph.indices, in_degree)
            if len(order) != len(nodes):
                raise ValueError(f"Cycle in proof dependency graph at {year}")
            descendants = descendant_counts(graph, order)
            rank = reverse_pagerank(graph, in_degree)
            featured = add_historical_features(
                nodes, year, degree, in_degree, descendants, rank, depth, history,
            )
            theorems = featured.filter(pa.array(theorem_mask))
            snapshot = Snapshot(year, sorted_ids, id_order, degree, theorems, ids[theorem_mask])
            edge_codes = edge_identity_codes(graph, ids)
            evolution.append(evolution_record(
                snapshot, history.get(year - 1), graph, degree, descendants, theorem_mask, first_year,
                edge_codes, previous_edge_codes,
            ))
            previous_edge_codes = edge_codes
            features_end = perf_counter()
            span = min(max_horizon, year - first)
            if span:
                for horizon, labels in enumerate(future_labels(
                    graph, reverse, order, depth, year, span, theorem_mask, first_year
                ), start=1):
                    panel = add_horizon_labels(history[year - horizon], snapshot, labels, horizon)
                    if writer is None:
                        writer = pq.ParquetWriter(pending_panel, panel.schema, compression="zstd")
                    writer.write_table(panel)
                    n_rows += len(panel)
            history[year] = snapshot
            history.pop(year - max(2, max_horizon), None)
            elapsed = perf_counter() - started
            profiles.append({
                "year": year,
                "features_seconds": round(features_end - started, 3),
                "label_and_write_seconds": round(elapsed - (features_end - started), 3),
                "working_set_bytes": working_set_bytes(),
            })
            print(f"{year}: {len(nodes):,} assertions, {graph.nnz:,} edges, {elapsed:.2f}s", flush=True)
    finally:
        if writer is not None:
            writer.close()
    pending_panel.replace(panel_path)

    with (results_dir / "graph_evolution.csv").open("w", encoding="utf-8", newline="") as handle:
        csv_writer = csv.DictWriter(handle, fieldnames=list(evolution[0]))
        csv_writer.writeheader()
        csv_writer.writerows(evolution)
    profile = {
        "first_year": first,
        "last_year": last,
        "max_horizon": max_horizon,
        "panel_rows": n_rows,
        "elapsed_seconds": round(perf_counter() - start_time, 3),
        "numba_version": numba.__version__,
        "memory_note": "Windows process peak working set; sampled resident set on other platforms",
        "per_snapshot": profiles,
    }
    with (results_dir / "compute_profile.json").open("w", encoding="utf-8") as handle:
        json.dump(profile, handle, indent=2)
        handle.write("\n")
    print(f"Wrote {n_rows:,} panel rows in {profile['elapsed_seconds']:.2f}s", flush=True)


def main():
    base = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=base / "data")
    parser.add_argument("--panel", type=Path)
    parser.add_argument("--results-dir", type=Path, default=base / "results")
    parser.add_argument("--first-year", type=int, default=2015)
    parser.add_argument("--last-year", type=int, default=2025)
    parser.add_argument("--max-horizon", type=int, default=3)
    args = parser.parse_args()
    compute_panel(
        args.data_dir, args.panel or args.data_dir / "panel.parquet", args.results_dir,
        args.first_year, args.last_year, args.max_horizon,
    )


if __name__ == "__main__":
    main()
