"""Load a dated reference DAG and expose leakage-safe origin views."""

import heapq

import numpy as np

from .io import read_csv


def topological_order(birth, edges):
    """Parents precede every dependent while periods remain chronological."""
    dependents = {node: [] for node in birth}
    pending = dict.fromkeys(birth, 0)
    for source, target in edges:
        dependents[target].append(source)
        pending[source] += 1
    ready = [(birth[node], node) for node, count in pending.items() if not count]
    heapq.heapify(ready)
    order = []
    while ready:
        _, node = heapq.heappop(ready)
        order.append(node)
        for child in dependents[node]:
            pending[child] -= 1
            if not pending[child]:
                heapq.heappush(ready, (birth[child], child))
    if len(order) != len(birth):
        raise ValueError("Reference edges form a cycle, including within-period dependencies")
    return order


def ancestry(parents):
    """One shortest distance per reachable referenced node."""
    rows = []
    scratch = np.full(len(parents), np.iinfo(np.int32).max, dtype=np.int32)
    for direct in parents:
        pieces = [direct]
        for parent in direct:
            nodes, distances = rows[parent]
            scratch[nodes] = np.minimum(scratch[nodes], distances + 1)
            pieces.append(nodes)
        nodes = np.unique(np.concatenate(pieces)).astype(np.int32, copy=False)
        scratch[direct] = 1
        rows.append((nodes, scratch[nodes]))
        scratch[nodes] = np.iinfo(np.int32).max
    return rows


class TemporalGraph:
    """Append-only dependencies first observed with the source node."""

    def __init__(self, dataset, spec):
        self.dataset = dataset
        self.spec = spec
        end = spec["observation_end"]
        birth = {}
        for row in read_csv(spec["nodes"], ("node_id", "period")):
            node = row["node_id"]
            period = int(row["period"])
            if not node or node != node.strip() or node in birth or not 0 <= period <= end:
                raise ValueError(f"{dataset}: invalid node ID, duplicate or period: {row}")
            birth[node] = period
        if not birth:
            raise ValueError(f"{dataset}: no nodes")
        edges = set()
        for row in read_csv(spec["edges"], ("source", "target")):
            source, target = row["source"], row["target"]
            if source not in birth or target not in birth or source == target:
                raise ValueError(f"{dataset}: unknown endpoint or self edge: {row}")
            if birth[source] < birth[target] or (
                birth[source] == birth[target] and not spec["allow_same_period"]
            ):
                raise ValueError(f"{dataset}: noncausal edge or a disallowed same-period edge: {row}")
            if (source, target) in edges:
                raise ValueError(f"{dataset}: duplicate edge: {row}")
            edges.add((source, target))
        order = topological_order(birth, edges) if spec["allow_same_period"] else sorted(birth, key=lambda n: (birth[n], n))
        self.ids = np.asarray(order, dtype=str)
        self.birth = np.array([birth[node] for node in order], dtype=np.int32)
        self.arrivals = np.bincount(self.birth, minlength=end + 1)
        self.counts = self.arrivals.cumsum()
        lookup = {node: i for i, node in enumerate(order)}
        indexed = np.asarray(sorted((lookup[s], lookup[t]) for s, t in edges), dtype=np.int64).reshape(-1, 2)
        self.src, self.dst = indexed.T
        assert np.all(self.src > self.dst)
        self.edge_ends = np.searchsorted(self.src, self.counts, side="left")
        self.outdegree = np.bincount(self.src, minlength=len(order))
        parents = np.split(self.dst.astype(np.int32), self.outdegree.cumsum()[:-1])
        self.ancestors = ancestry(parents)
        self.direct = np.zeros((end + 1, len(order)), dtype=np.float64)
        np.add.at(self.direct, (self.birth[self.src], self.dst), 1)
        self.direct_cumulative = self.direct.cumsum(axis=0)
        self._importance = None

    def importance(self, gamma):
        if self._importance is None or self._importance[0] != gamma:
            if gamma == 0:
                value = self.direct
                cumulative = self.direct_cumulative
            else:
                value = np.zeros_like(self.direct)
                for node, (references, distances) in enumerate(self.ancestors):
                    value[self.birth[node], references] += gamma ** (distances - 1)
                cumulative = value.cumsum(axis=0)
            self._importance = gamma, value, cumulative
        return self._importance[1:]

    def edges(self, origin):
        end = self.edge_ends[origin]
        return self.src[:end], self.dst[:end]

    def audit(self):
        return {"papers": len(self.ids), "edges": len(self.src),
                "same_period_edges": int(np.count_nonzero(self.birth[self.src] == self.birth[self.dst])),
                "period_counts": self.arrivals.tolist()}


class OriginData:
    """Setting-specific historical windows, discounted outcomes and causal features."""

    def __init__(self, graph, setting, maximum_k):
        self.dataset = graph.dataset
        self.graph = graph
        self.L, self.H, self.gamma = setting["L"], setting["H"], setting["gamma"]
        self.ids, self.birth, self.counts = graph.ids, graph.birth, graph.counts
        self.arrivals, self.outdegree = graph.arrivals, graph.outdegree
        self.direct, self.direct_cumulative = graph.direct, graph.direct_cumulative
        self.importance, self.importance_cumulative = graph.importance(self.gamma)

        def origins(start, cutoff):
            return [t for t in range(max(self.L, start), cutoff - self.H + 1)
                    if self.counts[t] >= maximum_k]

        cfg = graph.spec
        self.train = origins(self.L, cfg["train_cutoff"])
        self.val = origins(cfg["train_cutoff"], cfg["validation_cutoff"])
        self.test = origins(cfg["validation_cutoff"], cfg["observation_end"])
        self._labels = {}
        self._features = {}

    def window(self, origin):
        months = np.arange(origin - self.L + 1, origin + 1)
        size = self.counts[origin]
        available = months[:, None] >= self.birth[None, :size]
        return months, size, available

    def edges(self, origin):
        return self.graph.edges(origin)

    def labels(self, origin):
        if origin not in self._labels:
            months, size, available = self.window(origin)
            baseline = self.H * (self.importance[months, :size] * available).sum(axis=0) / available.sum(axis=0)
            future = self.importance[origin + 1:origin + self.H + 1, :size].sum(axis=0)
            self._labels[origin] = baseline, future
        return self._labels[origin]

    def features(self, origin):
        if origin not in self._features:
            months, size, available = self.window(origin)
            direct = self.direct[months, :size] * available
            importance = self.importance[months, :size] * available
            source, target = self.edges(origin)
            rate = direct.sum(axis=0) / available.sum(axis=0)
            neighbor_sum = np.bincount(target, weights=rate[source], minlength=size)
            neighbor_mean = neighbor_sum / np.maximum(1, self.direct_cumulative[origin, :size])
            local = np.column_stack((self.direct_cumulative[origin, :size],
                                     self.importance_cumulative[origin, :size], self.outdegree[:size],
                                     origin - self.birth[:size], neighbor_sum, neighbor_mean))
            arrivals = np.broadcast_to(self.arrivals[months], (size, self.L))
            self._features[origin] = np.column_stack((
                np.log1p(direct.T), np.log1p(importance.T), available.T,
                np.log1p(local), np.log1p(arrivals),
            )).astype(np.float32)
        return self._features[origin]

    def audit(self):
        return {"train_origins": self.train, "validation_origins": self.val, "test_origins": self.test,
                "test_candidate_counts": {str(t): int(self.counts[t]) for t in self.test}}
