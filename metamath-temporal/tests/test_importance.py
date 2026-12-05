import sys
import unittest
from pathlib import Path

import numpy as np
import pyarrow as pa

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from compute_importance import (
    Snapshot, add_horizon_labels, binary_adjacency, descendant_counts, future_labels,
    kahn_order, reverse_pagerank,
)


class ImportanceTest(unittest.TestCase):
    def test_future_scores_and_deleted_candidate(self):
        # A → B → C and A → C provide two paths. X is old and used by future N.
        # B and C both feed J, giving two shortest paths to J.
        edges = [(0, 1), (0, 2), (0, 3), (2, 3), (1, 4), (2, 5), (3, 5), (6, 0)]
        graph = binary_adjacency(7, *np.asarray(edges).T)
        reverse = graph.T.tocsr()
        order, depth = kahn_order(graph.indptr, graph.indices, np.diff(reverse.indptr))
        theorem_mask = np.array([True] * 6 + [False])
        first_year = np.array([2015, 2015, 2016, 2016, 2016, 2017, 2015])
        one_year, two_year = list(future_labels(
            graph, reverse, order, depth, 2017, 2, theorem_mask, first_year,
        ))
        self.assertEqual(descendant_counts(graph, order)[0], 5)
        self.assertEqual(depth[5], 4)
        self.assertEqual(one_year["future_new_count"], 1)
        self.assertEqual(one_year["direct_impact"][0], 0)
        self.assertEqual(one_year["cascade_impact"][0], 1)
        self.assertAlmostEqual(one_year["cascade_gamma_050"][0], 0.5)
        self.assertEqual(one_year["cascade_new_only"][0], 0)
        self.assertEqual(two_year["future_new_count"], 4)
        self.assertEqual(two_year["direct_impact"][0], 2)
        self.assertEqual(two_year["cascade_impact"][0], 4)
        self.assertAlmostEqual(two_year["cascade_gamma_025"][0], 2.5)
        self.assertAlmostEqual(two_year["cascade_gamma_050"][0], 3.0)
        self.assertAlmostEqual(two_year["cascade_gamma_075"][0], 3.5)
        self.assertEqual(two_year["cascade_gamma_100"][0], 4)
        self.assertEqual(two_year["cascade_new_only"][0], 3)

        prior_ids = np.array([0, 30])
        end_ids = np.arange(7)
        prior = Snapshot(
            2015, prior_ids, np.arange(2), np.array([1, 0]),
            pa.table({"theorem_id": prior_ids}), prior_ids,
        )
        endpoint = Snapshot(
            2017, end_ids, end_ids, np.diff(graph.indptr),
            pa.table({"theorem_id": end_ids[:-1]}), end_ids[:-1],
        )
        panel = add_horizon_labels(prior, endpoint, two_year, 2)
        self.assertEqual(panel["future_present"].to_pylist(), [True, False])
        self.assertEqual(panel["direct_impact"].to_pylist(), [2, 0])
        self.assertEqual(panel["cascade_impact"].to_pylist(), [4, 0])

    def test_reversed_pagerank_and_binary_edges(self):
        graph = binary_adjacency(3, np.array([0, 0, 1]), np.array([1, 1, 2]))
        reverse = graph.T.tocsr()
        in_degree = np.diff(reverse.indptr)
        order, depth = kahn_order(graph.indptr, graph.indices, in_degree)
        self.assertEqual(graph.nnz, 2)
        self.assertEqual(order.tolist(), [0, 1, 2])
        self.assertEqual(depth.tolist(), [0, 1, 2])
        rank = reverse_pagerank(graph, in_degree)
        self.assertAlmostEqual(rank.sum(), 1.0)
        self.assertGreater(rank[0], rank[1])
        self.assertGreater(rank[1], rank[2])


if __name__ == "__main__":
    unittest.main()
