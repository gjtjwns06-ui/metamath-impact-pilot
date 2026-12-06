"""Regression tests for the portable graph and final table contract."""

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from temporal_surprise.config import METHODS, load_config
from temporal_surprise.data import OriginData, TemporalGraph
from temporal_surprise.evaluation import OriginScore, PREDICTION_FIELDS, paired_results
from temporal_surprise.io import digest, write_csv, write_json
from temporal_surprise.models import citation_pagerank
from temporal_surprise.report import generate


class TemporalSurpriseTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def graph(self, edges):
        spec = {"nodes": str(self.root / "nodes.csv"), "edges": str(self.root / "edges.csv"),
                "observation_end": 8, "train_cutoff": 3, "validation_cutoff": 5, "allow_same_period": True}
        nodes = (("lemma/A", 0), ("lemma-B", 0), ("new C", 1), ("D", 2))
        write_csv(spec["nodes"], ("node_id", "period"), (dict(node_id=n, period=t) for n, t in nodes))
        write_csv(spec["edges"], ("source", "target"), (dict(source=s, target=t) for s, t in edges))
        return TemporalGraph("proofs", spec)

    def test_dependency_orientation_and_shortest_distance(self):
        graph = self.graph((("lemma-B", "lemma/A"), ("new C", "lemma-B"),
                            ("D", "new C"), ("D", "lemma/A")))
        self.assertEqual(graph.ids.tolist(), ["lemma/A", "lemma-B", "new C", "D"])
        view = OriginData(graph, {"L": 1, "H": 1, "gamma": .5}, 2)
        np.testing.assert_allclose(view.importance[1, :2], [.5, 1.0])
        # D reaches lemma/A directly and through C/B. Count its shortest path once.
        np.testing.assert_allclose(view.labels(1)[1], [1., .5, 1.])
        self.assertEqual(len(view.edges(0)[0]), 1)
        direct, _ = graph.importance(0)
        np.testing.assert_array_equal(direct, graph.direct)

    def test_rejects_cycles_and_future_references(self):
        with self.assertRaisesRegex(ValueError, "cycle"):
            self.graph((("lemma/A", "lemma-B"), ("lemma-B", "lemma/A")))
        with self.assertRaisesRegex(ValueError, "noncausal"):
            self.graph((("lemma/A", "D"),))

    def test_pagerank_and_scr_contract(self):
        p = citation_pagerank(np.array([1, 2], dtype=int), np.array([0, 1], dtype=int), 4)
        self.assertAlmostEqual(p.sum(), 1)
        self.assertGreater(p[0], p[1])
        true = np.array([3., 2., 1.])
        score = OriginScore(["a", "β", "c"], true, "arbitrary-ids", 2, [1, 2])
        result = score.score(np.array([3., 1., 2.]))
        self.assertEqual(result["SCR@1+"], 1)
        self.assertEqual(result["SCR@2+"], .8)
        self.assertAlmostEqual(result["MSE"], 2/3)
        zeros = OriginScore(["x", "y"], np.zeros(2), "test", 2, [1])
        self.assertIsNone(zeros.score(np.ones(2))["SCR@1+"])

    def test_bootstrap_reuses_paired_months_and_abstains_for_overlap(self):
        monthly = {"Benchmark": {i: {"MSE": x+2} for i, x in enumerate(range(6))},
                   "Ours": {i: {"MSE": x} for i, x in enumerate(range(6))}}
        [valid] = paired_results(monthly, ["MSE"], ["Benchmark", "Ours"], 3, 1)
        [unavailable] = paired_results(monthly, ["MSE"], ["Benchmark", "Ours"], 6, 1)
        self.assertEqual(valid["draws"], 36)
        self.assertEqual((valid["ci95_low"], valid["ci95_high"]), (2, 2))
        self.assertEqual(unavailable["ci95_status"], "unavailable")

    def test_report_only_uses_saved_predictions(self):
        source = self.root / "source"
        source.mkdir()
        for filename in ("nodes.csv", "edges.csv"):
            (source / filename).write_text("unused during report\n")
        config = self.root / "experiment.json"
        write_json(config, {"datasets": [{"name": "custom", "nodes": "source/nodes.csv", "edges": "source/edges.csv",
                                          "train_cutoff": 3, "validation_cutoff": 5, "observation_end": 8}],
                            "k_values": [1, 2], "default": {"L": 1, "H": 1}, "sweep": {}})
        experiment = load_config(config)
        output = self.root / "out"
        write_json(output / "run_manifest.json", {"experiment": experiment})
        case = output / "custom" / "default"
        hashes = {}
        for method in METHODS:
            path = case / "predictions" / f"{method}.csv.gz"
            rows = []
            for t in (5, 6, 7):
                for node, y in (("node-i", 0), ("beta", 1)):
                    predicted = y if method == "Ours" else 0
                    rows.append(dict(zip(PREDICTION_FIELDS, ("custom", "default", method, 0, t, node, 0,
                                                             y, math.log1p(y), predicted, math.log1p(predicted)))))
            write_csv(path, PREDICTION_FIELDS, rows)
            hashes[method] = digest(path)
        write_json(case / "case.json", {"status": "COMPLETE", "train_origins": [1, 2],
                                       "validation_origins": [3, 4], "test_origins": [5, 6, 7],
                                       "test_candidate_counts": {str(t): 2 for t in (5, 6, 7)},
                                       "prediction_sha256": hashes})
        source.rename(self.root / "moved_input")
        self.assertEqual(generate(output), 7)
        self.assertIn("**0.000000 ± 0.000000**", (output / "report.md").read_text())
        self.assertEqual(len((output / "paired_intervals.csv").read_text().splitlines()), 19)


if __name__ == "__main__":
    unittest.main()
