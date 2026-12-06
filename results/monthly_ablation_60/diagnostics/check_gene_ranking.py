"""Check if ACIR's loss and its graph inputs account for Gene Ontology ranking errors."""
from pathlib import Path
import csv
import math
import sys

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path.cwd()))
from temporal_surprise.config import load_config
from temporal_surprise.data import OriginData, TemporalGraph
from temporal_surprise.evaluation import OriginScore, tie_keys
from temporal_surprise.models import citation_pagerank, impulse_design

root = Path(".runs/monthly_ablation_60")
out = root / "diagnostics"
out.mkdir(parents=True, exist_ok=True)
config = load_config(Path("results/monthly_ablation_60/input/gene_ontology/experiment.json"), base_only=True)
name, spec = next(iter(config["datasets"].items()))
d = OriginData(TemporalGraph(name, spec), config["settings"][0], max(config["k_values"]))
ks = config["k_values"]
origins = d.train + d.val + d.test
design = {t: impulse_design(d, t) for t in origins}
label = {t: tuple(np.log1p(y) for y in d.labels(t)) for t in origins}
scorers = {t: OriginScore(d.ids[:len(label[t][0])], label[t][1]-label[t][0], name, t, ks) for t in origins}
with (root / "runs/gene_ontology/all_model_metrics.csv").open(encoding="utf-8", newline="") as stream:
    recorded = next(r for r in csv.DictReader(stream) if r["setting"] == "default" and r["method"] == "Ours")

augmented = {}
weights = {}
for t in origins:
    src, dst = d.edges(t)
    size = len(label[t][0])
    rank = citation_pagerank(src, dst, size)
    augmented[t] = np.column_stack((design[t], np.log(rank * size)))
    if t in d.train:
        actual = label[t][1] - label[t][0]
        ranked = np.lexsort((tie_keys(d.ids[:size], "truth", name, t), -actual))
        weights[t] = np.ones(size)
        weights[t][ranked[:100]] = 5

rows, mse_groups = [], []
with threadpool_limits(limits=4):
    for variant, inputs in (("ACIR original", design), ("5x weights for true top100 in training", design),
                            ("Add past PageRank input", augmented)):
        x = [inputs[t] for t in d.train]
        center = np.mean([row.mean(axis=0) for row in x], axis=0)
        scale = np.sqrt(np.mean([np.mean((row-center)**2, axis=0) for row in x], axis=0))
        active = np.logical_or.reduce([np.any(row != x[0][0], axis=0) for row in x])
        def matrix(t):
            row = inputs[t]
            return np.column_stack((np.ones(len(row)), (row[:,active]-center[active])/scale[active]))
        multipliers = {
            t: np.sqrt(weights[t]/weights[t].sum()) if variant.startswith("5x") else np.full(len(label[t][0]), 1/np.sqrt(len(label[t][0])))
            for t in d.train
        }
        coeff, *_ = np.linalg.lstsq(np.concatenate([matrix(t)*multipliers[t][:,None] for t in d.train]),
                                   np.concatenate([label[t][1]*multipliers[t] for t in d.train]), rcond=None)
        for split, dates in (("validation", d.val), ("test", d.test)):
            all_scores = [scorers[t].score(np.maximum(0,matrix(t)@coeff)-label[t][0]) for t in dates]
            row = {"variant": variant, "split": split, "origins": len(dates),
                   **{metric:math.fsum(r[metric] for r in all_scores)/len(dates) for metric in all_scores[0]}}
            if split == "test" and variant == "ACIR original":
                for metric in all_scores[0]:
                    assert math.isclose(float(recorded[metric+"_mean"]), row[metric], abs_tol=1e-12)
            rows.append(row)
            if split == "test" and variant != "Add past PageRank input":
                for t in dates:
                    past, future = label[t]
                    actual = future-past
                    prediction = np.maximum(0, matrix(t)@coeff)-past
                    squared = (actual-prediction)**2
                    truth = np.lexsort((tie_keys(d.ids[:len(past)], "truth", name, t), -actual))[:100]
                    head = np.zeros(len(past), bool)
                    head[truth] = True
                    mse_groups.append({"variant":variant, "origin":t,
                        "top100_contribution":squared[head].sum()/len(past),
                        "others_contribution":squared[~head].sum()/len(past),
                        "positive_actual_contribution":squared[actual>0].sum()/len(past),
                        "other_actual_contribution":squared[actual<=0].sum()/len(past)})


with (out / "gene_acir_controlled_ranking.csv").open("w", encoding="utf-8", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
for row in rows:
    print(row)

with (out / "gene_pressure_mse_by_group.csv").open("w", encoding="utf-8", newline="") as stream:
    writer=csv.DictWriter(stream, fieldnames=mse_groups[0].keys())
    writer.writeheader()
    writer.writerows(mse_groups)
for variant in sorted({r["variant"] for r in mse_groups}):
    group = [r for r in mse_groups if r["variant"]==variant]
    print(variant,{key:np.mean([r[key] for r in group]) for key in group[0] if key.endswith("_contribution")})
