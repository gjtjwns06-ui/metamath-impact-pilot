import csv
import gzip

from itertools import groupby
from pathlib import Path
from statistics import fmean
import sys

import numpy as np
sys.path.insert(0, str(Path.cwd()))
from temporal_surprise.config import load_config
from temporal_surprise.evaluation import tie_keys

root = Path(".runs/monthly_ablation_60")
out = root/"diagnostics"
out.mkdir(parents=True, exist_ok=True)
pred = next((root/"runs/gene_ontology").glob("*/default/predictions"))
dataset = next(iter(load_config(Path("results/monthly_ablation_60/input/gene_ontology/experiment.json"), base_only=True)["datasets"]))
months = []
with gzip.open(pred/"Ours.csv.gz", "rt") as ours, gzip.open(pred/"PageRank.csv.gz", "rt") as pr:
    both = zip(csv.DictReader(ours), csv.DictReader(pr), strict=True)
    for origin, paired in groupby(both, lambda p: int(p[0]["origin"])):
        rows = list(paired)
        ids = [o["paper_id"] for o, p in rows]
        assert ids == [p["paper_id"] for o, p in rows]
        b, s, o, p = np.array([[float(o["B"]), float(o["S"]), float(o["S_hat"]), float(p["S_hat"])] for o,p in rows]).T
        truth = np.lexsort((tie_keys(ids, "truth", dataset, origin), -s))[:100]
        quiet = b[truth] == 0
        months.append({
            "origin":origin,"quiet_top100":int(quiet.sum()),
            "quiet_top100_ours_no_increase":int(np.count_nonzero(quiet & (o[truth]<=0))),
            "quiet_top100_pagerank_no_increase":int(np.count_nonzero(quiet & (p[truth]<=0))),
            "other_top100_ours_no_increase":int(np.count_nonzero(~quiet & (o[truth]<=0))),
            "other_top100_pagerank_no_increase":int(np.count_nonzero(~quiet & (p[truth]<=0))),
        })
with (out/"gene_scr_quiet_top100.csv").open("w", encoding="utf-8", newline="") as stream:
    writer=csv.DictWriter(stream, fieldnames=months[0].keys())
    writer.writeheader()
    writer.writerows(months)
print({key: fmean(m[key] for m in months) for key in months[0] if key!="origin"})
