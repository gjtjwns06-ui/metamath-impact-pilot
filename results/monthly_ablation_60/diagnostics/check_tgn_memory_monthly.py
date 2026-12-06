"""Re-fit monthly TGN with persistent memory reset after each month."""
from pathlib import Path
from statistics import fmean
from unittest.mock import patch
import csv
import math
import sys

import numpy as np
import torch
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path.cwd()))
from temporal_surprise import neural
from temporal_surprise.config import load_config
from temporal_surprise.data import OriginData, TemporalGraph
from temporal_surprise.evaluation import OriginScore

root = Path(".runs/monthly_ablation_60")
out = root / "diagnostics"
out.mkdir(parents=True, exist_ok=True)
config = load_config(Path("results/monthly_ablation_60/input/metamath/experiment.json"), base_only=True)
dataset, spec = next(iter(config["datasets"].items()))
setting = config["settings"][0]
data = OriginData(TemporalGraph(dataset, spec), setting, max(config["k_values"]))
opts = dict(profile=config["profile"], device="cpu", threads=4, seed=config["seed"],
            L=data.L, H=data.H, graph_gamma=data.gamma)

class TGNWithoutCrossMonthMemory(neural.TGN):
    def observe(self, state, events, month):
        memory, last_observation = state
        return super().observe((torch.zeros_like(memory), last_observation), events, month)

with patch.object(neural, "TGN", TGNWithoutCrossMonthMemory), threadpool_limits(limits=4):
    forecast = neural.run("TGN", data, opts, config["seed"], out / "no_tgn_memory_checkpoints", lambda: None)

score_records = []
meta_monthly = root / "runs/metamath/monthly_metrics.csv"
with meta_monthly.open(encoding="utf-8", newline="") as stream:
    reference = {int(r["origin"]):float(r["MSE"]) for r in csv.DictReader(stream)
                 if r["setting"] == "default" and r["method"] == "TGN"}
assert set(reference) == set(data.test)
for t in data.test:
    b, y = data.labels(t)
    ids = data.ids[:len(b)]
    scorer = OriginScore(ids, np.log1p(y) - np.log1p(b), dataset, t, config["k_values"])
    scored = scorer.score(np.log1p(forecast[t]) - np.log1p(b))
    score_records.append({"origin": t, "tgn_original_MSE": reference[t], "tgn_reset_MSE": scored.pop("MSE"), **scored})

with (out / "monthly_tgn_memory_ablation.csv").open("w", encoding="utf-8", newline="") as handle:
    writer=csv.DictWriter(handle, fieldnames=list(score_records[0]))
    writer.writeheader()
    writer.writerows(score_records)

print({key: fmean(r[key] for r in score_records) for key in score_records[0] if key != "origin"})
