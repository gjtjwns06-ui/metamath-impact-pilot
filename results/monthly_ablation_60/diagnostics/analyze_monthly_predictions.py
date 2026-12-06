"""Diagnose the month-level metrics using paired saved forecasts."""
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from statistics import fmean
from itertools import groupby
import csv
import gzip
import json
import sys

import numpy as np

sys.path.insert(0, str(Path.cwd()))
from temporal_surprise.config import load_config
from temporal_surprise.data import TemporalGraph
from temporal_surprise.evaluation import OriginScore, tie_keys
from temporal_surprise.io import digest

ROOT = Path(".runs/monthly_ablation_60")
OUT = ROOT / "diagnostics"
OUT.mkdir(parents=True, exist_ok=True)
observations, differences, ranks = [], [], []
summary = {}
for slug, methods in (("metamath", ("Ours", "TGN")), ("gene_ontology", ("Ours", "PageRank", "Preferential Attachment"))):
    conf = load_config(Path("results/monthly_ablation_60/input") / slug / "experiment.json", base_only=True)
    dataset, spec = next(iter(conf["datasets"].items()))
    graph = TemporalGraph(dataset, spec)
    case = ROOT / "runs" / slug / dataset / "default"
    audit = json.loads((case / "case.json").read_bytes())
    provenance = json.loads((Path("results/monthly_ablation_60/input") / slug / "provenance.json").read_bytes())
    for method in methods:
        assert digest(case / "predictions" / f"{method}.csv.gz") == audit["prediction_sha256"][method]
    with ExitStack() as stack:
        readers = [
            csv.DictReader(stack.enter_context(gzip.open(case / "predictions" / f"{m}.csv.gz", "rt", encoding="utf-8", newline="")))
            for m in methods
        ]
        joined = zip(*readers, strict=True)
        for t, records in groupby(joined, key=lambda row: int(row[0]["origin"])):
            rows = list(records)
            n = len(rows)
            assert n == audit["test_candidate_counts"][str(t)]
            ids = [row[0]["paper_id"] for row in rows]
            assert ids == graph.ids[:n].tolist()
            assert all(
                (first["origin"], first["paper_id"], first["B"], first["Y"], first["S"])
                == (other["origin"], other["paper_id"], other["B"], other["Y"], other["S"])
                for first, *rest in rows for other in rest
            )
            b, y, actual = np.asarray([[float(r[0][k]) for k in ("B", "Y", "S")] for r in rows]).T
            shat = np.array([[float(r["S_hat"]) for r in row] for row in rows]).T
            yhat = np.array([[float(r["Y_hat"]) for r in row] for row in rows]).T
            mse = (shat - actual[None, :])**2
            month = provenance["snapshots"][t]["month"]
            score = OriginScore(ids, actual, dataset, t, [25, 50, 100])
            true_order = np.lexsort((tie_keys(ids, "truth", dataset, t), -actual))
            rank_order = {m: np.lexsort((score.pred_keys, -shat[j])) for j, m in enumerate(methods)}
            volumes = graph.direct_cumulative[t, :n]
            observed_deg = np.percentile(volumes, 90)
            baseline_zero = b==0
            future_zero = y==0
            test_head = np.zeros(n,dtype=bool)
            test_head[true_order[:100]] = True
            observed = {
                "dataset": slug, "origin": t, "as_of": month, "candidates": n,
                "past_zero": int(baseline_zero.sum()), "future_zero": int(future_zero.sum()),
                "actual_upward": int((actual > 0).sum()),
                "actual_top100_average_increase": float(actual[test_head].mean()),
                "actual_top100_past_zero": int(baseline_zero[test_head].sum()),
                "actual_top100_oldest_direct_ref_median": float(np.median(volumes[test_head])),
                "mean_actual_reference_score": float(y.mean()),
                "mean_actual_reference_score_if_positive": float(y[~future_zero].mean()),
                "actual_reference_score_sum": float(y.sum()),
                "next_three_months_new_nodes": int(graph.arrivals[t+1:t+4].sum()),
            }
            observations.append(observed)
            groups = {
                "future_zero": future_zero,
                "future_positive": ~future_zero,
                "used_then_zero": ~baseline_zero & future_zero,
                "no_recent_usage": baseline_zero,
                "recent_usage": ~baseline_zero,
                "actual_positive_increase": actual > 0,
                "no_positive_increase": actual <= 0,
                "actual_top100": test_head,
                "remaining_candidates": ~test_head,
            }
            for j, m in enumerate(methods):
                for group, mask in groups.items():
                    k = int(mask.sum())
                    differences.append({
                        "dataset": slug, "origin": t, "as_of": month, "method": m, "group": group,
                        "group_size": k, "candidate_count": n, "mean_group_squared_error": float(mse[j, mask].mean()) if k else 0,
                        "contribution_to_overall_mse": float(mse[j, mask].sum() / n),
                        "forecast_exact_zero_share_in_group": float((yhat[j, mask] == 0).mean()) if k else 0,
                        "mean_predicted_score_in_group": float(shat[j, mask].mean()) if k else 0,
                        "mean_actual_score_in_group": float(actual[mask].mean()) if k else 0,
                        "mean_predicted_reference_score_in_group": float(yhat[j, mask].mean()) if k else 0,
                    })
                for k in (25,50,100):
                    chosen = rank_order[m][:k]
                    head = true_order[:k]
                    rankings = {
                        "dataset": slug, "origin": t, "as_of": month, "method": m, "k": k,
                        "SCR": float(score.gain[chosen].sum() / score.oracle[k]),
                        "actual_topk_members_in_predicted_topk": len(set(head)&set(chosen)),
                        "positive_actual_within_predicted_topk": int((actual[chosen]>0).sum()),
                        "high_past_degree_within_predicted_topk": int((volumes[chosen]>=observed_deg).sum()),
                        "direct_ref_degree_median_within_predicted_topk": float(np.median(volumes[chosen])),
                        "mean_actual_increase_within_predicted_topk": float(actual[chosen].mean()),
                        "mean_prediction_given_to_actual_topk": float(shat[j, head].mean()),
                        "actual_topk_assigned_nonpositive_prediction": int((shat[j, head]<=0).sum()),
                    }
                    if m == "PageRank":
                        other = rank_order["Ours"][:k]
                        exclusive_a = np.setdiff1d(other, chosen)
                        exclusive_p = np.setdiff1d(chosen, other)
                        rankings.update(mean_gain_only_pagerank=float(score.gain[exclusive_p].mean()) if len(exclusive_p) else 0,
                                        mean_gain_only_acir=float(score.gain[exclusive_a].mean()) if len(exclusive_a) else 0)
                    else:
                        rankings.update(mean_gain_only_pagerank=None, mean_gain_only_acir=None)
                    ranks.append(rankings)

def save(file, rows):
    with (OUT / file).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

save("monthly_observed_patterns.csv", observations)
save("monthly_error_by_group.csv", differences)
save("monthly_ranking_diagnostics.csv", ranks)

for ds in ("metamath", "gene_ontology"):
    obs = [r for r in observations if r["dataset"] == ds]
    print(ds, "share Y=0", fmean(r["future_zero"]/r["candidates"] for r in obs),
          "share S>0", fmean(r["actual_upward"]/r["candidates"] for r in obs),
          "avg conditional Y>0", fmean(r["mean_actual_reference_score_if_positive"] for r in obs),
          "top100 average actual S", fmean(r["actual_top100_average_increase"] for r in obs))
    for m in ("Ours","TGN") if ds=="metamath" else ("Ours","PageRank","Preferential Attachment"):
        for group in ("future_zero","future_positive","no_recent_usage","recent_usage","actual_top100","remaining_candidates"):
            selected=[r for r in differences if r["dataset"]==ds and r["method"]==m and r["group"]==group]
            print(ds,m,group,*[(key, round(fmean(row[key] for row in selected),6)) for key in (
                "mean_group_squared_error","contribution_to_overall_mse","forecast_exact_zero_share_in_group",
                "mean_predicted_score_in_group","mean_actual_score_in_group")])
        if ds == "gene_ontology":
            for k in (25,50,100):
                chosen = [r for r in ranks if r["dataset"]==ds and r["method"]==m and r["k"]==k]
                print(m, k, {key:round(fmean(r[key] for r in chosen),6) for key in
                    ("SCR","actual_topk_members_in_predicted_topk","positive_actual_within_predicted_topk",
                     "high_past_degree_within_predicted_topk","direct_ref_degree_median_within_predicted_topk",
                     "mean_actual_increase_within_predicted_topk","mean_prediction_given_to_actual_topk",
                     "actual_topk_assigned_nonpositive_prediction")})
                if m=="PageRank":
                    print("gain exclusive", *(fmean(r[key] for r in chosen) for key in ("mean_gain_only_pagerank","mean_gain_only_acir")))
    if ds=="metamath":
        pairs = defaultdict(float)
        for r in differences:
            if r["dataset"]==ds and r["group"] in ("future_zero","future_positive"):
                pairs[r["as_of"]] += (1 if r["method"]=="Ours" else -1) * r["contribution_to_overall_mse"]
        print("difference by month", sorted(pairs.items(), key=lambda item: -item[1]))
