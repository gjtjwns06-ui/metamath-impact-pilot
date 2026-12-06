"""Rebuild numeric and Markdown tables without fitting or touching input graphs."""
import statistics

from .evaluation import EPS, load_forecasts, metric_names, paired_results
from .io import digest, read_json, write_csv, atomic_text

STATUS = {"favors_ours": "Ours", "favors_benchmark": "Benchmark",
          "includes_zero": "Includes zero", "unavailable": "N/A"}


def _table(headers, rows):
    def line(cells):
        return "| " + " | ".join(str(x).replace("|", r"\|") for x in cells) + " |"
    return "\n".join([line(headers), line(["---"] * len(headers)), *(line(row) for row in rows)])


def _mean_sd(value, sd):
    if value is None:
        return "N/A"
    if sd is None:
        return f"{value:.6f} ± N/A"
    return f"{value:.6f} ± {sd:.6f}"


def _interval(low, high):
    return "N/A" if low is None else f"[{low:+.5f}, {high:+.5f}]"


def _means(monthly, methods, metrics):
    wide = {}
    for method in methods:
        row = {}
        for metric in metrics:
            active = [point[metric] for point in monthly[method].values() if point[metric] is not None]
            row[f"{metric}_mean"] = statistics.fmean(active) if active else None
            row[f"{metric}_sd"] = statistics.stdev(active) if len(active) > 1 else None
            row[f"{metric}_origins"] = len(active)
        wide[method] = row
    return wide


def _leaders(stats, pairs, methods, metrics):
    for metric in metrics:
        key = f"{metric}_mean"
        available = [(method, stats[method][key]) for method in methods[:-1] if stats[method][key] is not None]
        if not available:
            yield {"metric": metric, "strongest_benchmark": None, "ours_mean": stats["Ours"][key],
                   "best_benchmark_mean": None, "point_win": None, "benchmarks_beaten_family95": 0,
                   "family95_all": "N/A", "delta_favoring_ours": None, "ci95_low": None, "ci95_high": None,
                   "family95_low": None, "family95_high": None, "family95_status": "unavailable"}
            continue
        best = (min if metric == "MSE" else max)(value for _, value in available)
        leaders = [method for method, value in available if abs(value-best) <= EPS]
        relevant = [row for row in pairs if row["metric"] == metric]
        strongest = next(row for row in relevant if row["benchmark"] == leaders[0])
        wins = sum(row["family95_status"] == "favors_ours" for row in relevant)
        yield {"metric": metric, "strongest_benchmark": " | ".join(leaders), "ours_mean": stats["Ours"][key],
               "best_benchmark_mean": best, "point_win": strongest["delta_favoring_ours"] > EPS,
               "benchmarks_beaten_family95": wins,
               "family95_all": "N/A" if strongest["family95_status"] == "unavailable" else str(wins == len(methods)-1),
               **{name: strongest[name] for name in ("delta_favoring_ours", "ci95_low", "ci95_high",
                                                   "family95_low", "family95_high", "family95_status")}}


def generate(output):
    """Read only the immutable run manifest, audits, and saved test forecasts."""
    manifest = read_json(output / "run_manifest.json")
    cfg = manifest["experiment"]
    methods, metrics = cfg["methods"], metric_names(cfg["k_values"])
    model_fields = ["dataset", "setting", "method", *(f"{m}_{s}" for m in metrics for s in ("mean", "sd", "origins"))]
    pair_fields = ["dataset", "setting", "metric", "benchmark", "paired_origins", "block_length", "draws", "sampling",
                   "delta_favoring_ours", "ci95_low", "ci95_high", "ci95_status", "family_size",
                   "family95_low", "family95_high", "family95_status"]
    leader_fields = ["dataset", "setting", "metric", "strongest_benchmark", "ours_mean", "best_benchmark_mean",
                     "point_win", "benchmarks_beaten_family95", "family95_all", "delta_favoring_ours",
                     "ci95_low", "ci95_high", "family95_low", "family95_high", "family95_status"]
    descriptions = ["# Reference-graph surprise forecast", "",
                    f"Model seed {cfg['seed']}. Values are mean ± SD across eligible test origins.",
                    "A positive paired difference favors Ours. The 95% circular-block intervals are exploratory.", "",
                    "## Setting and dataset coverage", ""]
    case_rows, all_months, all_means, all_pairs, all_leaders, sections = [], [], [], [], [], []
    for setting in cfg["settings"]:
        name = setting["id"]
        family_size = len(cfg["datasets"]) * len(metrics) * (len(methods)-1)
        for dataset, spec in cfg["datasets"].items():
            case = output / dataset / name
            audit = read_json(case / "case.json") if (case / "case.json").exists() else {}
            status = audit.get("status", "NOT RUN")
            reason = audit.get("reason", "")
            case_rows.append({"dataset": dataset, "setting": name, "L": setting["L"], "H": setting["H"],
                              "gamma": setting["gamma"], "period_unit": spec["period_unit"], "status": status, "reason": reason,
                              "train_origins": len(audit.get("train_origins", [])),
                              "validation_origins": len(audit.get("validation_origins", [])),
                              "test_origins": len(audit.get("test_origins", []))})
            if status != "COMPLETE":
                continue
            expected = {int(t): n for t, n in audit["test_candidate_counts"].items()}
            shared = {}
            monthly = {}
            for method in methods:
                path = case / "predictions" / f"{method}.csv.gz"
                if digest(path) != audit["prediction_sha256"][method]:
                    raise ValueError(f"Prediction integrity check failed: {path}")
                monthly[method] = load_forecasts(path, dataset, name, method, cfg["seed"], expected, cfg["k_values"], shared)
                all_months.extend({"dataset": dataset, "setting": name, "method": method, "origin": t,
                                   "candidates": expected[t], **point} for t, point in monthly[method].items())
            stats = _means(monthly, methods, metrics)
            pairs = list(paired_results(monthly, metrics, methods, setting["H"], family_size))
            leaders = list(_leaders(stats, pairs, methods, metrics))
            ids = {"dataset": dataset, "setting": name}
            rows = [{**ids, "method": method, **stats[method]} for method in methods]
            all_means.extend(rows)
            all_pairs.extend({**ids, **r} for r in pairs)
            all_leaders.extend({**ids, **r} for r in leaders)
            write_csv(output / "tables" / f"{dataset}_{name}.csv", model_fields, rows)
            table_rows = []
            for method in methods:
                vals = []
                for metric in metrics:
                    value = stats[method][f"{metric}_mean"]
                    active = [x[f"{metric}_mean"] for x in stats.values() if x[f"{metric}_mean"] is not None]
                    best = (min if metric == "MSE" else max)(active) if active else None
                    cell = _mean_sd(value, stats[method][f"{metric}_sd"])
                    vals.append(f"**{cell}**" if value is not None and abs(value - best) <= EPS else cell)
                table_rows.append([method, *vals])
            sections += [f"## {dataset} · {name}", "", _table(("Method", *metrics), table_rows), "",
                         _table(("Metric", "Strongest benchmark", "Δ favors Ours", "95% paired CI",
                                 "95% family CI", "Family decision", "Ours above all six"), [
                             [r["metric"], r["strongest_benchmark"] or "N/A",
                              f"{r['delta_favoring_ours']:+.6f}" if r["delta_favoring_ours"] is not None else "N/A",
                              _interval(r["ci95_low"], r["ci95_high"]), _interval(r["family95_low"], r["family95_high"]),
                              STATUS[r["family95_status"]], r["family95_all"]]
                             for r in leaders
                         ]), ""]
    descriptions.extend([_table(("Dataset", "Setting", "L", "H", "γ", "Train", "Validation", "Test", "Status"),
                                [[row[k] for k in ("dataset", "setting", "L", "H", "gamma", "train_origins",
                                                   "validation_origins", "test_origins", "status")] for row in case_rows]), ""])
    if not all_means:
        descriptions.extend(["No setting has complete compatible predictions.", ""])
    descriptions.extend(["The family interval uses Bonferroni across dataset × benchmark × metric within each setting.",
                         "Block length is max(2, H). Fewer than two blocks yield N/A.",
                         "The paired interval uses the same test origins for both models. SD describes origin-level variation.", ""])
    atomic_text(output / "report.md", "\n".join(descriptions + sections))
    write_csv(output / "case_status.csv", list(case_rows[0]), case_rows)
    write_csv(output / "all_model_metrics.csv", model_fields, all_means)
    write_csv(output / "monthly_metrics.csv", ("dataset", "setting", "method", "origin", "candidates", *metrics), all_months)
    write_csv(output / "paired_intervals.csv", pair_fields, all_pairs)
    write_csv(output / "ablation_summary.csv", leader_fields, all_leaders)
    return len(all_means)
