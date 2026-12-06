"""Train once per model/setting and checkpoint complete test forecasts."""
import importlib.metadata
import math
import platform
import resource
import time
from pathlib import Path

import numpy as np
from filelock import FileLock
from threadpoolctl import threadpool_limits

from .config import load_config
from .data import OriginData, TemporalGraph
from .evaluation import PREDICTION_FIELDS
from .io import Budget, BudgetExceeded, digest, read_json, write_csv, write_json
from .models import (fit_ours, fit_volume, historical_mean, linear_trend, ours, pagerank,
                     preferential_attachment)
from .report import generate


def save_predictions(path, data, method, seed, setting, forecasts):
    if set(forecasts) != set(data.test):
        raise ValueError(f"{method}: incomplete test origins")

    def rows():
        for t in data.test:
            baseline, future = data.labels(t)
            count = np.asarray(forecasts[t], dtype=np.float64)
            if count.shape != future.shape or not np.isfinite(count).all() or np.any(count < 0):
                raise ValueError(f"{method}: nonfinite, negative or incomplete forecast at {t}")
            log_baseline = np.log1p(baseline)
            actual_surprise = np.log1p(future) - log_baseline
            predicted_surprise = np.zeros_like(count) if method == "Historical Mean" else np.log1p(count) - log_baseline
            for values in zip(data.ids[:len(future)], baseline, future, actual_surprise, count, predicted_surprise):
                yield dict(zip(PREDICTION_FIELDS, (data.dataset, setting, method, seed, t, *values)))

    write_csv(path, PREDICTION_FIELDS, rows())


def run_model(method, data, cfg, output, check):
    fit = None
    if method in ("GraphSAGE", "TGN"):
        from . import neural
        forecasts = neural.run(method, data, cfg, cfg["seed"], output, check)
    elif method in ("Historical Mean", "Linear Trend"):
        rule = historical_mean if method == "Historical Mean" else linear_trend
        forecasts = {t: rule(data, t) for t in data.test}
    else:
        if method == "Ours":
            fit = fit_ours(data, check)
            forecasts = {t: ours(data, t, fit) for t in data.test}
        else:
            fit = fit_volume(data)
            rule = preferential_attachment if method == "Preferential Attachment" else pagerank
            forecasts = {t: rule(data, t, fit["scale"]) for t in data.test}
    if fit is not None:
        write_json(output / "fit.json", fit)
    return forecasts


def run_case(output, data, setting, model_cfg, methods, budget):
    case = output / data.dataset / setting["id"]
    audit_path = case / "case.json"
    audit = data.audit()
    if not data.train or not data.val or not data.test:
        audit.update(status="INELIGIBLE", reason="A split has no complete eligible origin")
        write_json(audit_path, audit)
        print(data.dataset, setting["id"], "INELIGIBLE", flush=True)
        return

    audit.update(status="RUNNING", prediction_sha256={})
    write_json(audit_path, audit)
    for method in methods:
        model_out = case / "models" / method
        status_path = model_out / "status.json"
        pred_path = case / "predictions" / f"{method}.csv.gz"
        previous = read_json(status_path) if status_path.is_file() else {}
        if previous.get("status") == "COMPLETE":
            if not pred_path.is_file() or digest(pred_path) != previous["prediction_sha256"]:
                raise ValueError(f"Saved prediction checksum changed: {pred_path}")
            audit["prediction_sha256"][method] = previous["prediction_sha256"]
            continue
        started = time.monotonic()
        try:
            budget.check()
            forecasts = run_model(method, data, model_cfg, model_out, budget.check)
            save_predictions(pred_path, data, method, model_cfg["seed"], setting["id"], forecasts)
            checksum = digest(pred_path)
            audit["prediction_sha256"][method] = checksum
            write_json(status_path, {"status": "COMPLETE", "prediction_sha256": checksum,
                                     "seconds": time.monotonic() - started,
                                     "process_peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024})
            print(data.dataset, setting["id"], method, "COMPLETE", flush=True)
        except BudgetExceeded as exc:
            write_json(status_path, {"status": "TIMEOUT", "reason": str(exc)})
            write_json(audit_path, {**audit, "status": "TIMEOUT", "reason": str(exc)})
            raise
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
            write_json(status_path, {"status": "FAILED", "reason": reason})
            write_json(audit_path, {**audit, "status": "FAILED", "reason": reason})
            raise
    write_json(audit_path, {**audit, "status": "COMPLETE"})


def run(configuration, output, device, threads, minutes, base_only):
    """Execute or resume an identical frozen experiment in one output directory."""
    if not math.isfinite(minutes) or minutes <= 0 or threads < 1:
        raise ValueError("Provide a finite positive budget and at least one CPU thread")
    import torch

    cuda = torch.device(device)
    if cuda.type == "cuda" and not torch.cuda.is_available():
        raise ValueError(f"{device} is unavailable; choose --device cpu or an available CUDA device")
    experiment = load_config(configuration, base_only)
    package = Path(__file__).parent
    manifest = {
        "experiment": experiment, "device": device, "threads": threads,
        "runtime": {"python": platform.python_version(), "numpy": np.__version__,
                    "torch": str(torch.__version__), "threadpoolctl": importlib.metadata.version("threadpoolctl"),
                    "gpu": torch.cuda.get_device_name(cuda) if cuda.type == "cuda" else None},
        "implementation_sha256": {path.name: digest(path) for path in sorted(package.glob("*.py"))},
    }
    model_cfg = {"profile": experiment["profile"], "device": device, "threads": threads,
                 "seed": experiment["seed"]}
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(output / ".run.lock", timeout=0), threadpool_limits(limits=threads):
        freeze = output / "run_manifest.json"
        if freeze.is_file() and read_json(freeze) != manifest:
            raise ValueError(f"{output} contains a different run. Choose a new output directory.")
        write_json(freeze, manifest)
        meter = Budget(minutes)
        try:
            for dataset, spec in experiment["datasets"].items():
                meter.check()
                graph = TemporalGraph(dataset, spec)
                write_json(output / dataset / "data_audit.json", graph.audit())
                for setting in experiment["settings"]:
                    meter.check()
                    data = OriginData(graph, setting, max(experiment["k_values"]))
                    run_case(output, data, setting, {**model_cfg, "L": data.L, "H": data.H,
                                                     "graph_gamma": data.gamma},
                             experiment["methods"], meter)
        except BudgetExceeded:
            generate(output)
            write_json(output / "execution.json", {"status": "TIMEOUT", "seconds": time.monotonic()-meter.start})
            raise
        score_rows = generate(output)
        write_json(output / "execution.json", {"status": "COMPLETE" if score_rows else "NO_ELIGIBLE_CASES",
                                               "seconds": time.monotonic()-meter.start, "model_rows": score_rows})
        if not score_rows:
            raise ValueError("No eligible setting; inspect case_status.csv and the chronological cutoffs")
    print(f"{score_rows} model rows written to {output / 'report.md'}", flush=True)
