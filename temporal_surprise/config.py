"""Validate a dataset-independent experiment configuration and its one-factor grid."""
import math
import re
from pathlib import Path

from .io import digest, read_json

PARAMETERS = ("L", "H", "gamma")
DEFAULT = {"L": 6, "H": 3, "gamma": 0.5}
DEFAULT_SWEEP = {"L": [3, 12], "H": [1, 6], "gamma": [0, .25, .75, 1]}
DEFAULT_KS = (25, 50, 100)
METHODS = ("Historical Mean", "Linear Trend", "GraphSAGE", "TGN",
           "Preferential Attachment", "PageRank", "Ours")
SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*\Z")


def integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def parameter(name, value):
    if name != "gamma":
        return integer(value, name, 1)
    if type(value) not in (float, int) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("gamma must be a number in [0,1]")
    return float(value)


def setting_grid(default, sweep, base_only=False):
    base = {"id": "default", "factor": None, **default}
    yield base
    if base_only:
        return
    for name in PARAMETERS:
        for value in sweep.get(name, []):
            if value != default[name]:
                yield {**base, name: value, "id": f"{name}_{value:g}", "factor": name}


def load_config(path, base_only=False):
    path = Path(path).resolve()
    cfg = read_json(path)
    base = cfg.get("default", {})
    if set(base) - set(PARAMETERS):
        raise ValueError(f"Unknown default parameters: {sorted(set(base) - set(PARAMETERS))}")
    sweep = cfg.get("sweep", DEFAULT_SWEEP)
    if set(sweep) - set(PARAMETERS):
        raise ValueError(f"Unknown sweep parameters: {sorted(set(sweep) - set(PARAMETERS))}")
    default = {name: parameter(name, base.get(name, DEFAULT[name])) for name in PARAMETERS}
    changes = {name: list(dict.fromkeys(parameter(name, v) for v in values)) for name, values in sweep.items()}
    ks = sorted({integer(k, "K", 1) for k in cfg.get("k_values", DEFAULT_KS)})
    if not ks:
        raise ValueError("k_values needs at least one positive K")
    seed = integer(cfg.get("seed", 0), "seed")
    datasets = {}
    for entry in cfg.get("datasets", []):
        name = entry["name"]
        if not isinstance(name, str) or not SAFE_NAME.fullmatch(name) or name in datasets:
            raise ValueError(f"Invalid or repeated dataset name: {name!r}")
        cuts = {key: integer(entry[key], key) for key in ("train_cutoff", "validation_cutoff", "observation_end")}
        if not 0 < cuts["train_cutoff"] < cuts["validation_cutoff"] < cuts["observation_end"]:
            raise ValueError(f"{name}: require 0 < train_cutoff < validation_cutoff < observation_end")
        allow_same = entry.get("allow_same_period", False)
        if type(allow_same) is not bool:
            raise ValueError(f"{name}: allow_same_period must be true or false")
        inputs = {key: (path.parent / entry[key]).resolve() for key in ("nodes", "edges")}
        datasets[name] = {
            **cuts, **{key: str(value) for key, value in inputs.items()},
            "input_sha256": {key: digest(value) for key, value in inputs.items()},
            "period_unit": entry.get("period_unit", "period"), "allow_same_period": allow_same,
        }
    if not datasets:
        raise ValueError("Specify at least one dataset")
    return {"seed": seed, "k_values": ks, "settings": list(setting_grid(default, changes, base_only)),
            "datasets": datasets, "methods": list(METHODS), "profile": "local_quick"}
