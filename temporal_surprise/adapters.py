"""Convert local datasets into the experiment's reference-DAG interchange format."""
import gzip
from collections import Counter
from datetime import date
from pathlib import Path

from .config import DEFAULT, DEFAULT_SWEEP
from .io import read_csv, read_json, write_csv, write_json


def write_dataset(output, name, birth, edges, end, unit, same_period, provenance):
    output = Path(output)
    if (output / "experiment.json").exists():
        raise ValueError(f"{output} already contains a prepared dataset; choose a new output directory")
    nodes = {node: time for node, time in birth.items() if time <= end}
    kept = {(source, target) for source, target in edges if source in nodes and target in nodes}
    write_csv(output / "nodes.csv", ("node_id", "period"),
              ({"node_id": node, "period": nodes[node]} for node in sorted(nodes, key=lambda n: (nodes[n], n))))
    write_csv(output / "edges.csv", ("source", "target"),
              ({"source": source, "target": target} for source, target in sorted(kept)))
    size = end + 1
    write_json(output / "experiment.json", {
        "seed": 0, "k_values": [25, 50, 100], "default": DEFAULT, "sweep": DEFAULT_SWEEP,
        "datasets": [{"name": name, "nodes": "nodes.csv", "edges": "edges.csv",
                      "train_cutoff": int(.6 * size) - 1, "validation_cutoff": int(.8 * size) - 1,
                      "observation_end": end, "period_unit": unit, "allow_same_period": same_period}],
    })
    write_json(output / "provenance.json", {
        **provenance, "nodes": len(nodes), "edges": len(kept), "observation_end": end, "period_unit": unit,
        "cutoff_policy": "complete observed periods only; suggested 60/20/20 temporal cutoffs",
    })
    return output / "experiment.json"


def prepare_metamath_pilot(source, output, period_days=5):
    source = Path(source)
    if period_days < 1:
        raise ValueError("period_days must be positive")
    config = read_json(source / "config.json")
    baseline = date.fromisoformat(config["baseline_as_of"])
    complete = date.fromisoformat(config["observation_end"])
    end = (complete - baseline).days // period_days
    days = {}
    for row in read_csv(source / "theorems.csv", ("theorem", "introduced_at")):
        name = row["theorem"]
        if name in days:
            raise ValueError(f"Duplicate theorem: {name}")
        days[name] = (date.fromisoformat(row["introduced_at"]) - baseline).days if row["introduced_at"] else 0
        if days[name] < 0 or days[name] > (complete - baseline).days:
            raise ValueError(f"Observation date outside the configured Metamath sample: {row}")
    birth = {node: (day + period_days - 1) // period_days for node, day in days.items()}
    edges = set()
    for row in read_csv(source / "edges.csv", ("prerequisite", "theorem")):
        dependent, prerequisite = row["theorem"], row["prerequisite"]
        if dependent not in days or prerequisite not in days or days[prerequisite] > days[dependent]:
            raise ValueError(f"Unknown endpoint or prerequisite newer than dependent: {row}")
        edges.add((dependent, prerequisite))
    return write_dataset(output, "metamath-pilot", birth, edges, end, f"{period_days}-day bin", True, {
        "source": config["source"], "original_baseline_commit": config["baseline_commit"],
        "original_end_commit": config["end_commit"], "baseline_as_of": config["baseline_as_of"],
        "observed_through": config["observation_end"], "dependencies": "first observed proof, dependent to prerequisite",
        "left_censoring": "Theorems present at baseline are assigned period 0; age measures observed tenure.",
    })


def snap_month(value):
    if not value.isascii() or not value.isdecimal() or len(value) > 7:
        raise ValueError(f"Invalid legacy arXiv identifier: {value!r}")
    node = value.zfill(7)
    yy, month, seq = int(node[:2]), int(node[2:4]), int(node[4:])
    year = 1900 + yy if yy >= 91 else 2000 + yy
    if not 1991 <= year <= 2007 or not 1 <= month <= 12 or not seq:
        raise ValueError(f"Invalid legacy arXiv identifier: {value!r}")
    return node, year * 12 + month - 1


def prepare_snap_hep(path, output, name, prefix_nodes=5000):
    if prefix_nodes < 1:
        raise ValueError("prefix_nodes must be positive")
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    birth, edges = {}, set()
    removed = Counter()
    with opener(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            first, second = line.split()
            source, source_month = snap_month(first)
            target, target_month = snap_month(second)
            birth[source], birth[target] = source_month, target_month
            if source == target:
                removed["self"] += 1
            elif source_month <= target_month:
                removed["same_or_future_period"] += 1
            elif (source, target) in edges:
                removed["duplicate"] += 1
            else:
                edges.add((source, target))
    if len(birth) < prefix_nodes:
        raise ValueError(f"Only {len(birth)} nodes; reduce --prefix-nodes")
    start = min(birth.values())
    end = sorted(birth.values())[prefix_nodes - 1] - start
    return write_dataset(output, name, {node: month - start for node, month in birth.items()}, edges, end,
                         "arXiv accession month", False, {
        "source": path.name, "prefix_threshold": prefix_nodes,
        "first_accession_month": f"{start // 12}-{start % 12 + 1:02d}",
        "filtered_raw_edges": dict(removed), "clock": "legacy arXiv YYMMNNN accession month",
    })
