"""Prepare the two checked SNAP cohorts for the published Hep pilot experiment."""

import argparse
from pathlib import Path
import shutil
import sys
import tempfile
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from temporal_surprise.adapters import prepare_snap_hep
from temporal_surprise.io import digest, read_json


def verify_raw(path, record):
    if path.stat().st_size != record["bytes"] or digest(path) != record["sha256"]:
        raise ValueError(f"Raw input differs from the archived source: {path}")


def download(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as scratch:
        downloaded = Path(scratch) / path.name
        with urlopen(record["url"], timeout=60) as source, downloaded.open("wb") as stream:
            shutil.copyfileobj(source, stream)
        verify_raw(downloaded, record)
        downloaded.replace(path)


def raw_input(dataset, record, raw_dir):
    if raw_dir is None:
        path = ROOT / ".runs" / "hep" / "raw" / record["filename"]
        if not path.exists():
            download(path, record)
    else:
        path = raw_dir / record["filename"]
        if not path.is_file():
            path = raw_dir / dataset / record["filename"]
    verify_raw(path, record)
    return path


def validate_prepared(directory, record, config):
    for filename, sha256 in record["normalized_sha256"].items():
        path = directory / filename
        if digest(path) != sha256:
            raise ValueError(f"Normalized input differs from the archived cohort: {path}")
    provenance = read_json(directory / "provenance.json")
    expected = {
        "nodes": record["nodes"], "edges": record["edges"],
        "first_accession_month": record["first_month"],
        "observation_end": config["observation_end"], "period_unit": config["period_unit"],
    }
    for key, value in expected.items():
        if provenance[key] != value:
            raise ValueError(f"{directory}: unexpected {key}: {provenance[key]}")
    generated = read_json(directory / "experiment.json")["datasets"][0]
    for key in ("train_cutoff", "validation_cutoff", "observation_end", "allow_same_period"):
        if generated[key] != config[key]:
            raise ValueError(f"{directory}: unexpected split or graph option {key}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, help="use checked local edge lists instead of downloading")
    args = parser.parse_args()
    lock = read_json(HERE / "input_manifest.json")
    cfg = read_json(HERE / "experiment.json")

    for spec in cfg["datasets"]:
        dataset = spec["name"]
        record = lock["datasets"][dataset]
        directory = (HERE / spec["nodes"]).resolve().parent
        if not (directory / "experiment.json").is_file():
            path = raw_input(dataset, record, args.raw_dir)
            prepare_snap_hep(path, directory, dataset, lock["prefix_nodes"])
        validate_prepared(directory, record, spec)
        print(f"{dataset}: {record['nodes']:,} papers, {record['edges']:,} edges; checksums verified")


if __name__ == "__main__":
    main()
