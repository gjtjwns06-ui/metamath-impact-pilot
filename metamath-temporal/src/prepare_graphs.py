"""Normalize the published annual Metamath snapshots into chronological Parquet tables."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import subprocess
import tempfile
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pyarrow as pa
import pyarrow.csv as arrow_csv
import pyarrow.parquet as pq


CATALOG = "https://networks.skewed.de/net/metamath_setmm"
UPSTREAM = "https://github.com/metamath/set.mm"
PUBLISHER_PINS = "https://git.skewed.de/count0/netzschleuder/-/blob/master/entries/metamath_setmm/__init__.py"
PINS = {
    2015: "b51d49674d85dba11542bb1f3f0a75ed9dcf0551",
    2016: "d3c116ab7db67993e022b3007b3f3ef508ec296d",
    2017: "8fc62600ecab6882174b6f35c1db5299287ce62f",
    2018: "2e21aa61bee33236705466b8577749eca49f5b82",
    2019: "f95b9b427eaedf4c18b794f357df2de71ba9d4f6",
    2020: "55fe226d84fca15cf4fbb6bcc0e3ee0e00fe640e",
    2021: "7455dd7bb5f5ca2b044371f720e67994a0da6750",
    2022: "7a4a1886b2a661013ba432e0b513aa1964a1608a",
    2023: "f81542d33adb25c56983a1325e060abe0e334156",
    2024: "f9d5a5229a02952910ce0a13e5e53906e671669b",
    2025: "cad4c6b1069b00ff7742b1bdc52314643ff3519e",
}
PUBLISHED_SIZE = {
    2015: (29_244, 803_801), 2016: (30_379, 849_904), 2017: (31_981, 916_147),
    2018: (34_034, 987_993), 2019: (36_633, 1_088_443), 2020: (40_426, 1_213_085),
    2021: (42_119, 1_260_493), 2022: (43_270, 1_283_652), 2023: (44_507, 1_312_934),
    2024: (46_567, 1_375_967), 2025: (49_765, 1_484_326),
}
NODE_COLUMNS = {
    "index": pa.int32(), "name": pa.string(), "kind": pa.string(), "statement": pa.string(),
    "part": pa.string(), "chapter": pa.string(), "section": pa.string(),
    "contributor": pa.string(), "contributed": pa.int64(), "discouraged": pa.int32(),
}
EDGE_COLUMNS = {"source": pa.int32(), "target": pa.int32(), "count": pa.int32()}
EVENT_COLUMNS = (
    "year", "event", "theorem_id", "first_year", "old_name", "new_name", "old_kind", "new_kind",
    "old_statement", "new_statement", "evidence_commit", "evidence_subject",
)
KINDS = {"theorem", "axiom", "definition", "syntax"}
LABEL = r"`?([A-Za-z0-9_.-]+)`?"
NAMED_RENAME = re.compile(rf"\b(?:rename|relabel)\s+{LABEL}\s+(?:to|as|->|→)\s+{LABEL}\b", re.I)
ARROW_RENAME = re.compile(rf"^\s*{LABEL}\s*(?:->|→)\s*{LABEL}\s*(?:\(#\d+\))?\s*$")


@dataclass(frozen=True)
class Assertion:
    name: str
    kind: str
    statement: str


@dataclass(frozen=True)
class LabelChange:
    old: str
    new: str
    commit: str
    subject: str


def archive_path(cache: Path, year: int) -> Path:
    archive = cache / f"{year}.csv.zip"
    if not archive.is_file():
        partial = archive.with_suffix(".partial")
        urlretrieve(f"{CATALOG}/files/{year}.csv.zip", partial)
        with zipfile.ZipFile(partial) as dataset:
            if set(dataset.namelist()) != {"nodes.csv", "edges.csv", "gprops.csv"}:
                raise ValueError(f"Unexpected archive layout for {year}")
        partial.replace(archive)
    return archive


def git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], encoding="utf-8", errors="replace")


def prepare_history(repo: Path) -> None:
    if not repo.is_dir():
        subprocess.run(["git", "init", "--bare", "--quiet", str(repo)], check=True)
    present = all(subprocess.run(["git", "-C", str(repo), "cat-file", "-e", f"{PINS[year]}^{{commit}}"],
                                 capture_output=True).returncode == 0 for year in (2015, 2025))
    if not present:
        git(repo, "-c", "http.version=HTTP/1.1", "fetch", "--quiet", "--filter=tree:0", "--no-tags",
            f"{UPSTREAM}.git", f"{PINS[2025]}:refs/heads/annual-2025")


def raw_renames(repo: Path, year: int) -> list[LabelChange]:
    history = git(repo, "log", "--first-parent", "--reverse", "--format=%H%x09%s", f"{PINS[year - 1]}..{PINS[year]}")
    result = []
    for line in history.splitlines():
        if "\t" not in line:
            continue
        commit, subject = line.split("\t", 1)
        match = NAMED_RENAME.search(subject) or ARROW_RENAME.match(subject)
        if match:
            old, new = match.groups()
            result.append(LabelChange(old, new, commit, subject))
    return result


def archive_table(archive: zipfile.ZipFile, member: str, columns: dict[str, pa.DataType]) -> pa.Table:
    with archive.open(member) as handle:
        return arrow_csv.read_csv(
            handle,
            read_options=arrow_csv.ReadOptions(skip_rows=1, column_names=list(columns)),
            parse_options=arrow_csv.ParseOptions(escape_char="\\", double_quote=False, newlines_in_values=True),
            convert_options=arrow_csv.ConvertOptions(column_types=columns),
        )


def load_snapshot(path: Path, year: int) -> tuple[pa.Table, pa.Table, dict]:
    with zipfile.ZipFile(path) as archive:
        nodes = archive_table(archive, "nodes.csv", NODE_COLUMNS).combine_chunks()
        raw_edges = archive_table(archive, "edges.csv", EDGE_COLUMNS).combine_chunks()
    size = nodes.num_rows
    if (size, raw_edges.num_rows) != PUBLISHED_SIZE[year]:
        raise ValueError(f"{year} disagrees with the catalog row counts")
    if not np.array_equal(nodes["index"].to_numpy(), np.arange(size, dtype=np.int32)):
        raise ValueError(f"{year} node indices are not dense and sorted")
    names = nodes["name"].to_pylist()
    kinds = np.array(nodes["kind"].to_pylist(), dtype=object)
    if len(set(names)) != size or set(kinds) != KINDS or not all(names):
        raise ValueError(f"{year} has duplicate names, missing labels, or unrecognized kinds")

    # The archive records proof -> premise. Metamath premises must precede the proof in file order.
    source = raw_edges["target"].to_numpy()
    target = raw_edges["source"].to_numpy()
    if not (np.all(source >= 0) and np.all(target < size) and np.all(source < target)):
        raise ValueError(f"{year} has invalid endpoints or violates Metamath declaration order")
    if not np.all(kinds[target] == "theorem") or np.any(raw_edges["count"].to_numpy() < 1):
        raise ValueError(f"{year} has a non-proof edge or invalid reference count")

    keys = np.unique(source.astype(np.int64) * size + target)
    source = (keys // size).astype(np.int32)
    target = (keys % size).astype(np.int32)
    edges = pa.table({"year": np.full(len(keys), year, dtype=np.int16), "source": source, "target": target})
    name_index = {name: index for index, name in enumerate(names)}
    # A known theorem, mp2, uses the modus ponens axiom, ax-mp, in all archived versions.
    if not np.any((source == name_index["ax-mp"]) & (target == name_index["mp2"])):
        raise ValueError(f"{year} known premise-to-proof edge ax-mp -> mp2 is absent")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    info = {
        "year": year, "source_commit": PINS[year], "archive_url": f"{CATALOG}/files/{year}.csv.zip",
        "archive_sha256": digest.hexdigest(), "archive_bytes": path.stat().st_size, "assertions": size,
        "archived_edge_rows": raw_edges.num_rows, "binary_edges": len(keys),
        "duplicates_removed": raw_edges.num_rows - len(keys), "kind_counts": dict(sorted(Counter(kinds).items())),
        "nonunit_reference_rows": int(np.count_nonzero(raw_edges["count"].to_numpy() != 1)),
        "missing_contributed": int(np.count_nonzero(nodes["contributed"].to_numpy() == -1)),
        "source_index_always_less_than_target": True, "known_direction_ax_mp_to_mp2": True,
    }
    return nodes, edges, info


def assertion_records(nodes: pa.Table) -> dict[str, Assertion]:
    fields = (nodes[column].to_pylist() for column in ("name", "kind", "statement"))
    return {name: Assertion(name, kind, statement) for name, kind, statement in zip(*fields)}


def confirmed_renames(previous: dict[str, Assertion], current: dict[str, Assertion],
                      evidence: list[LabelChange]) -> dict[str, LabelChange]:
    candidates = {}
    for change in evidence:
        old, new = change.old, change.new
        if old == new or old not in previous or new not in current:
            continue
        old_node, new_node = previous[old], current[new]
        if (old_node.kind, old_node.statement) != (new_node.kind, new_node.statement):
            continue
        # Require a transfer: each label must stop naming the matched assertion at its former endpoint.
        if current.get(old) == old_node or previous.get(new) == new_node:
            continue
        candidates[old, new] = change
    old_counts = Counter(old for old, _ in candidates)
    new_counts = Counter(new for _, new in candidates)
    return {new: change for (old, new), change in candidates.items()
            if old_counts[old] == new_counts[new] == 1}


class IdentityTracker:
    def __init__(self, first_snapshot: int, events: csv.writer):
        self.first_snapshot = first_snapshot
        self.events = events
        self.current: dict[str, Assertion] = {}
        self.live: dict[str, int] = {}
        self.name_history: dict[str, int] = {}
        self.last_assertion: dict[int, Assertion] = {}
        self.first_year: list[int] = []

    def record(self, year: int, event: str, identity: int, old: Assertion | None, new: Assertion | None,
               evidence: LabelChange | None = None) -> None:
        self.events.writerow((year, event, identity, self.first_year[identity],
                             old.name if old else "", new.name if new else "",
                             old.kind if old else "", new.kind if new else "",
                             old.statement if old else "", new.statement if new else "",
                             evidence.commit if evidence else "", evidence.subject if evidence else ""))

    def apply(self, year: int, nodes: pa.Table, evidence: list[LabelChange]) -> tuple[pa.Table, dict]:
        current = assertion_records(nodes)
        renames = confirmed_renames(self.current, current, evidence)
        renamed_old = {change.old for change in renames.values()}
        live = {new: self.live[change.old] for new, change in renames.items()}
        live.update((name, self.live[name]) for name in current.keys() & self.live.keys()
                    if name not in renamed_old and name not in renames)
        occupied = set(live.values())
        stats = Counter()
        for name, assertion in current.items():
            if change := renames.get(name):
                identity = live[name]
                self.record(year, "rename", identity, self.current[change.old], assertion, change)
                stats["rename"] += 1
            elif name in live:
                identity = live[name]
            elif (previous_identity := self.name_history.get(name)) is not None and previous_identity not in occupied:
                identity = previous_identity
                self.record(year, "reappeared", identity, self.last_assertion[identity], assertion)
                stats["reappeared"] += 1
            else:
                identity = len(self.first_year)
                self.first_year.append(year)
                if year != self.first_snapshot:
                    self.record(year, "new", identity, None, assertion)
                    stats["new"] += 1
            if (last := self.last_assertion.get(identity)) is not None:
                if last.statement != assertion.statement:
                    self.record(year, "statement_changed", identity, last, assertion)
                    stats["statement_changed"] += 1
                if last.kind != assertion.kind:
                    self.record(year, "kind_changed", identity, last, assertion)
                    stats["kind_changed"] += 1
            live[name] = identity
            occupied.add(identity)

        for name, identity in self.live.items():
            if identity not in occupied:
                self.record(year, "retired", identity, self.current[name], None)
                stats["retired"] += 1
        if len(occupied) != len(current):
            raise ValueError(f"{year} contains two names assigned to the same active identity")

        self.current = current
        self.live = live
        self.name_history.update(live)
        self.last_assertion.update((identity, current[name]) for name, identity in live.items())
        ids = np.fromiter((live[name] for name in current), dtype=np.int64, count=len(current))
        born = np.fromiter((self.first_year[identity] for identity in ids), dtype=np.int16, count=len(ids))
        year_col = np.full(len(ids), year, dtype=np.int16)
        aligned = pa.table({
            "year": year_col, "node_index": nodes["index"], "theorem_id": ids, "name": nodes["name"],
            "kind": nodes["kind"], "statement": nodes["statement"], "contributed": nodes["contributed"],
            "part": nodes["part"], "chapter": nodes["chapter"], "section": nodes["section"],
            "first_year": born, "left_censored": born == self.first_snapshot,
        })
        return aligned, dict(sorted(stats.items()))


def prepare(years: list[int], cache: Path, repo: Path, data_dir: Path, results_dir: Path) -> None:
    cache.mkdir(parents=True, exist_ok=True)
    prepare_history(repo)
    with ThreadPoolExecutor(max_workers=min(8, len(years))) as pool:
        archives = list(pool.map(lambda year: archive_path(cache, year), years))

    data_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    snapshots = []
    with tempfile.TemporaryDirectory(prefix="graph-import-", dir=data_dir) as temp:
        staging = Path(temp)
        first_nodes, first_edges, first_info = load_snapshot(archives[0], years[0])
        with (staging / "identity_events.csv").open("w", encoding="utf-8", newline="") as handle:
            events = csv.writer(handle, lineterminator="\n")
            events.writerow(EVENT_COLUMNS)
            identity = IdentityTracker(years[0], events)
            baseline, first_stats = identity.apply(years[0], first_nodes, [])
            snapshots.append({**first_info, "identity_events": first_stats})
            print(f"{years[0]}: {len(baseline):,} assertions, {len(first_edges):,} binary edges (baseline)", flush=True)
            with pq.ParquetWriter(staging / "nodes.parquet", baseline.schema, compression="zstd") as node_file, \
                    pq.ParquetWriter(staging / "edges.parquet", first_edges.schema, compression="zstd") as edge_file:
                node_file.write_table(baseline, row_group_size=len(baseline))
                edge_file.write_table(first_edges, row_group_size=len(first_edges))
                for year, archive in zip(years[1:], archives[1:]):
                    nodes, edges, info = load_snapshot(archive, year)
                    evidence = raw_renames(repo, year)
                    aligned, stats = identity.apply(year, nodes, evidence)
                    node_file.write_table(aligned, row_group_size=len(aligned))
                    edge_file.write_table(edges, row_group_size=len(edges))
                    snapshots.append({**info, "rename_commit_subject_candidates": len(evidence), "identity_events": stats})
                    print(f"{year}: {len(aligned):,} assertions, {len(edges):,} binary edges; {stats}", flush=True)

        for name in ("nodes.parquet", "edges.parquet"):
            metadata = pq.ParquetFile(staging / name).metadata
            if metadata.num_row_groups != len(years):
                raise ValueError(f"{name} does not have one row group for each year")
        provenance = {
            "source": CATALOG, "upstream": UPSTREAM, "publisher_snapshot_pin_source": PUBLISHER_PINS,
            "upstream_license": "CC0", "years": years, "edge_direction": "prerequisite -> theorem using it",
            "edge_semantics": "binary direct proof dependency from that year's published snapshot",
            "node_index": "dense zero-based annual index from the archive; not a cross-year key",
            "theorem_id": "chronological stable integer for all assertion kinds; use kind=theorem for eligibility",
            "contributed": "archive contribution annotation in UTC Unix seconds; -1 missing; distinct from first_year",
            "left_censoring": f"first observed in the first available snapshot of this run, {years[0]}",
            "identity_method": "Retain active names, reuse a historical name's last unoccupied identity on reappearance, and map one-to-one renames supported by upstream first-parent commit subjects and exact kind and assertion text at both endpoints.",
            "identity_limitations": "Annual snapshots lack essential and distinct-variable constraints in statement text. Text equality is never used alone for a rename. Ambiguous renames, transformations, chains and undocumented renames can remain unresolved. Same-name semantic reuse may be labeled as a statement or kind change. Intra-year appearances between endpoints are unobserved.",
            "snapshots": snapshots,
        }
        (staging / "provenance.json").write_text(json.dumps(provenance, indent=2, ensure_ascii=False) + "\n",
                                                 encoding="utf-8")
        for name in ("nodes.parquet", "edges.parquet", "provenance.json"):
            (staging / name).replace(data_dir / name)
        (staging / "identity_events.csv").replace(results_dir / "identity_events.csv")


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=root / "data" / "raw")
    parser.add_argument("--git-repo", type=Path, help="Optional local mirror used to verify documented label changes")
    parser.add_argument("--output", type=Path, help="Output root (defaults to the project root, or pilot/ for --pilot)")
    parser.add_argument("--pilot", action="store_true", help="Run only 2023–2025 using a distinct first snapshot")
    args = parser.parse_args()
    years = list(range(2023 if args.pilot else 2015, 2026))
    output = args.output or (root / "pilot" if args.pilot else root)
    prepare(years, args.cache, args.git_repo or args.cache / "metamath.git", output / "data", output / "results")


if __name__ == "__main__":
    main()
