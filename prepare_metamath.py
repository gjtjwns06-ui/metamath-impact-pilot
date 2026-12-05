"""Build the small Metamath event graph from a pinned set.mm Git history."""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import os
import re
import subprocess
import time
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen


UPSTREAM = "https://github.com/metamath/set.mm"
END = "a5c3929d02dcd7c8fa2ec7541ec8de7b3835e38c"
BASELINE_AS_OF = date(2024, 8, 31)
OBSERVATION_END = date(2025, 2, 28)
TRAIN_CUTOFFS = ["2024-09-30", "2024-10-30", "2024-11-29"]
TEST_CUTOFFS = ["2024-12-29", "2025-01-28"]
HORIZON_DAYS = 30
BASELINE_HIGH_DEGREE = 600
BASELINE_HASH_SAMPLE = 1_200

COMMENT = re.compile(rb"\$\(.*?\$\)", re.DOTALL)
PART_HEADER = re.compile(rb"\$\([\r\n]+#{20,}[\t ]*\r?\n\s*([^\r\n]+)")
PROVABLE = re.compile(rb"(?m)^[\t ]*([A-Za-z0-9_.-]+)[\t ]+\$p(?=\s)")
PROVABLE_TOKEN = re.compile(rb"\$p(?=\s)")
ADDED_PROVABLE = re.compile(rb"^\+[\t ]*([A-Za-z0-9_.-]+)[\t ]+\$p(?=\s)")
SCOPE_EVENT = re.compile(rb"\$[{}fedX](?=\s)")
HUNK_HEADER = re.compile(rb"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
BASELINE_HASH_PREFIX = b"metamath-impact-pilot-v1:"


@dataclass(frozen=True)
class Theorem:
    label: str
    field: str
    proof_labels: tuple[str, ...]
    signature: str
    complete: bool


def git(repo: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(repo), *args])


def snapshot(repo: Path, commit: str) -> bytes:
    return git(repo, "show", f"{commit}:set.mm")


def download(path: Path, url: str) -> Path:
    if path.is_file():
        return path
    for attempt in range(4):
        try:
            request = Request(url, headers={"User-Agent": "Metamath-Impact-Research-Pilot"})
            with urlopen(request, timeout=45) as response:
                content = response.read()
            partial = path.with_suffix(path.suffix + ".partial")
            partial.write_bytes(content)
            partial.replace(path)
            return path
        except (URLError, TimeoutError):
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)
    raise AssertionError("Download retries exhausted")


def populate_cache(repo: Path, baseline: str, end: str, cache: Path) -> None:
    cache.mkdir(parents=True, exist_ok=True)
    commits = git(repo, "rev-list", "--first-parent", "--reverse", f"{baseline}..{end}", "--", "set.mm").decode("ascii").splitlines()
    with ThreadPoolExecutor(max_workers=24) as pool:
        snapshot_tasks = [pool.submit(download, cache / f"{commit}.mm", f"https://raw.githubusercontent.com/metamath/set.mm/{commit}/set.mm")
                          for commit in (baseline, end)]
        for index, _ in enumerate(pool.map(lambda commit: download(cache / f"{commit}.diff",
                                                                   f"{UPSTREAM}/commit/{commit}.diff"), commits), start=1):
            if index % 50 == 0:
                print(f"Cached {index}/{len(commits)} first-parent diffs", flush=True)
        for task in snapshot_tasks:
            task.result()


def preserve_part(match: re.Match[bytes]) -> bytes:
    header = PART_HEADER.match(match[0])
    if header:
        return b"\n$X " + header[1].strip() + b"\n"
    return b"\n" if b"\n" in match[0] else b" "


def decode_proof(proof: list[bytes], mandatory_count: int) -> tuple[tuple[str, ...], bool]:
    if not proof:
        raise ValueError("Missing proof")
    if proof[0] != b"(":
        return tuple(sorted({label.decode("ascii") for label in proof if label != b"?"})), b"?" not in proof

    end_of_dictionary = proof.index(b")")
    dictionary = proof[1:end_of_dictionary]
    selected = set()
    complete = True
    continuation = 0
    saved = 0
    for code in itertools.chain.from_iterable(proof[end_of_dictionary + 1:]):
        if 65 <= code <= 84:
            index = 20 * continuation + code - 64
            continuation = 0
            if mandatory_count < index <= mandatory_count + len(dictionary):
                selected.add(dictionary[index - mandatory_count - 1])
            if index > mandatory_count + len(dictionary) + saved:
                raise ValueError("Compressed proof referenced an unassigned index")
        elif 85 <= code <= 89:
            continuation = 5 * continuation + code - 84
        elif code == 90 and not continuation:  # Z saves a previously evaluated step.
            saved += 1
        elif code == 63 and not continuation:
            complete = False
        else:
            raise ValueError(f"Invalid compressed-proof code {chr(code)!r}")
    if continuation:
        raise ValueError("Unterminated compressed-proof index")
    return tuple(sorted(label.decode("ascii") for label in selected)), complete


def theorem_positions(clean: bytes, target_labels: set[str] | None) -> list[tuple[int, str]]:
    if target_labels is None or len(target_labels) > 16:
        matches = [(match.end(), match[1].decode("ascii")) for match in PROVABLE.finditer(clean)]
        if target_labels is None:
            if len(matches) != sum(1 for _ in PROVABLE_TOKEN.finditer(clean)):
                raise ValueError("Layout changed: a $p declaration did not match its label line")
            return matches
        return [(position, label) for position, label in matches if label in target_labels]

    matches = []
    for label in target_labels:
        name = label.encode("ascii")
        needle = b" " + name + b" $p"
        index = clean.find(needle)
        if index >= 0 and clean[index + len(needle):index + len(needle) + 1].isspace():
            matches.append((index + len(needle), label))
            continue
        match = re.search(rb"(?m)^[\t ]*" + re.escape(name) + rb"[\t ]+\$p(?=\s)", clean)
        if match:
            matches.append((match.end(), label))
    return sorted(matches)


def scan_snapshot(raw: bytes, target_labels: set[str] | None = None) -> dict[str, Theorem]:
    clean = COMMENT.sub(preserve_part, raw)
    positions = theorem_positions(clean, target_labels)
    events = iter(SCOPE_EVENT.finditer(clean))
    next_event = next(events, None)
    field = "Other / preamble"
    scopes: list[tuple[set[bytes], list[tuple[bytes, ...]], list[tuple[bytes, ...]]]] = [(set(), [], [])]
    result = {}
    for proof_offset, label in positions:
        while next_event is not None and next_event.start() < proof_offset:
            event = next_event[0]
            if event == b"${":
                scopes.append((set(), [], []))
            elif event == b"$}":
                scopes.pop()
            elif event == b"$X":
                line_end = clean.index(b"\n", next_event.end())
                field = clean[next_event.end():line_end].strip().decode("utf-8")
            else:
                statement_end = clean.index(b"$.", next_event.end())
                symbols = tuple(clean[next_event.end():statement_end].split())
                if event == b"$f":
                    if len(symbols) != 2:
                        raise ValueError(f"Invalid $f statement {symbols!r}")
                    scopes[-1][0].add(symbols[1])
                elif event == b"$e":
                    scopes[-1][1].append(symbols)
                else:
                    scopes[-1][2].append(symbols)
            next_event = next(events, None)

        assertion_end = clean.index(b"$=", proof_offset)
        proof_end = clean.index(b"$.", assertion_end + 2)
        assertion = tuple(clean[proof_offset:assertion_end].split())
        if assertion[0] != b"|-":
            continue
        essential = list(itertools.chain.from_iterable(scope[1] for scope in scopes))
        occurs = set(itertools.chain(assertion, itertools.chain.from_iterable(essential)))
        variables = occurs.intersection(set().union(*(scope[0] for scope in scopes)))
        disjoint = set()
        for scope in scopes:
            for restriction in scope[2]:
                disjoint.update(itertools.combinations(sorted(variables.intersection(restriction)), 2))
        signature = hashlib.sha256(repr((assertion, essential, sorted(disjoint))).encode("ascii")).hexdigest()
        proof = clean[assertion_end + 2:proof_end].split()
        try:
            labels, complete = decode_proof(proof, len(essential) + len(variables))
        except ValueError as exc:
            raise ValueError(f"Cannot decode {label}") from exc
        result[label] = Theorem(label, field, labels, signature, complete)
    return result


def changed_label_groups(repo: Path, baseline: str, end: str):
    command = [
        "git", "-C", str(repo), "log", "--first-parent", "--reverse", "--format=@%H %ct",
        "--diff-merges=first-parent", "--patch", "--unified=0", "--no-renames", "--no-ext-diff",
        "--no-textconv", f"{baseline}..{end}", "--", "set.mm",
    ]
    with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
        assert process.stdout is not None
        commit = None
        observed = None
        labels = set()
        for line in process.stdout:
            if line.startswith(b"@") and not line.startswith(b"@@"):
                if commit is not None:
                    yield commit, observed, labels
                commit, timestamp = line[1:].decode("ascii").split()
                observed = datetime.fromtimestamp(int(timestamp), timezone.utc).date()
                labels = set()
            elif line.startswith(b"+"):
                match = ADDED_PROVABLE.match(line)
                if match:
                    labels.add(match[1].decode("ascii"))
        if commit is not None:
            yield commit, observed, labels
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, command)


def extract_group(job: tuple[Path, str, date, set[str]]) -> tuple[str, date, dict[str, Theorem]]:
    repo, commit, observed, labels = job
    return commit, observed, scan_snapshot(snapshot(repo, commit), labels)


def blob_hash(source: bytes) -> str:
    digest = hashlib.sha1(b"blob " + str(len(source)).encode("ascii") + b"\x00")
    digest.update(source)
    return digest.hexdigest()


def apply_set_mm_patch(lines: list[bytes], patch: bytes) -> set[str]:
    hunks = []
    labels = set()
    started = False
    for line in patch.splitlines(keepends=True):
        if line.startswith(b"diff --git "):
            if started:
                break
            started = line.rstrip() == b"diff --git a/set.mm b/set.mm"
        elif started:
            header = HUNK_HEADER.match(line)
            if header:
                old_start = int(header[1])
                old_count = int(header[2] or b"1")
                new_count = int(header[4] or b"1")
                hunks.append((old_start - int(old_count > 0), old_count, new_count, [], []))
            elif hunks:
                _, _, _, old, new = hunks[-1]
                if line.startswith((b" ", b"-")):
                    old.append(line[1:])
                if line.startswith((b" ", b"+")):
                    new.append(line[1:])
                    match = ADDED_PROVABLE.match(line)
                    if match:
                        labels.add(match[1].decode("ascii"))
                if line.startswith(b"\\ No newline"):
                    raise ValueError("set.mm patch has a nonterminated line")
    if not hunks:
        raise ValueError("Changed set.mm has no patch hunks")
    for start, old_count, new_count, old, new in reversed(hunks):
        if len(old) != old_count or len(new) != new_count or lines[start:start + old_count] != old:
            raise ValueError(f"Patch context mismatch at line {start + 1}")
        lines[start:start + old_count] = new
    return labels


def cached_snapshot(cache: Path, commit: str, repo: Path) -> bytes:
    path = download(cache / f"{commit}.mm", f"https://raw.githubusercontent.com/metamath/set.mm/{commit}/set.mm")
    source = path.read_bytes()
    expected = git(repo, "rev-parse", f"{commit}:set.mm").decode("ascii").strip()
    if blob_hash(source) != expected:
        raise ValueError(f"Raw set.mm source disagrees with Git blob {expected} at {commit}")
    return source


def replay_patches(repo: Path, cache: Path, baseline: str, original: bytes, end: str, workers: int,
                   known: set[str], counters: Counter):
    history = git(repo, "log", "--first-parent", "--reverse", "--format=%H %ct", f"{baseline}..{end}", "--", "set.mm")
    lines = original.splitlines(keepends=True)
    seen_candidates = known.copy()
    pending = deque()
    previous_day = BASELINE_AS_OF
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for index, item in enumerate(history.decode("ascii").splitlines(), start=1):
            commit, timestamp = item.split()
            observed = datetime.fromtimestamp(int(timestamp), timezone.utc).date()
            if not previous_day <= observed <= OBSERVATION_END:
                raise ValueError(f"Unexpected first-parent UTC date at {commit}: {observed}")
            previous_day = observed
            counters["set_mm_history_commits"] += 1
            patch = download(cache / f"{commit}.diff", f"{UPSTREAM}/commit/{commit}.diff").read_bytes()
            expected = git(repo, "rev-parse", f"{commit}:set.mm").decode("ascii").strip()
            try:
                candidates = apply_set_mm_patch(lines, patch)
                raw = b"".join(lines)
                if blob_hash(raw) != expected:
                    raise ValueError("Applied GitHub diff disagrees with Git blob")
            except ValueError as exc:
                print(f"Using raw Git blob at {commit}: {exc}", flush=True)
                counters["raw_snapshot_fallbacks"] += 1
                raw = cached_snapshot(cache, commit, repo)
                lines = raw.splitlines(keepends=True)
                candidates = {match[1].decode("ascii") for match in PROVABLE.finditer(raw)}
            fresh = candidates - seen_candidates
            if fresh:
                seen_candidates.update(fresh)
                pending.append((commit, observed, pool.submit(scan_snapshot, raw, fresh)))
            if len(pending) >= 2 * workers:
                old_commit, old_day, old_result = pending.popleft()
                yield old_commit, old_day, old_result.result()
            if index % 50 == 0:
                print(f"Verified {index} set.mm revisions against Git blob IDs", flush=True)
        if blob_hash(b"".join(lines)) != blob_hash(cached_snapshot(cache, end, repo)):
            raise ValueError("Replayed set.mm does not match the pinned endpoint")
        for commit, observed, result in pending:
            yield commit, observed, result.result()


def write_csv(path: Path, header: tuple[str, ...], rows) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def baseline_sample(theorems: dict[str, Theorem]) -> set[str]:
    complete = {label for label, theorem in theorems.items() if theorem.complete}
    degree = Counter(prerequisite for target in complete for prerequisite in theorems[target].proof_labels
                     if prerequisite in complete)
    high = set(sorted(complete, key=lambda label: (-degree[label], label))[:BASELINE_HIGH_DEGREE])
    hash_sorted = sorted(complete - high, key=lambda label: hashlib.sha256(
        BASELINE_HASH_PREFIX + label.encode("ascii")).digest())
    return high | set(hash_sorted[:BASELINE_HASH_SAMPLE])


def choose_baseline(repo: Path, end: str) -> str:
    first_parent = git(repo, "log", "--first-parent", "--format=%H %ct", end).decode("ascii").splitlines()
    for entry in first_parent:
        commit, timestamp = entry.split()
        if datetime.fromtimestamp(int(timestamp), timezone.utc).date() <= BASELINE_AS_OF:
            return commit
    raise ValueError("History does not reach the baseline. Fetch set.mm back to August 2024.")


def prepare(repo: Path, output: Path, workers: int, cache: Path | None = None) -> None:
    baseline = choose_baseline(repo, END)
    baseline_source = cached_snapshot(cache, baseline, repo) if cache is not None else snapshot(repo, baseline)
    original = scan_snapshot(baseline_source)
    retained_baseline = baseline_sample(original)
    signatures = {theorem.signature for theorem in original.values()}
    observed_labels = set(original)
    introductions: dict[str, tuple[Theorem, date, str]] = {}
    counters = Counter()
    print(f"Baseline {baseline}: {len(original)} theorems, {len(retained_baseline)} sampled", flush=True)

    def collect(groups):
        for commit, observed, records in groups:
            for label, theorem in records.items():
                if label in observed_labels:
                    raise ValueError(f"Repeated initial proof: {label}")
                observed_labels.add(label)
                if not theorem.complete:
                    counters["incomplete_first_proofs_excluded"] += 1
                elif theorem.signature in signatures:
                    counters["duplicate_formal_assertions_excluded"] += 1
                else:
                    introductions[label] = (theorem, observed, commit)
                signatures.add(theorem.signature)

    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)
        collect(replay_patches(repo, cache, baseline, baseline_source, END, workers, observed_labels, counters))
        end_snapshot = scan_snapshot(cached_snapshot(cache, END, repo))
    else:
        groups = []
        potential_seen = set(original)
        prior_day = BASELINE_AS_OF
        for commit, observed, labels in changed_label_groups(repo, baseline, END):
            if observed < prior_day or observed > OBSERVATION_END:
                raise ValueError(f"Unexpected first-parent UTC date at {commit}: {observed}")
            prior_day = observed
            counters["set_mm_history_commits"] += 1
            fresh = labels - potential_seen
            if fresh:
                groups.append((repo, commit, observed, fresh))
                potential_seen.update(fresh)
        print(f"Extracting first proofs from {len(groups)} commits", flush=True)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            collect(pool.map(extract_group, groups))
        end_snapshot = scan_snapshot(snapshot(repo, END))
    unobserved_at_end = set(end_snapshot) - observed_labels
    if unobserved_at_end:
        raise ValueError(f"Missed first appearances at the end snapshot: {sorted(unobserved_at_end)[:20]}")

    retained = retained_baseline | introductions.keys()
    theorems = {label: original[label] for label in retained_baseline}
    theorems.update({label: data[0] for label, data in introductions.items()})
    edges = sorted((prerequisite, label) for label, theorem in theorems.items()
                   for prerequisite in theorem.proof_labels if prerequisite in retained)
    for prerequisite, target in edges:
        if prerequisite in introductions and (target not in introductions or
                                                 introductions[prerequisite][1] > introductions[target][1]):
            raise ValueError(f"Future prerequisite found: {prerequisite} -> {target}")

    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "theorems.csv", ("theorem", "introduced_at", "field"),
              ((label, introductions[label][1].isoformat() if label in introductions else "", theorems[label].field)
               for label in sorted(retained)))
    write_csv(output / "edges.csv", ("prerequisite", "theorem"), edges)
    write_csv(output / "introductions.csv", ("theorem", "introduced_at", "commit"),
              ((label, observed.isoformat(), commit) for label, (_, observed, commit) in sorted(introductions.items())))
    config = {
        "source": UPSTREAM,
        "baseline_commit": baseline,
        "baseline_as_of": BASELINE_AS_OF.isoformat(),
        "end_commit": END,
        "observation_end": OBSERVATION_END.isoformat(),
        "extraction_mode": "first-parent replay verified against Git blob IDs" if cache is not None else "local Git objects",
        "horizon_days": HORIZON_DAYS,
        "train_cutoffs": TRAIN_CUTOFFS,
        "test_cutoffs": TEST_CUTOFFS,
        "sampling": {"highest_baseline_degree": BASELINE_HIGH_DEGREE, "other_baseline_hash_sample": BASELINE_HASH_SAMPLE},
        "coverage": {"full_baseline_theorems": len(original), "retained_baseline_theorems": len(retained_baseline),
                     "first_registration_theorems": len(introductions), "retained_theorems": len(retained),
                     "retained_edges": len(edges), **dict(sorted(counters.items()))},
    }
    (output / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(config, ensure_ascii=False, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True, help="Upstream set.mm Git repository or bare clone")
    parser.add_argument("--output", type=Path, default=Path("data"))
    parser.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
    parser.add_argument("--cache", type=Path, help="Optional cache of GitHub first-parent patches")
    parser.add_argument("--download-only", action="store_true", help="Only populate the specified patch cache")
    args = parser.parse_args()
    if args.download_only:
        if args.cache is None:
            parser.error("--download-only requires --cache")
        populate_cache(args.repo.resolve(), choose_baseline(args.repo.resolve(), END), END, args.cache.resolve())
        return
    prepare(args.repo.resolve(), args.output.resolve(), args.workers, args.cache.resolve() if args.cache else None)


if __name__ == "__main__":
    main()
