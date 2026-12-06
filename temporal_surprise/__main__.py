"""Command-line interface for reference-graph surprise forecasting."""
import argparse
from pathlib import Path

from .adapters import prepare_metamath_pilot, prepare_snap_hep
from .io import BudgetExceeded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    metamath = commands.add_parser("prepare-metamath", help="convert the dated proof pilot")
    metamath.add_argument("--source", type=Path, required=True)
    metamath.add_argument("--output", type=Path, required=True)
    metamath.add_argument("--period-days", type=int, default=5)
    hep = commands.add_parser("prepare-snap-hep", help="convert a local SNAP HEP edge file")
    hep.add_argument("--edges", type=Path, required=True)
    hep.add_argument("--name", required=True)
    hep.add_argument("--output", type=Path, required=True)
    hep.add_argument("--prefix-nodes", type=int, default=5000)
    train = commands.add_parser("run", help="fit, evaluate and resume settings")
    train.add_argument("--config", type=Path, required=True)
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--device", default="cpu")
    train.add_argument("--threads", type=int, default=4)
    train.add_argument("--budget-minutes", type=float, default=60)
    train.add_argument("--base-only", action="store_true")
    report = commands.add_parser("report", help="rebuild tables from a completed or partial run")
    report.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "prepare-metamath":
            print(prepare_metamath_pilot(args.source, args.output, args.period_days))
        elif args.command == "prepare-snap-hep":
            print(prepare_snap_hep(args.edges, args.output, args.name, args.prefix_nodes))
        elif args.command == "report":
            from filelock import FileLock
            from .report import generate

            with FileLock(args.output / ".run.lock", timeout=0):
                count = generate(args.output)
            print(f"{count} model rows regenerated")
        else:
            from .runner import run

            run(args.config, args.output.resolve(), args.device, args.threads, args.budget_minutes, args.base_only)
    except BudgetExceeded as exc:
        parser.exit(124, f"{exc}\n")


if __name__ == "__main__":
    main()
