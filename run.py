"""Offline replay of the CLEAR paper experiments."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

from src.replay import AUDIT_SEED, DRAWS, PAPER, SUITES, WORKERS, replay


def main(argv=None):
    parser = argparse.ArgumentParser(description=f"{__doc__} Audit seed {AUDIT_SEED}.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("rebuild", help="Rebuild reviewed JSONL files from the recorded responses.")
    smoke = commands.add_parser("smoke", help="Run two draws per job in a temporary directory.")
    full = commands.add_parser("replay", help=f"Run {DRAWS} draws per job. Full runs also refresh CSVs.")
    summary = commands.add_parser("summarize", help="Refresh tables and diagnostics from saved draws.")
    commands.add_parser("time", help="Time the P0 replay against stored actions on Windows.")
    commands.add_parser("render", help="Build the paper figures and tables in the results directory.")
    for command in (smoke, full):
        command.add_argument("--workers", type=int, default=WORKERS, help=f"Worker processes (default {WORKERS}).")
        command.add_argument("--suites", nargs="+", choices=SUITES, default=SUITES)
    for command in (full, summary):
        command.add_argument("--md", type=Path, help="Also write the results Markdown.")
    args = parser.parse_args(argv)

    if args.command == "rebuild":
        from src.answers import rebuild
        return rebuild()
    if args.command == "time":
        from scripts.diagnostics import timing
        return timing()
    if args.command == "render":
        from scripts.render import render
        return render()
    if args.command == "smoke":
        with TemporaryDirectory() as folder:
            return replay(Path(folder), args.workers, draws=2, suites=args.suites)
    if args.command == "replay":
        partial = set(args.suites) != set(SUITES)
        if partial and args.md:
            parser.error("For a partial run, use summarize --md after all four suites are ready.")
        replay(PAPER / "draws", args.workers, suites=args.suites)
        if partial:
            print("Saved the selected draws. Run summarize after completing all suites.")
            return
    from src.report import read_draws, summarize
    from scripts.diagnostics import diagnostics
    data = read_draws()
    summarize(args.md, data)
    diagnostics(data)


if __name__ == "__main__":
    main()
