"""Offline experiments for CLEAR."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("rebuild", help="Rebuild reviewed JSONL files from the recorded responses.")
    smoke = commands.add_parser("smoke", help="Run two draws per job in a temporary directory.")
    full = commands.add_parser(
        "replay", help="Run all 500 draws per job and refresh the CSV tables."
    )
    summary = commands.add_parser("summarize", help="Refresh the tables from saved draws.")
    for command in (smoke, full):
        command.add_argument("--workers", type=int, default=6, help="Worker processes (default 6).")
        command.add_argument("--suites", nargs="+", choices=["main", "controls", "sensitivity", "grading"])
    for command in (full, summary):
        command.add_argument("--md", type=Path, help="Also write the paper's results Markdown.")
    args = parser.parse_args()

    if args.command == "rebuild":
        from src.answers import rebuild

        rebuild()
        return

    from src.replay import PAPER, replay

    if args.command == "smoke":
        with TemporaryDirectory() as folder:
            replay(Path(folder), args.workers, draws=2, **({"suites":args.suites} if args.suites else {}))
        return
    if args.command == "replay":
        if args.suites:
            replay(PAPER / "draws", args.workers, suites=args.suites)
            return
        replay(PAPER / "draws", args.workers)
    from src.report import summarize

    summarize(args.md)


if __name__ == "__main__":
    main()
