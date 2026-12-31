"""Replay all main-table rows, sharing the exact implementation used by run.py."""
import argparse
from tempfile import TemporaryDirectory
from pathlib import Path

import _env
from src.replay import PAPER, WORKERS, replay
from src.report import aggregate, read_draws
from run_baseline_row import NAMES, export_row


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--workers',type=int,default=WORKERS)
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--summarize-only',action='store_true')
    args=ap.parse_args()
    if args.smoke:
        with TemporaryDirectory() as tmp:
            replay(Path(tmp),args.workers,draws=2,suites=('main','controls'))
        return
    if not args.summarize_only:
        replay(PAPER/'draws',args.workers,suites=('main','controls'))
    cells=read_draws(main_only=True)
    aggregate(cells,main_only=True)
    for key in NAMES:
        export_row(key,cells,PAPER/'rows'/key)


if __name__=='__main__':
    main()
