"""Compute analytic tables or export the completed audits as CSV and LaTeX."""
import argparse
from pathlib import Path

import _env
from src.baselines import power
from src.core import budget
from src.scoring import TASKS
from report import Report, csv_string
from tools.cache import save


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--power", action="store_true")
    p.add_argument("--runs", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--data-dir", type=Path)
    p.add_argument("--human", type=Path)
    p.add_argument("--latency", type=Path)
    p.add_argument("--bootstrap", type=int, default=10_000)
    args = p.parse_args()
    if args.power:
        folder = args.out or Path("results")
        rows = [dict(Task=t, **power(N, n, tracks)) for tracks in (117, 16)
                for t, (N, n) in TASKS.items()]
        budgets = []
        for task, (N, n) in TASKS.items():
            for size in ([n, 15] if task == "FinanceBench" else [n]):
                b = budget(size)
                budgets.append(dict(Task=task, N=N, n=size, b=b.tolist(),
                                    effective_pct=(100*b/(size+1)).round(2).tolist()))
        for name, data in (("power", rows), ("budgets", budgets)):
            table = csv_string(data)
            save(folder/(name+".csv"), table)
            print(table)
    if args.runs:
        report = Report(args.runs, args.bootstrap)
        if args.data_dir:
            report.data = args.data_dir
        report.export(args.out or args.runs/"results", args.human, args.latency)
    elif not args.power:
        p.error("Supply --runs or --power")


if __name__ == "__main__":
    main()
