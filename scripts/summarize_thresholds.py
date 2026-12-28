"""Aggregate the six fixed replay settings, including costs at the observed task mix."""
import argparse
import csv

import numpy as np
from pathlib import Path

import _env
from diagnostics import significance
from rebuild_crc import OUT
from report import csv_string
from src.scoring import TASKS
from tools.cache import save

SCENARIOS = [("original", "P0"), ("original", "P1"), ("original", "P2"),
             ("numeric", "P0"), ("extended", "P0"), ("original", "SwapS1_P0")]


def aggregate(root, draws):
    summary, contrasts = [], []
    for proto, tag in SCENARIOS:
        folder = root/proto/f"thresholds_{tag}_{draws}"
        with (folder/"summary.csv").open(encoding="utf-8") as f:
            means = {r["method"]: r for r in csv.DictReader(f) if r["task"] == "Mean"}
        with (folder/"draws.csv").open(encoding="utf-8") as f:
            data = {(r["method"], r["task"], int(r["draw"])): (float(r["saved"]), float(r["usd"]))
                    for r in csv.DictReader(f)}
        tasks = [t for t in TASKS if tag != "P2" or t != "FinanceBench"]
        weights = [TASKS[t][0] for t in tasks]
        mix, other = {}, {}
        for method, row in means.items():
            values = np.array([[data[method, t, i] for i in range(draws)] for t in tasks])
            mix[method] = np.average(values, axis=0, weights=weights)
            other[method] = values[[t != "AGNews" for t in tasks]].mean(0)
            saved, cost = mix[method].mean(0)
            assert np.isclose(saved, float(row["micro_saved"]))
            summary.append(dict(protocol=proto, prompt_pair=tag, **row, n=sum(weights),
                                micro_usd=cost, batch_usd=cost*sum(weights)/1000,
                                batch_released=saved*sum(weights)/100))
        ref = "CLEAR-Rank"
        others = [m for m in means if m != ref]
        for name, results in [("by_item", mix), ("macro_without_AGNews", other)]:
            for k, field in enumerate(("saved", "usd")):
                diff = np.column_stack([(results[m]-results[ref])[:, k] for m in others])
                for method, stat in zip(others, significance(diff/100, 10000)):
                    contrasts.append(dict(protocol=proto, prompt_pair=tag, weighting=name,
                                          method=method, ref=ref, metric=field, **stat))
    save(root/"comparisons.csv", csv_string(summary))
    save(root/"weighted.csv", csv_string(contrasts))
    print(len(summary), "means and", len(contrasts), "paired comparisons")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    parser.add_argument("--draws", type=int, default=200)
    args = parser.parse_args()
    aggregate(args.root, args.draws)
