"""Write the ranked comparison, risk and sensitivity rows from the CPU replays."""
import csv
import json
from pathlib import Path

import _env
import numpy as np
from rebuild_crc import OUT
from src.recovery import PAPER
from src.scoring import TASKS
from tools.cache import save


def read(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write(name, rows):
    path = Path(__file__).resolve().parents[2]/"paper/tables"/(name+".tex")
    lines = [r if isinstance(r, str) else " & ".join(r)+r" \\"+"\n" for r in rows[:-1]]
    save(path, "".join(lines)+" & ".join(rows[-1])+"%\n")
    print(path)


run = OUT/"original/paper_P0_200"
summary = {(r["method"], r["task"]): r for r in read(run/"summary.csv")}
scenarios = {(r["protocol"], r["prompt_pair"], r["method"]): r for r in read(OUT/"comparisons.csv")}
for task in TASKS:
    main = json.loads((OUT/f"paper_full/runs/main__{task}__Primary.json").read_text(encoding="utf-8"))
    for method in PAPER:
        actual = main["C"]["methods"][method]
        alt = summary[method, task]
        np.testing.assert_allclose([100*actual["saved"], 100*(1-actual["skip"]), 100*actual["tok"],
                                    *[100*x for x in actual["risk"]], 100*actual["exceed"]],
                                   [float(alt[k]) for k in ("saved", "calls", "tok", "E", "A", "B", "over")])


def value(row, key):
    return f"{float(row[key]):.2f}"


rows = []
for m, label in [("Late scan lazy", "Late scan"), ("Ranked scan", "Ranked scan"),
                 ("Balance scan", "Balance scan"), ("CLEAR-Rank", r"\rankmethod{}"),
                 ("Rank-Balance", r"\textbf{\balmethod{}}"), ("Gate-Balance", "Gate-Balance")]:
    if m == "CLEAR-Rank":
        rows.append("\\midrule\n")
    avg = summary[m, "Mean"]
    rows.append([label, *[value(summary[m, t], "saved") for t in (*TASKS, "Mean")],
                 "/".join(value(avg, k) for k in "EAB"), f"{float(avg['over']):.1f}",
                 *[value(avg, k) for k in ("calls", "tok", "usd")]])
write("rank_rows", rows)

rows = []
for t in (*TASKS, "Mean"):
    if t == "Mean":
        rows.append("\\midrule\n")
    avg = summary["Rank-Balance", t]
    rows.append([t.replace("AGNews", "AG News"), *[value(avg, k) for k in "EAB"],
                 f"{float(avg['over']):.1f}", value(avg, "release_error")])
write("rank_risk", rows)

rows = []
for proto, tag, label in [("original", "P0", "P0"), ("original", "P1", "P1"),
                          ("original", "P2", "P2 (four tasks)"), ("numeric", "P0", "Numeric"),
                          ("extended", "P0", "Extended"), ("original", "SwapS1_P0", "Swap S1")]:
    rows.append([label, *[value(scenarios[proto, tag, m], k)
                          for m in ("CLEAR-Rank", "Rank-Balance", "Gate-Balance") for k in ("saved", "usd")]])
write("rank_sensitivity", rows)
