"""Matched scan and prompt sensitivity for the frozen CLEAR-Rank rule, CPU only."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path

import _env
import numpy as np
from diagnostics import significance
from replay_recovery import CODE, ROOT, hide, reference
from report import csv_string
from src.baselines import monotone
from src.core import CAPS, budget, membership
from src.recovery import Router
from src.scoring import TASKS
from suites import audits
from tools.cache import load, save

OUT = CODE / "results/crc_recovery"


def control(x):
    # Keep the all-review policy alone. Both scans, keys, masks and budgets stay fixed.
    return Router(x, "Ranked scan")


def task_check(task, draws, root=ROOT, out=OUT):
    N, n = TASKS[task]
    b = budget(n)
    data = root / "data/cascades"
    meta = json.loads((data/"pricing_and_meta.json").read_text(encoding="utf-8"))
    rates = meta["prices_per_million"]["terra"]
    rows = []
    for prompt in ("P0", "P1"):
        x = load(data, task, prompt=prompt)
        tok = x.tok[:, -1].sum(1)
        if prompt == "P0":
            with (out/"draws.csv").open(encoding="utf-8") as f:
                prior = [r for r in csv.DictReader(f) if r["task"] == task and r["method"] == "CLEAR-Rank"]
            usage = x.tok[:, -1] + np.array(meta["sampling"][task+"/terra"])
            price = usage @ np.array([rates["in"], rates["out"]])/1000
        ranked, late = Router(x, "CLEAR-Rank"), Router(x, "Late scan lazy")
        if prompt == "P0":
            matched = control(x)
        for j, S in enumerate(audits(N, n, "C", draws)):
            decisions = {"CLEAR-Rank": ranked.run(S, b), "Late scan": late.run(S, b)}
            assert np.array_equal(decisions["Late scan"].action, monotone("Late scan", x, S).action)
            if prompt == "P0":
                r = decisions["CLEAR-Rank"]
                assert int(prior[j]["draw"]) == j
                assert np.isclose(100*(r.action > 0).mean(), float(prior[j]["saved"]))
                assert np.isclose(price[r.called].sum()/N, float(prior[j]["usd_1k"]))
                decisions["Ranked scan"] = matched.run(S, b)
                check, factory = matched, control
            else:
                check, factory = ranked, lambda batch: Router(batch, "CLEAR-Rank")
            target = decisions["Ranked scan" if prompt == "P0" else "CLEAR-Rank"]
            reference(check, S, b, target)
            audit = membership(N, S)
            plan = factory(hide(x, audit, audit)).run(S, b).called
            actual = factory(hide(x, audit, plan)).run(S, b)
            assert np.array_equal(plan, target.called) and np.array_equal(actual.called, plan)
            assert np.array_equal(actual.action, target.action)
            for name, d in decisions.items():
                risk = x.loss[np.arange(N), d.action].sum(0)/(N-n)
                rows.append(dict(task=task, prompt=prompt, draw=j, method=name,
                                 saved=100*(d.action > 0).mean(), tok=100*tok[~d.called].sum()/tok.sum(),
                                 usd_1k=price[d.called].sum()/N if prompt == "P0" else "",
                                 E=100*risk[0], A=100*risk[1], B=100*risk[2],
                                 over=100*int((risk > np.array(CAPS)+1e-12).any())))
        print(task, prompt, draws, "matched", flush=True)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, default=200)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=5) as pool:
        jobs = [pool.submit(task_check, t, args.draws, args.root, args.out) for t in TASKS]
        rows = [r for job in jobs for r in job.result()]
    summary, paired = [], []
    for prompt, other in (("P0", "Ranked scan"), ("P1", "Late scan")):
        series = {}
        for name in ("CLEAR-Rank", other):
            scores = []
            for task in TASKS:
                sub = [r for r in rows if (r["task"], r["prompt"], r["method"]) == (task, prompt, name)]
                scores.append([r["saved"] for r in sub])
                summary.append(dict(task=task, prompt=prompt, method=name,
                                    **{k: np.mean([r[k] for r in sub]) for k in
                                       ("saved", "tok", "E", "A", "B", "over", "usd_1k") if sub[0][k] != ""}))
            series[name] = np.mean(scores, axis=0)
            group = summary[-len(TASKS):]
            summary.append(dict(task="Mean", prompt=prompt, method=name,
                                **{k: np.mean([r[k] for r in group]) for k in list(group[0])[3:]}))
        paired.append((series["CLEAR-Rank"]-series[other])/100)
    print(csv_string(summary))
    if args.draws == 200:
        stats = significance(np.column_stack(paired), 10000)
        comparisons = [dict(prompt=p, baseline=m, **s) for (p,m),s in
                       zip([("P0","Ranked scan"), ("P1","Late scan")], stats)]
        print(csv_string(comparisons))
        save(args.out/"controls.csv", csv_string(summary))
        save(args.out/"control_draws.csv", csv_string(rows))
        save(args.out/"control_intervals.csv", csv_string(comparisons))
