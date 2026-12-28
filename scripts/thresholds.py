"""Fixed-threshold comparisons using the same cached predictions and audit draws."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import _env
import numpy as np
from diagnostics import significance
from rebuild_crc import OUT
from replay_recovery import hide, reference
from report import csv_string
from src.core import CAPS, Grid, Window, budget, membership
from src.recovery import METHODS, PAPER, SCREEN, Router
from src.scoring import TASKS
from suites import audits
from tools.cache import load, save


def evaluate(job):
    folder, task, pair, prompt, draws, names, checks = job
    x = load(folder, task, pair, prompt)
    n = TASKS[task][1]
    b = budget(n)
    meta = json.loads((folder/("pricing_and_meta.json" if prompt == "P0" else
                               f"meta_{prompt}.json")).read_text(encoding="utf-8"))
    role = "terra" if pair == "Primary" else "swap"
    price = meta["prices_per_million"][role]
    main = x.tok[:, -1].sum(1)
    total = x.tok[:, -1] + np.array(meta["sampling"][task+"/"+role])
    usd = total @ np.array([price["in"], price["out"]])/1000
    routers = {name: Router(x, name) for name in names}
    orig = Grid(x)
    rows = []
    for draw, S in enumerate(audits(x.N, n, "C", draws)):
        audit = membership(x.N, S)
        decisions = {name: router.run(S, b) for name, router in routers.items()}
        decisions["CLEAR"] = Window(orig, S).pass2()
        for name, y in decisions.items():
            a = y.action
            assert y.called[S].all() and not a[S].any()
            assert not ((a == 3) & ~y.called).any()
            if y.p1 is not None:
                assert not ((y.p1 != 0) & (a != y.p1)).any()
            if name in checks:
                plan = Router(hide(x, audit, audit), name).run(S, b).called
                blind = Router(hide(x, audit, plan), name).run(S, b)
                assert np.array_equal(plan, y.called) and np.array_equal(plan, blind.called)
                assert np.array_equal(a, blind.action)
                if name != "Late scan lazy":
                    reference(routers[name], S, b, y)
            risk = x.loss[np.arange(x.N), a].sum(0)/(x.N-n)
            rows.append(dict(task=task, draw=draw, method=name, saved=100*(a>0).mean(),
                             local=100*((a==1)|(a==2)).mean(), calls=100*y.called.mean(),
                             tok=100*main[~y.called].sum()/main.sum(),
                             usd=usd[y.called].sum()/x.N,
                             E=100*risk[0], A=100*risk[1], B=100*risk[2],
                             over=100*int((risk>np.array(CAPS)+1e-12).any())))
    print(task, pair, prompt, draws, "done. Masked checks", checks, "queries/method", (x.N-n)*draws, flush=True)
    return rows


def summarize(rows, dest):
    fields = ("saved","local","calls","tok","usd","E","A","B","over")
    names = list(dict.fromkeys(z["method"] for z in rows))
    tasks = list(dict.fromkeys(z["task"] for z in rows))
    results, series = [], {}
    for m in names:
        values = []
        for t in tasks:
            N,n = TASKS[t]
            group = [z for z in rows if z["task"]==t and z["method"]==m]
            val = np.array([[z[k] for k in fields] for z in group])
            values.append(val)
            avg = dict(zip(fields, val.mean(0)))
            avg["release_error"] = 100*avg["E"]*(N-n)/(avg["saved"]*N) if avg["saved"] else None
            results.append(dict(method=m,task=t,**avg))
        series[m] = np.stack(values)
        macro = {f:np.mean([z[f] for z in results[-len(tasks):]]) for f in fields+("release_error",)
                 if all(z[f] is not None for z in results[-len(tasks):])}
        macro["micro_saved"] = np.average(series[m][:,:,0].mean(1),weights=[TASKS[t][0] for t in tasks])
        results.append(dict(method=m,task="Mean",**macro))
        print(m, {k:round(float(v),3) for k,v in macro.items()},flush=True)
    paired = []
    for ref in ("CLEAR-Rank", "Late scan lazy", "Ranked scan", "Balance scan"):
        if ref not in names:
            continue
        others = [m for m in names if m!=ref]
        for field in ("saved","usd","over","tok"):
            diffs = np.column_stack([(series[m]-series[ref]).mean(0)[:,fields.index(field)] for m in others])
            for method, stats in zip(others, significance(diffs/100, 10000)):
                paired.append(dict(method=method,ref=ref,metric=field,**stats))
    save(dest/"draws.csv", csv_string(rows))
    save(dest/"summary.csv", csv_string(results))
    save(dest/"paired.csv", csv_string(paired))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=OUT)
    p.add_argument("--protocol", choices=["original","numeric","extended"], default="original")
    p.add_argument("--prompt", choices=["P0","P1","P2"], default="P0")
    p.add_argument("--pair", choices=["Primary","SwapS1"], default="Primary")
    p.add_argument("--draws", type=int, default=200)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--methods", nargs="+", choices=METHODS, default=SCREEN)
    group.add_argument("--paper", action="store_true", help="Replay the manuscript comparison with matched scan controls")
    p.add_argument("--verify", nargs="+", choices=METHODS, default=[])
    p.add_argument("--out", type=Path)
    p.add_argument("--workers", type=int, default=5)
    args=p.parse_args()
    if args.paper:
        args.methods = (*PAPER, "Late scan lazy", "Ranked scan", "CLEAR-Recover")
    root=args.root/args.protocol
    tasks=[t for t in TASKS if not (args.prompt=="P2" and t=="FinanceBench")]
    if args.pair == "SwapS1" and args.prompt != "P0":
        p.error("SwapS1 requires the full P0 cache")
    jobs=[(root/"data/cascades", t, args.pair, args.prompt, args.draws, args.methods, args.verify) for t in tasks]
    if not set(args.verify)<=set(args.methods):
        p.error("Verified methods must also be included in --methods")
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        rows=[z for group in workers.map(evaluate,jobs) for z in group]
    tag = "" if args.pair == "Primary" else args.pair + "_"
    prefix = "paper" if args.paper else "thresholds"
    summarize(rows,args.out or root/f"{prefix}_{tag}{args.prompt}_{args.draws}")
