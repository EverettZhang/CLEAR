"""CPU replay against frozen Primary/P0 outputs and the saved Stream C decisions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path

import _env
import numpy as np
from diagnostics import significance
from report import csv_string
from src.baselines import monotone
from src.core import CAPS, Grid, Window, budget, membership, route
from src.recovery import Router
from src.scoring import FIN, TASKS
from suites import audits
from tools.cache import load, read, save

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE.parent / "ccfa-workfiles/writing/clear/replay"
NEW = ("Late scan lazy", "CLEAR-Recover", "CLEAR-Rank")
METHODS = ("Late scan", "CLEAR", *NEW)


def hide(x, audit, visible):
    """Retain observable finance traces only for stages already requested."""
    y = replace(x, gold=x.gold.copy(), s=x.s.copy(), pred=x.pred.copy(),
                e=x.e.copy(), loss=x.loss.copy(), tok=x.tok.copy())
    y.gold[~audit] = None
    y.loss[~audit] = 0
    if x.task in FIN:
        y.loss[:, :, 1] = x.loss[:, :, 1]
    y.loss[~visible, -1] = 0
    y.pred[~visible, -1] = x.pred[~visible, 0]
    y.s[~visible, -1] = 0
    y.tok[~visible, -1] = 0
    y.e[~visible] = 0
    return y


def reference(router, S, b, out):
    """Independent full V scan for every omitted item. Only diagnostics read its grade."""
    x = router.x
    I = np.flatnonzero(~membership(x.N, S))
    V = np.column_stack((np.broadcast_to(S, (len(I), len(S))), I))
    if router.gate:
        a = np.zeros(V.shape, np.int8)
    else:
        grid = router.grid
        counts = grid.counts(S)
        F = np.flatnonzero((counts <= b).all(1))
        actions = grid.actions(F[:, None], I)
        fits = (counts[F, None] + x.loss[I, actions] <= b).all(2)
        assert fits.any(0).all()
        k = F[fits.argmax(0)]
        a = grid.actions(k[:, None], V)
    balance = b - x.loss[V, a].sum(1)
    assert (balance >= 0).all()
    phases = []
    if router.gate:
        phases.append((router.local_rank, 2, router.local_need, router.eligible))
    phases.append((router.rank, 3, router.need, None))
    if x.task in FIN:
        phases.append((router.local_rank, 2, router.local_need, x.loss[:, 2, 1] == 0))
    row = np.arange(len(I))
    for rank, q, need, eligible in phases:
        for col in np.argsort(rank[V], axis=1).T:
            h = V[row, col]
            take = (a[row, col] == 0) & (balance >= need[h]).all(1)
            if eligible is not None:
                take &= eligible[h]
            a[take, col[take]] = q
            balance[take] -= x.loss[h[take], q]
    assert (balance >= 0).all()
    if router.gate:
        assert np.array_equal(out.action[I], a[:, -1])
    assert (x.loss[I, out.action[I]] <= x.loss[I, a[:, -1]]).all()


def replay(task, root, draws):
    N, n = TASKS[task]
    folder = root / "data/cascades"
    x = load(folder, task)
    meta = json.loads((folder / "pricing_and_meta.json").read_text(encoding="utf-8"))
    prices = meta["prices_per_million"]["terra"]
    tokens = x.tok[:, -1].sum(1)
    usage = x.tok[:, -1] + np.array(meta["sampling"][task + "/terra"])
    cost = usage @ np.array([prices["in"], prices["out"]]) / 1000
    saved = read(root / f"full/checkpoints/main__{task}__Primary/C.jsonl")
    assert x.N == N and draws <= len(saved)
    b = budget(n)
    grid = Grid(x)
    routers = {name: Router(x, name) for name in NEW}
    rows = []
    for j, S in enumerate(audits(N, n, "C", draws)):
        audit = membership(N, S)
        base = Window(grid, S).pass2()
        late = monotone("Late scan", x, S)
        outputs = {"Late scan": late, "CLEAR": base}
        for name, d in outputs.items():
            old = saved[j]["methods"][name]
            assert np.packbits(d.called).tolist() == old["calls"]
            assert np.packbits(d.action > 0).tolist() == old["items"]
            assert np.allclose(x.loss[np.arange(N), d.action].sum(0)/(N-n), old["risk"])
        blind = hide(x, audit, audit)
        for name, router in routers.items():
            # Plan with audit-only late responses, then reveal just the planned calls.
            plan = route(blind, S, name).called
            d = route(hide(x, audit, plan), S, name)
            full = router.run(S, b)
            assert np.array_equal(d.called, plan) and np.array_equal(full.called, plan)
            assert np.array_equal(d.action, full.action)
            assert plan[S].all() and not d.action[S].any()
            assert not ((d.action == 3) & ~plan).any()
            if name == "Late scan lazy":
                assert np.array_equal(d.action, late.action)
            else:
                assert np.array_equal(d.p1, full.p1)
                assert not ((d.p1 > 0) & (d.action != d.p1)).any()
                reference(router, S, b, d)
            if name == "CLEAR-Recover":
                assert not ((base.action > 0) & (base.action != d.action)).any()
                assert not (d.called & ~base.called).any()
            outputs[name] = d
        for name, d in outputs.items():
            a = d.action
            risk = x.loss[np.arange(N), a].sum(0)/(N-n)
            rows.append(dict(task=task, draw=j, method=name, saved=100*(a > 0).mean(),
                             local=100*((a == 1) | (a == 2)).mean(),
                             skip=100*(~d.called).mean(), tok=100*tokens[~d.called].sum()/tokens.sum(),
                             usd_1k=cost[d.called].sum()/N, E=100*risk[0], A=100*risk[1],
                             B=100*risk[2], over=100*int((risk > np.array(CAPS)+1e-12).any()),
                             added=int(((base.action == 0) & (a > 0)).sum()),
                             lost=int(((base.action > 0) & (a == 0)).sum())))
        if (j+1) % 50 == 0 or j+1 == draws:
            print(task, j+1, "draws checked", flush=True)
    return rows


def summarize(rows, out, draws):
    summary, series = [], {}
    fields = ("saved", "local", "skip", "tok", "usd_1k", "E", "A", "B", "over")
    for name in METHODS:
        scores = []
        for task, (N, n) in TASKS.items():
            data = [r for r in rows if r["method"] == name and r["task"] == task]
            values = np.array([[r[k] for k in fields] for r in data])
            scores.append(values)
            result = dict(zip(fields, values.mean(0)))
            result["release_error"] = 100*result["E"]*(N-n)/(N*result["saved"]) if result["saved"] else np.nan
            summary.append(dict(task=task, method=name, **result))
        series[name] = np.mean(scores, axis=0)
        summary.append(dict(task="Mean", method=name, **dict(zip(fields, series[name].mean(0))),
                            release_error=np.mean([r["release_error"] for r in summary[-len(TASKS):]])))
    for r in summary:
        for k in (*fields, "release_error"):
            r[k] = round(r[k], 5)
    print(csv_string(summary), flush=True)
    if draws == 200:
        pairs = [(a, b) for a in NEW[1:] for b in ("CLEAR", "Late scan lazy")]
        diffs = np.column_stack([(series[a][:, 0]-series[b][:, 0])/100 for a, b in pairs])
        stats = [dict(method=a, baseline=b, **r)
                 for (a, b), r in zip(pairs, significance(diffs, 10000))]
        save(out/"draws.csv", csv_string(rows))
        save(out/"by_task.csv", csv_string(summary))
        save(out/"paired_saved.csv", csv_string(stats))
        print(csv_string(stats))
    checks = sum((N-n)*draws for N, n in TASKS.values())
    print(f"Per new CLEAR variant: {checks} LOO comparisons, no dominance/budget violations, "
          "no Pass 1 changes. Masked replay matched. Original releases retained by CLEAR-Recover.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--out", type=Path, default=CODE/"results/crc_recovery")
    p.add_argument("--draws", type=int, default=200, choices=range(1, 201), metavar="1..200")
    p.add_argument("--workers", type=int, default=5)
    args = p.parse_args()
    print("CPU Primary/P0, Stream C seed 2026", args.root, "draws", args.draws, flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(replay, t, args.root, args.draws) for t in TASKS]
        summarize([r for job in jobs for r in job.result()], args.out, args.draws)
