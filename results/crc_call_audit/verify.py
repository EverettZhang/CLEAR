"""Offline diagnostic for default CLEAR, Primary/P0. No inference or source changes."""
import csv
import json
import sys
from dataclasses import replace
from pathlib import Path

OUT = Path(__file__).resolve().parent
CODE = OUT.parents[1]
sys.path[:0] = [str(CODE), str(CODE / "scripts")]
import _env
import numpy as np
from src.core import Grid, Window, membership
from src.scoring import TASKS
from src.baselines import monotone
from tools.cache import load, read
from suites import audits

ROOT = CODE.parent / "ccfa-workfiles/writing/clear/replay"
DATA = ROOT / "data/cascades"
META = json.loads((DATA / "pricing_and_meta.json").read_text(encoding="utf-8"))
RATES = META["prices_per_million"]["terra"]
DRAWS = int(sys.argv[1]) if len(sys.argv) > 1 else 200


def masked(x, visible):
    # Hide all last-stage data outside the requested set. Use stage 1 as a placeholder.
    y = replace(x, s=x.s.copy(), pred=x.pred.copy(), e=x.e.copy(),
                loss=x.loss.copy(), tok=x.tok.copy())
    hide = ~visible
    y.s[hide, -1] = y.s[hide, 0]
    y.pred[hide, -1] = y.pred[hide, 0]
    y.loss[hide, -1] = 0
    y.tok[hide, -1] = 0
    y.e[hide] = 0
    return y


def plan(w):
    # Default shared budgets, zero reserve. Subsequent audit debits can only lower them.
    pool = w.agree & (w.last == 0) & (w.p1[w.I] == 0)
    can_pay = (w.b - w.C[w.d] >= w.x.g[w.I]).all(axis=1)
    need = w.called.copy()
    need[w.I[pool & can_pay]] = True
    return need


def replay(task, n_total, n_audit):
    x = load(DATA, task)
    grid = Grid(x)
    records = read(ROOT / "full/checkpoints" / f"main__{task}__Primary" / "C.jsonl")
    tokens = x.tok[:, -1].sum(axis=1)
    price = (x.tok[:, -1] + np.asarray(META["sampling"][task + "/terra"])) @ np.array(
        [RATES["in"], RATES["out"]]) / 1000
    assert x.N == n_total and len(records) >= DRAWS
    stats = []
    for j, S in enumerate(audits(x.N, n_audit, "C", DRAWS)):
        w = Window(grid, S)
        base = w.pass2()
        late = monotone("Late scan", x, S)
        for name, d in [("CLEAR", base), ("Late scan", late)]:
            old = records[j]["methods"][name]
            assert np.packbits(d.called).tolist() == old["calls"]
            assert np.packbits(d.action > 0).tolist() == old["items"]
            assert np.allclose(x.loss[np.arange(x.N), d.action].sum(0)/(x.N-n_audit), old["risk"])

        # Plan requests using only audited last-stage answers. Recompute from that plan.
        audit = membership(x.N, S)
        need = plan(Window(Grid(masked(x, audit)), S))
        shadow = Window(Grid(masked(x, need)), S)
        out = shadow.pass2()
        assert np.array_equal(need, plan(shadow))
        assert np.array_equal(need, plan(w))
        assert not (need & ~base.called).any()
        assert not ((out.action == x.M) & ~need).any()
        assert np.array_equal(base.p1, out.p1) and np.array_equal(base.action, out.action)
        stats.append(dict(
            clear_saved_pct=100*(base.action > 0).mean(),
            late_saved_pct=100*(late.action > 0).mean(),
            original_call_pct=100*base.called.mean(),
            avoidable_call_pct=100*(base.called & ~need).mean(),
            original_tok_saved_pct=100*tokens[~base.called].sum()/tokens.sum(),
            precheck_tok_saved_pct=100*tokens[~need].sum()/tokens.sum(),
            late_usd_1k=price[late.called].sum()/x.N,
            original_usd_1k=price[base.called].sum()/x.N,
            precheck_usd_1k=price[need].sum()/x.N,
            only_review_feasible_pct=100*int(len(w.F)==1)))
    return {k: np.mean([row[k] for row in stats]) for k in stats[0]}


rows = {}
for task, sizes in TASKS.items():
    rows[task] = replay(task, *sizes)
    print(task, "matched", sizes[0]*DRAWS, "decisions", flush=True)
rows["Mean"] = {k: np.mean([r[k] for r in rows.values()]) for k in rows[task]}
m = rows["Mean"]
print("Mean", {k:round(v, 5) for k,v in m.items()})
print("API savings (%)", [round(100*(1-m[k]/m["late_usd_1k"]), 5)
                           for k in ("original_usd_1k", "precheck_usd_1k")])
if DRAWS == 200:
    with (OUT / "by_task.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["task", *m])
        for name, values in rows.items():
            writer.writerow([name, *[round(v, 6) for v in values.values()]])
