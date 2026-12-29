"""Local replay on the frozen calls. Screen, lock and evaluate are separate steps."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import json
from pathlib import Path

import run_clear_v2_eval as ev
import numpy as np
from src.clear_selection import Recipe, SelectedRouter, candidates
from src.core import CAPS, Decision, Grid, budget, membership
from src.recovery import Router
from stageC_final_blind import LazyMonotoneRunner
from verify_clear_plus import _flip_unaudited, _hide_batch_and_margin, _verify_loo_independent

BASE = ev.CODE_DIR / "results/clear_corrected"
OUT = ev.CODE_DIR / "results/clear_selection"
ev.SAMPLE_STATS_DIR = BASE / "sample_stats"
ev.PROTOCOLS = {p: BASE/"data"/p for p in ("original", "reviewed")}
BASIC = ["Late scan", "Confidence cascade"]
EXTERNAL = ["CRC threshold", "Envelope CRC", "CompCRC split"]
OURS = ["CLEAR", "CLEAR-Balance", "CLEAR-Pro"]
METRICS = ["saved", "tok", "E", "A", "B", "over", "calls", "usd_1k", "pass1", "released_error"]
SEEDS = {"smoke": 3083, "screen": 31001, "confirm": 31002, "main": 2027, "original": 2027}
SPLIT_SEED = 31000


def data(phase, pair, prompt, task):
    protocol = "original" if phase == "original" else "reviewed"
    x, tok, usd, margin = ev.load_task_data(protocol, pair, prompt, task)
    if phase in ("screen", "confirm", "smoke"):
        # Split canonical IDs before viewing outcomes. Shared IDs stay on one side.
        order = np.argsort(x.ids)
        ids = np.random.default_rng(SPLIT_SEED).permutation(order)
        take = ids[x.N//2:] if phase == "confirm" else ids[:x.N//2]
        take = np.sort(take)
        x, tok, usd, margin = x.subset(take), tok[take], usd[take], margin[take]
    return x, tok, usd, margin


def reference_decisions(x, audits, b):
    """Baseline actions follow the existing lazy call accounting for the two scans."""
    late = Router(x, "Late scan lazy")
    cascade = LazyMonotoneRunner(x, "ConfCascade")
    split = LazyMonotoneRunner(x, "CompCRC")
    grid = Grid(x)
    rows = np.arange(x.N)
    levels = np.r_[np.arange(6)/5, np.inf]
    for i, S in enumerate(audits):
        yield BASIC[0], i, late.run(S, b)
        yield BASIC[1], i, cascade.run(S, b, verify_exact=i == 0)
        yield EXTERNAL[2], i, split.run(S, b, verify_exact=i == 0)
        flag = membership(x.N, S)
        # Monotone confidence thresholds, with add-one correction on each risk.
        count = (x.s[S, -1] >= levels[:, None]).astype(int) @ x.loss[S, x.M]
        cut = levels[np.flatnonzero((count + 1 <= b).all(axis=1))[0]]
        act = np.where(~flag & (x.s[:, -1] >= cut), x.M, 0)
        yield EXTERNAL[0], i, Decision(act, flag | np.isfinite(cut))
        # Same suffix envelope as src.baselines.grid_rule, including full review.
        env = np.maximum.accumulate(grid.losses(S)[::-1], axis=0)[::-1]
        k = np.flatnonzero((env.sum(axis=1) + 1 <= b).all(axis=1))[0]
        a = grid.actions(k, rows)
        need = np.isfinite(grid.u[k]) & ((a == 0) | (a == x.M))
        a[S] = 0
        yield EXTERNAL[1], i, Decision(a, flag | need)


def measure(x, tok, total, usd, n, dec):
    active = np.count_nonzero(dec.action)
    err = x.loss[np.arange(x.N), dec.action].sum(0)
    risk = err/(x.N-n)
    return (100*active/x.N, 100*tok[~dec.called].sum()/total, *(100*risk),
            100*int(np.any(risk > CAPS)), 100*dec.called.mean(), usd[dec.called].sum()/x.N,
            100*np.count_nonzero(dec.p1)/x.N if dec.p1 is not None else 0.,
            100*err[0]/active if active else np.nan)


def check_visibility(x, margin, recipe, S, b, dec):
    flag = membership(x.N, S)
    y = _flip_unaudited(x, flag)
    other = SelectedRouter(y, margin, recipe).run(S, b)
    assert np.array_equal(other.called, dec.called) and np.array_equal(other.action, dec.action)
    plan = SelectedRouter(*_hide_batch_and_margin(x, margin, flag, flag), recipe).run(S, b)
    blind = SelectedRouter(*_hide_batch_and_margin(x, margin, flag, plan.called), recipe).run(S, b)
    assert np.array_equal(plan.called, dec.called) and np.array_equal(blind.action, dec.action)


def job(args):
    phase, pair, prompt, task, draws, recipes, folder = args
    x, tok, usd, margin = data(phase, pair, prompt, task)
    n = ev.TASKS[task][1]
    b, total = budget(n), tok.sum()
    rng = np.random.default_rng(SEEDS[phase])
    audits = [rng.permutation(x.N)[:n] for _ in range(draws)]
    methods = list(recipes) if phase == "screen" else BASIC+EXTERNAL+list(recipes)
    series = {m: np.empty((draws, len(METRICS))) for m in methods}
    if phase != "screen":
        for m, i, dec in reference_decisions(x, audits, b):
            series[m][i] = measure(x, tok, total, usd, n, dec)
    checks = []
    for m, params in recipes.items():
        recipe = Recipe(**params)
        router = SelectedRouter(x, margin, recipe)
        loo = 0
        for i, S in enumerate(audits):
            dec = router.run(S, b)
            series[m][i] = measure(x, tok, total, usd, n, dec)
            if i == 0 and phase != "screen":
                check_visibility(x, margin, recipe, S, b, dec)
            if i < (1 if phase in ("screen", "smoke") else 50):
                v = _verify_loo_independent(router, S, b, dec)
                assert not (v["dom"] or v["budget_exceed"] or v["p1_revised"]), (args[:4], m, v)
                loo += v["total"]
        checks.append(dict(setting=f"{pair}/{prompt}", task=task, method=m, loo=loo,
                           visibility=int(phase != "screen"), candidates=int(np.count_nonzero(router.grid.table[0]))))
    rows = []
    for m, a in series.items():
        mean = {k: float(np.nanmean(col)) if np.isfinite(col).any() else None
                for k, col in zip(METRICS, a.T)}
        rows.append(dict(setting=f"{pair}/{prompt}", task=task, method=m, N=x.N, n=n, draws=draws, **mean))
    np.savez_compressed(folder/f"{pair}__{prompt}__{task}.npz", ids=x.ids.astype(str), **series)
    return rows, checks


def execute(phase):
    folder = OUT/phase
    folder.mkdir(parents=True, exist_ok=True)
    pilot = phase in ("smoke", "screen")
    if pilot:
        recipes = {f"v{i:02}": asdict(v) for i, v in enumerate(candidates(), 1)}
        (folder/"recipes.json").write_text(json.dumps(recipes, indent=2), encoding="utf8")
    else:
        recipes = json.loads((OUT/"selected.json").read_text(encoding="utf8"))
    draws = {"smoke": 2, "screen": 96}.get(phase, 500)
    settings = (("Primary", "P0"), ("SwapS2", "P0")) if pilot else ev.SETTINGS
    jobs = [(phase, p, pr, t, draws, recipes, folder) for p, pr in settings for t in ev.tasks_for(pr)]
    if phase == "smoke":
        jobs = [jobs[i] for i in (0, 1, 2, 4, 8)]
    print(phase, "draws", draws, "seed", SEEDS[phase], "recipes", len(recipes), flush=True)
    rows, checks = [], []
    with ProcessPoolExecutor(max_workers=8) as pool:
        todo = {pool.submit(job, j): j[1:4] for j in jobs}
        for i, result in enumerate(as_completed(todo), 1):
            block, audit = result.result()
            rows.extend(block)
            checks.extend(audit)
            print(f"{i}/{len(jobs)}", *todo[result], "LOO", sum(r["loo"] for r in audit), flush=True)
    order = lambda r: (ev.SETTING_NAMES.index(r["setting"]), ev.TASK_ORDER.index(r["task"]))
    ev._write_csv(folder/"metrics.csv", sorted(rows, key=order))
    ev._write_csv(folder/"checks.csv", sorted(checks, key=order))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=list(SEEDS))
    execute(parser.parse_args().phase)
