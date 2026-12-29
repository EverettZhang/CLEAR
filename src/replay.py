"""Shared audit permutations and evaluation for all four experiment suites."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

import numpy as np

from .answers import SETTINGS, inputs
from .baselines import BASELINES, baseline
from .core import CAPS, Grid, Window, budget, membership
from .local import LocalRouter
from .scheduler import (
    price_order,
    pro,
    projected_yields,
    queue,
    sequential_keep,
    static_keep,
)
from .scoring import CLASSES, FIN, TASKS, span

PAPER = Path(__file__).resolve().parents[1] / "results/paper"
JOBS = [(s, t) for s in SETTINGS for t in TASKS if (s, t) != ("P2", "FinanceBench")]
TAUS = (0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 1.0)
METHODS = ("CLEAR", "CLEAR-Balance", "CLEAR-Pro")
MET = "Rev Tok USD releases errors E A B Any queue_hits queue_calls F1_sum".split()


def f1_scores(x):
    f = (1 - x.loss[:, :, 0]).astype(float)
    f[:, 0] = 0
    if x.task == "HotpotQA":
        for i, j in zip(*np.where(x.loss[:, :, 0])):
            pred, gold = span(x.pred[i, j - 1]), span(x.gold[i])
            if {pred, gold} & {"yes", "no", "noanswer"}:
                continue
            p, g = pred.split(), gold.split()
            f[i, j] = 2 * sum((Counter(p) & Counter(g)).values()) / max(1, len(p) + len(g))
    return f


def sensitivity(setting, task, suite, perms):
    """Change a single factor. Keep the same outputs, order and three routing rules."""
    n0 = TASKS[task][1]
    if suite == "grading":
        variants = [(mode, n0, CAPS) for mode in ("original", "numeric", "extended")]
    else:
        variants = [
            ("audit_half", n0 // 2, CAPS),
            ("audit_high", 3 * n0 // 2, CAPS),
            ("E_half", n0, (0.05, 0.03, 0.03)),
            ("E_high", n0, (0.15, 0.03, 0.03)),
            ("B_half", n0, (0.10, 0.03, 0.015)),
            ("B_high", n0, (0.10, 0.03, 0.045)),
        ]
        x, gap, _ = inputs(setting, task)
        grid, local = Grid(x), LocalRouter(x, gap)
    data = {}
    for key, n, u in variants:
        if suite == "grading":
            x, gap, _ = inputs(setting, task, key)
            grid, local = Grid(x), LocalRouter(x, gap)
        b = budget(n, u)
        tok = x.tok[:, -1].sum(1)
        gates = local.balance_gates(n)
        for name in METHODS:
            data[key + "__" + name] = np.empty((len(perms), 2))
        for d, perm in enumerate(perms):
            S = perm[:n]
            win = local.window(S, b, local.grid.counts(S))
            full = local.run_window(S, win)
            decisions = (
                Window(grid, S, b).pass2(),
                local.run_window(S, win, gates),
                pro(local, S, full),
            )
            for name, dec in zip(METHODS, decisions):
                data[key + "__" + name][d] = (
                    100 * (dec.action != 0).mean(),
                    100 * tok[~dec.called].sum() / tok.sum(),
                )
    return data


def evaluate(setting, task, suite, perms):
    draws = len(perms)
    x, gap, usd = inputs(setting, task)
    n = TASKS[task][1]
    grid = Grid(x)
    tok = x.tok[:, -1].sum(1)
    log = defaultdict(lambda: np.zeros((draws, len(MET))))
    counts_by_label = defaultdict(lambda: np.zeros((len(CLASSES.get(task, ())), 3), dtype=int))
    f1 = f1_scores(x)
    ix = np.arange(x.N)

    def save(d, name, dec, S, quality=False):
        a = dec.action
        active = a != 0
        assert not active[S].any() and not ((a == x.M) & ~dec.called).any()
        err = x.loss[ix, a].sum(0)
        risk = err / (x.N - len(S))
        calls = dec.called.sum() - dec.called[S].sum()
        log[name][d] = (
            100 * active.mean(),
            100 * tok[~dec.called].sum() / tok.sum(),
            usd[dec.called].sum() / x.N,
            active.sum(),
            err[0],
            *(100 * risk),
            100 * int((risk > np.array(CAPS) + 1e-12).any()),
            (active & dec.called).sum(),
            calls,
            f1[ix, a].sum(),
        )
        if quality and task in CLASSES:
            pred = x.pred[ix[active], a[active] - 1]
            gold = x.gold[active]
            for k, c in enumerate(CLASSES[task]):
                counts_by_label[name][k] += [
                    (pred == c).sum(),
                    (gold == c).sum(),
                    ((pred == c) & (gold == c)).sum(),
                ]

    if suite == "main":
        methods(x, gap, grid, perms, n, save, log)
    else:
        for d, perm in enumerate(perms):
            S = perm[:n]
            counts = grid.counts(S)
            for name in BASELINES:
                save(d, name, baseline(name, grid, S, counts), S, True)
    log.update({"classes__" + k: v for k, v in counts_by_label.items()})
    return dict(log)


def methods(x, gap, grid, perms, n, save, log):
    local = LocalRouter(x, gap)
    balance = {
        "CLEAR-Balance": {},
        "Equal exposure": dict(all_exposed=True),
        "No length preference": dict(length_weight=0.0),
        "Strong": dict(length_weight=2.0),
        "No vote smoothing": dict(smooth=False),
        "Ignore dissent": dict(ignore_dissent=True),
    }
    gates = {name: local.balance_gates(n, **params) for name, params in balance.items()}
    passes = local.gates
    ablations = [
        "No early local answer",
        "No unanimous late step",
        "No local retry",
        "No late fallback",
    ]
    fixed = [
        dict(g, rank=np.argsort(np.argsort(local.tie)), best_rank=np.argsort(np.argsort(local.tie)))
        for g in passes
    ]
    exact = Grid(x, equiv="string")
    b = budget(n)
    rand = np.random.default_rng(2027)
    k0 = int(np.ceil(np.sqrt(n)))
    for d, perm in enumerate(perms):
        S = perm[:n]

        def record(name, dec):
            save(d, name, dec, S, name in METHODS or name == "Local-first")

        counts = grid.counts(S)
        w = Window(grid, S, b, counts=counts)
        record("No recovery", w.pass1())
        record("CLEAR", w.pass2())
        record("Single policy only", Window(grid, S, b, counts=counts).pass2(single=True))
        record("Exact answer match", Window(exact, S, b, counts=counts).pass2())
        record("No agreement bonus", Window(grid, S, b, counts=counts, gamma=0.0).pass2())
        counts = local.grid.counts(S)
        win = local.window(S, b, counts)
        full = local.run_window(S, win)
        record("Local-first", full)
        for name, mode in [("No first pass", "review"), ("No budget reservation", "full")]:
            record(name, local.run_window(S, local.window(S, b, counts, mode)))
        for j, name in enumerate(ablations):
            record(name, local.run_window(S, win, passes[:j] + passes[j + 1 :]))
        record("Fixed question order", local.run_window(S, win, fixed))
        unpruned = local.run_window(S, win, prune=False)
        record("No call pruning", unpruned)
        differences = (unpruned.action != full.action).sum()
        assert differences == 0 and not (full.called & ~unpruned.called).any()
        log["pruning"][d, :3] = (x.N - n, differences, (unpruned.called & ~full.called).sum())
        for name, config in gates.items():
            record(name, local.run_window(S, win, config))
        rows, p, cost, order = queue(local, S, full)

        def stopped(prob, rank, tau=0.90):
            return sequential_keep(S, x.N, rows, prob, rank, lambda i: full.action[i] != 0, tau)

        for tau in TAUS:
            keep = stopped(p, order, tau)
            name = "CLEAR-Pro" if tau == 0.90 else f"tau_{tau:.2f}"
            dec = local.restrict(full, keep)
            assert ((dec.action == 0) | (dec.action == full.action)).all()
            record(name, dec)
            if tau == 0.90:
                calls = keep.sum() - n
        for key, k in [("k_half", k0 // 2), ("k_double", 2 * k0)]:
            alt = projected_yields(local, S, full, rows, k)
            record(key, local.restrict(full, stopped(alt, price_order(local.tie, rows, cost, alt))))
        record(
            "Fixed stopping point",
            local.restrict(full, static_keep(S, x.N, rows, p, cost, local.tie)),
        )
        neighbor = local.neighbor_yields(S, b, rows)
        record(
            "Neighbor success rate",
            local.restrict(full, stopped(neighbor, price_order(local.tie, rows, cost, neighbor))),
        )
        record(
            "Rank by yield alone",
            local.restrict(full, stopped(p, np.lexsort((local.tie[rows], -p)))),
        )
        for label, indices in [
            ("Random, same calls", rand.permutation(len(rows))),
            ("Cheapest, same calls", np.lexsort((local.tie[rows], cost))),
        ]:
            keep = membership(x.N, S)
            keep[rows[indices[:calls]]] = True
            record(label, local.restrict(full, keep))


def run_job(job):
    setting, task, suite, draws, folder = job
    rng = np.random.default_rng(2027)
    perms = [rng.permutation(TASKS[task][0]) for _ in range(draws)]
    run = sensitivity if suite in ("grading", "sensitivity") else evaluate
    data = run(setting, task, suite, perms)
    np.savez_compressed(folder / f"{suite}__{setting}__{task}.npz", **data)
    return suite, setting, task


def replay(folder, workers, draws=500):
    folder.mkdir(parents=True, exist_ok=True)
    jobs = [
        (s, t, suite, draws, folder)
        for suite in ("main", "controls", "sensitivity", "grading")
        for s, t in JOBS
        if suite != "grading" or t in FIN
    ]
    start = perf_counter()
    with ProcessPoolExecutor(workers) as pool:
        for i, future in enumerate(as_completed([pool.submit(run_job, j) for j in jobs]), 1):
            print(
                f"{i}/{len(jobs)}", *future.result(), f"{perf_counter() - start:.1f}s", flush=True
            )
