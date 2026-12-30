"""Comparators from Experimental Setup and full-batch level tests."""

from functools import lru_cache

import numpy as np
from scipy.stats import hypergeom

from .core import CAPS, Decision, budget, membership, tie_keys

def direct(x, S, a, called):
    action = np.broadcast_to(a, (x.N,)).astype(np.int8)
    action[S] = 0
    x.defer_blank(action)
    return Decision(action, np.broadcast_to(called, (x.N,)).astype(bool))


def monotone(name, x, S, u=CAPS, share=".5"):
    """Route in confidence order with a fixed early cap or equal per-route caps."""
    audit = membership(x.N, S)
    action = np.zeros(x.N, np.int8)
    spent = np.zeros(len(u), int)
    tie = tie_keys(x.N)
    half = budget(len(S), u, share)
    for route in (1, x.M):
        rows = np.lexsort((tie, -x.s[:, route - 1]))
        rows = rows[action[rows] == 0]
        if name == "Equal risk split":
            cap = spent + half
        else:
            cap = half if route == 1 else budget(len(S), u)
        start = 0
        for pos in np.r_[np.flatnonzero(audit[rows]), len(rows)]:
            if start == len(rows):
                break
            block = rows[start : pos + 1]
            eligible = (x.g[block] <= cap - spent).all(1)
            action[block[eligible]] = route
            if pos < len(rows) and eligible[-1]:
                spent += x.loss[rows[pos], route]
            start = pos + 1
    return direct(x, S, action, audit | (action != 1))


@lru_cache(maxsize=2048)
def critical(N, n, K, level):
    if K <= 0:
        return -1
    if K > N:
        return n
    # Invert the discrete CDF; include equality at the boundary.
    k = int(hypergeom.ppf(level, N, K, n))
    return k if hypergeom.cdf(k, N, K, n) <= level else k - 1


def pareto_pass(grid, S, counts, u, delta=0.05):
    N, n = grid.x.N, len(S)
    K = budget(N, u, pad=0) + 1
    h = n // 2
    first = grid.counts(S[:h])
    remain = K - first
    # Pareto layers in (estimated E,A,B, grid cost rank) on the first split.
    # Dominance requires an earlier cost rank, giving an acyclic recursion.
    layers = np.zeros(len(first), int)
    for k in range(1, len(first)):
        dominates = (first[:k] <= first[k]).all(axis=1)
        layers[k] = 1 + layers[:k][dominates].max(initial=-1)
    seq = np.argsort(layers, kind="stable")
    split = counts - first
    thresholds = {v: critical(N - h, n - h, int(v), delta) for v in np.unique(remain)}
    passed = (split <= np.vectorize(thresholds.__getitem__)(remain)).all(axis=1)
    return seq[np.logical_and.accumulate(passed[seq])]


def baseline(label, grid, S, counts, u=CAPS):
    x, n = grid.x, len(S)
    if label in ("Small model only", "Final model only"):
        final = label == "Final model only"
        return direct(x, S, x.M if final else 1, membership(x.N, S) | final)
    if label in ("Equal risk split", "Budget-transfer cascade"):
        return monotone(label, x, S, u)
    if label == "Worst-case loss":
        # The suffix maximum is taken before summing over audited questions.
        envelope = np.maximum.accumulate(grid.losses(S)[::-1], axis=0)[::-1]
        candidates = np.flatnonzero((envelope.sum(axis=1) + 1 <= budget(n, u)).all(axis=1))
    elif label == "Pareto test":
        candidates = pareto_pass(grid, S, counts, u)
    elif label in ("Cost-aware routing", "Grid penalty"):
        penalty = (
            np.sqrt(np.log(len(u) * len(grid.t)) / (2 * n)) if label == "Grid penalty" else 0.0
        )
        candidates = np.flatnonzero((counts / n + penalty <= np.asarray(u) + 1e-14).all(axis=1))
    else:
        raise KeyError(label)
    called = membership(x.N, S)
    if len(candidates):
        k = int(np.min(candidates))
        a = grid.actions(k, np.arange(x.N))
        need = np.isfinite(grid.u[k]) & ((a == x.M) | (a == 0))
        return direct(x, S, a, called | need)
    return direct(x, S, 0, called)
