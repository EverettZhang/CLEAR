"""Comparators from Experimental Setup and full-batch level tests."""

from functools import lru_cache

import numpy as np
from scipy.stats import hypergeom

from .core import CAPS, Decision, budget, membership, tie_keys

BASELINES = {
    "Small model only": "Stage 1 only",
    "Final model only": "Final",
    "Confidence cascade": "FrugalGPT",
    "Self-verification": "AutoMix",
    "Learned routing": "RouteLLM",
    "Cost-aware routing": "Empirical grid",
    "Worst-case loss": "Envelope CRC",
    "Learn then Test": "Exact LTT",
    "Pareto test": "Pareto Split",
    "Grid penalty": "Aldirawi-Grid",
    "Equal risk split": "CompCRC",
    "Conformal cascade": "ConfCascade",
}


def direct(x, S, a, called):
    action = np.broadcast_to(a, (x.N,)).astype(np.int8)
    action[S] = 0
    return Decision(action, np.broadcast_to(called, (x.N,)).astype(bool))


def logistic(features, y, target):
    if np.unique(y).size == 1:
        return np.full(len(target), y[0], float)
    from sklearn.linear_model import LogisticRegression

    model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=500)
    return model.fit(features, y).predict_proba(target)[:, 1]


def router(name, x, S, u=CAPS):
    audit = membership(x.N, S)
    # The adapted two-route comparators use the endpoints of the cascade.
    if name == "RouteLLM":
        f = np.column_stack((x.s[:, [0, -1]], x.g[:, 1:]))
        probs = np.stack([logistic(f[S], 1 - x.loss[S, j, 0], f) for j in (1, x.M)])
        a = np.select([probs[0] >= 0.9, probs[1] >= 0.9], [1, x.M], 0)
        return direct(x, S, a, True)
    m = {"FrugalGPT": 16, "AutoMix": 14}[name]
    axis = np.linspace(0, 1, m)
    early = x.s[:, 0] >= np.repeat(axis, m)[:, None]
    late = x.s[:, -1] >= np.tile(axis, m)[:, None]
    if name == "AutoMix":
        late |= x.e.astype(bool)
    A = np.where(early, 1, np.where(late, x.M, 0))
    counts = x.loss[S, A[:, S]].sum(axis=1)
    valid = counts <= budget(len(S), u, pad=0)
    valid = valid[:, 0] if name == "FrugalGPT" else valid.all(axis=1)
    if not valid.any():
        return direct(x, S, 0, True)
    k = np.where(valid, (A[:, ~audit] != 0).sum(axis=1), -1).argmax()
    # Selection maximizes realized coverage across all candidate policies.
    return direct(x, S, A[k], (~early).any(axis=0) | audit)


def monotone(name, x, S, u=CAPS):
    """Route in confidence order with a fixed early cap or equal per-route caps."""
    audit = membership(x.N, S)
    action = np.zeros(x.N, np.int8)
    spent = np.zeros(len(u), int)
    tie = tie_keys(x.N)
    half = budget(len(S), u, ".5")
    for route in (1, x.M):
        rows = np.lexsort((tie, -x.s[:, route - 1]))
        rows = rows[action[rows] == 0]
        if name == "CompCRC":
            cap = spent + half
        else:
            cap = budget(len(S), u, ".45" if route == 1 else "1")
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
    return direct(x, S, action, action != 1)


@lru_cache(maxsize=2048)
def critical(N, n, K, level):
    if K <= 0:
        return -1
    if K > N:
        return n
    # Invert the discrete CDF; include equality at the boundary.
    k = int(hypergeom.ppf(level, N, K, n))
    return k if hypergeom.cdf(k, N, K, n) <= level else k - 1


def tracks_pass(name, grid, S, counts, u, delta=0.05):
    N, n = grid.x.N, len(S)
    K = budget(N, u, pad=0) + 1
    tracks = grid.tracks
    if name == "Pareto Split":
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
    limit = [critical(N, n, int(k), delta / tracks) for k in K]
    passed = (counts <= limit).all(axis=1)
    seq = grid.position[:, ::-1]  # fixed early cutoff, decreasing late cutoff
    return seq[np.logical_and.accumulate(passed[seq], axis=1)]


def baseline(label, grid, S, counts, u=CAPS):
    x, n = grid.x, len(S)
    name = BASELINES[label]
    if name in ("Stage 1 only", "Final"):
        return direct(x, S, x.M if name == "Final" else 1, name == "Final")
    if name in ("AutoMix", "FrugalGPT", "RouteLLM"):
        return router(name, x, S, u)
    if name in ("CompCRC", "ConfCascade"):
        return monotone(name, x, S, u)
    if name == "Envelope CRC":
        # The suffix maximum is taken before summing over audited questions.
        envelope = np.maximum.accumulate(grid.losses(S)[::-1], axis=0)[::-1]
        candidates = np.flatnonzero((envelope.sum(axis=1) + 1 <= budget(n, u)).all(axis=1))
    elif name in ("Exact LTT", "Pareto Split"):
        candidates = tracks_pass(name, grid, S, counts, u)
    else:
        penalty = (
            np.sqrt(np.log(len(u) * len(grid.t)) / (2 * n)) if name == "Aldirawi-Grid" else 0.0
        )
        candidates = np.flatnonzero((counts / n + penalty <= np.asarray(u) + 1e-14).all(axis=1))
    called = membership(x.N, S)
    if len(candidates):
        k = int(np.min(candidates))
        a = grid.actions(k, np.arange(x.N))
        need = np.isfinite(grid.u[k]) & ((a == x.M) | (a == 0))
        return direct(x, S, a, called | need)
    return direct(x, S, 0, called)
