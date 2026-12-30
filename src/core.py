"""Threshold grid, audit budgets and the two passes of CLEAR."""

from dataclasses import dataclass, field
from decimal import Decimal
from itertools import product

import numpy as np

from .scoring import FIN, canonical

CAPS = (0.10, 0.03, 0.03)


def budget(n, u=CAPS, multiplier="1", pad=1):
    return np.array([int(Decimal(str(v)) * (n + pad) * Decimal(multiplier)) for v in u])


@dataclass
class Batch:
    task: str
    s: np.ndarray  # N × M
    g: np.ndarray  # N × R
    loss: np.ndarray  # N × (M+1) × R, review at 0
    e: np.ndarray  # ordered agreement bonus
    pred: np.ndarray  # N × M
    tok: np.ndarray  # N × M × 2, main input and output
    gold: np.ndarray
    ids: np.ndarray
    margin: np.ndarray | None = None

    @property
    def N(self):
        return len(self.s)

    @property
    def M(self):
        return self.s.shape[1]

    def defer_blank(self, action):
        # Keep failed calls and their audit losses. Only suppress empty releases.
        chosen = np.flatnonzero(action)
        empty = self.pred[chosen, action[chosen] - 1] == ""
        action[chosen[empty]] = 0

    def equivalence(self, mode="sound"):
        keys = np.zeros((self.N, self.M + 1), np.int8)
        for i, predictions in enumerate(self.pred):
            classes = {}
            for j, p in enumerate(predictions, 1):
                key = canonical(self.task, p)
                if mode == "string":
                    key = (key, str(p))
                if self.task in FIN:
                    key = (key, int(self.loss[i, j, 1]))  # observable, never E or B
                keys[i, j] = classes.setdefault(key, j)
        return keys


def tie_keys(N):
    return np.random.default_rng(2026).random(N)


class Grid:
    """Independent switching cutoffs followed by a monotone late cutoff."""

    def __init__(self, x, equiv="sound"):
        self.x = x
        sizes = (13, 9, 9) if x.M == 3 else (16, 22)
        axes = []
        for j, m in enumerate(sizes):
            levels = np.linspace(0, 1, m - 1)
            axis = (
                levels
                if j == x.M - 1
                else np.unique(np.quantile(x.s[:, j], levels, method="linear"))
            )
            axes.append(np.r_[axis, np.inf])
        self.shape = tuple(map(len, axes))
        cuts = np.array(list(product(*axes)))
        # 1 + (1-p1) * (10 + (1-p2) * (100 + 1000*phi(t3))).
        cost = 10**x.M * np.minimum(1, cuts[:, -1])
        cost += 10 ** (x.M - 1)
        for j in reversed(range(x.M - 1)):
            below = np.searchsorted(np.sort(x.s[:, j]), cuts[:, j]) / x.N
            cost = 10**j + below * cost
        idx = np.lexsort((*cuts.T[::-1], cost.round(12)))
        self.cuts = cuts[idx]
        self.t, self.u = self.cuts[:, 0], self.cuts[:, -1]
        self.position = np.argsort(idx).reshape(-1, self.shape[-1])
        self.tracks = len(self.position)  # quantile cutoffs may coincide
        self.keys = x.equivalence(equiv)
        from .local import observable_bounds
        self.bounds, self.optimistic = observable_bounds(x)
        self.coarse = np.broadcast_to(x.g[:, None], self.bounds.shape)
        assert (x.loss <= self.bounds).all()
        self.tie = tie_keys(x.N)

    def actions(self, k, rows, x=None):
        x = self.x if x is None else x
        a = np.where(x.s[rows, -1] >= self.u[k], x.M, 0).astype(np.int8)
        for j in reversed(range(x.M - 1)):
            a = np.where(x.s[rows, j] >= self.cuts[k, j], j + 1, a)
        return a

    def losses(self, rows):
        return self.x.loss[rows, self.actions(np.arange(len(self.t))[:, None], rows)]

    def counts(self, S):
        # Stream the audit only. No policy-by-batch loss table.
        counts = np.zeros((len(self.t), self.x.g.shape[1]), np.int32)
        for start in range(0, len(S), 64):
            counts += self.losses(S[start : start + 64]).sum(axis=1, dtype=np.int32)
        return counts


@dataclass
class Decision:
    action: np.ndarray
    called: np.ndarray  # actual last-stage need under lazy replay
    info: dict = field(default_factory=dict)


def membership(N, S):
    S = np.asarray(S, dtype=int)
    if S.ndim != 1:
        raise ValueError("Audit sample must be one-dimensional")
    if len(S) >= N:
        raise ValueError(f"Audit sample too large: n={len(S)} must be less than N={N}")
    if np.any((S < 0) | (S >= N)):
        raise ValueError(f"Audit sample index outside [0, N) for N={N}")
    if len(np.unique(S)) != len(S):
        raise ValueError("Audit sample must not contain duplicate indices")
    mask = np.zeros(N, bool)
    mask[S] = True
    return mask


def scan(x, S, rank, balance, q, *, need=None):
    """Replay S in order. Querying a prefix balance never changes that balance."""
    need = x.g if need is None else need
    audited = S[np.argsort(rank[S])]
    ledger = np.empty((len(audited) + 1, len(balance)), dtype=np.int64)
    ledger[0] = balance
    for j, h in enumerate(audited):
        ledger[j + 1] = ledger[j]
        if (ledger[j] >= need[h]).all():
            ledger[j + 1] -= x.loss[h, q]
    # Only a nonzero debit changes the answer to a later query.
    changed = (ledger[1:] != ledger[:-1]).any(axis=1)
    return rank[audited[changed]], ledger[np.r_[True, changed]]


class Window:
    """Stop at the first closing policy or conflicting answer, independently per query."""

    def __init__(self, grid, S, b, *, counts=None, tight=True, documented=False,
                 agreement=True, reserve=False, cap_fraction=1.0):
        self.grid, self.S, self.b = grid, S, b
        x = grid.x
        self.counts = grid.counts(S) if counts is None else counts
        cap = np.maximum(0, b - 1) if reserve else np.floor(cap_fraction*b).astype(int)
        self.bounds = grid.bounds if tight else grid.coarse
        self.optimistic = grid.optimistic if tight else x.g
        self.feasible = np.flatnonzero((self.counts <= cap).all(axis=1))
        self.called = membership(x.N, S)
        self.items = rows = np.flatnonzero(~self.called)
        self.prefix = grid.keys[rows, grid.actions(self.feasible[0], rows)]
        self.direct = np.zeros(x.N, np.int8)
        self.closer = np.full(len(rows), -1)
        pending = np.arange(len(rows))
        for k in self.feasible:
            if not len(pending):
                break
            i = rows[pending]
            a = grid.actions(k, i)
            self.called[i] |= np.isfinite(grid.u[k]) & ((a == x.M) | (a == 0))
            conflict = (a != 0) & (grid.keys[i, a] != self.prefix[pending])
            close = (a == 0) | (self.bounds[i, a] <= cap - self.counts[k]).all(1)
            take = close & ~conflict
            self.direct[i[take]] = a[take]
            self.closer[pending[take]] = k
            pending = pending[~(close | conflict)]

        tie = grid.tie
        trace = grid.bounds[:, x.M, 1] if documented and x.task in FIN else np.zeros(x.N)
        agree = x.e if agreement else np.zeros(x.N)
        self.rank = np.argsort(np.lexsort((tie, -agree, -x.s[:, -1], trace)))
        top = (trace == 0) & (x.s[:, -1] == 1) & (agree == int(agreement))
        self.best_rank = np.searchsorted(np.sort(tie[top]), tie)

    def pass1(self):
        action = self.direct.copy()
        self.grid.x.defer_blank(action)
        return Decision(action, self.called.copy())

    def pass2(self, *, single=False, prune=True):
        out = Decision(self.direct.copy(), self.called.copy())
        grid, S, rows = self.grid, self.S, self.items
        x = grid.x
        pending = (self.closer >= 0) & (out.action[rows] == 0)
        if single:
            k = self.feasible[0]
            # This control can defer as soon as the winner is ambiguous.
            a = grid.actions(k, rows)
            out.called[rows] = np.isfinite(grid.u[k]) & ((a == x.M) | (a == 0))
            out.action[rows[self.closer != k]] = 0
            pending &= self.closer == k
        for k in np.unique(self.closer[pending]):
            group = np.flatnonzero(pending & (self.closer == k))
            deferred = S[grid.actions(k, S) == 0]
            need = self.bounds[:, x.M]
            ranks, ledger = scan(x, deferred, self.rank, self.b - self.counts[k], x.M, need=need)
            i = rows[group]
            optimistic = ledger[np.searchsorted(ranks, self.best_rank[i])]
            if prune:
                group = group[(optimistic >= self.optimistic[i]).all(1)]
            i = rows[group]
            out.called[i] = True
            before = ledger[np.searchsorted(ranks, self.rank[i])]
            matches = (self.prefix[group] == 0) | (grid.keys[i, x.M] == self.prefix[group])
            out.action[i[matches & (before >= need[i]).all(1)]] = x.M
        x.defer_blank(out.action)
        return out


def route(x, S, method="CLEAR", u=CAPS, *, margin=None):
    """Paper methods on frozen responses. Margin is the auxiliary vote gap."""
    from .local import LocalRouter
    from .scheduler import pro

    b = budget(len(S), u)
    if method == "CLEAR":
        return Window(Grid(x), S, b).pass2()
    router = LocalRouter(x, x.margin if margin is None else margin)
    if method == "CLEAR-Balance":
        window = router.window(S, b, router.grid.counts(S))
        return router.run_window(S, window, router.balance_gates(len(S)))
    local = router.run(S, b)
    if method == "Local-first":
        return local
    if method == "CLEAR-Pro":
        return pro(router, S, local)
    raise ValueError(method)
