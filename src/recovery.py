"""Three-stage offline routing. No training, inference or changes to grading."""
import numpy as np

from .core import Decision, Grid, Window, membership, scan, tie_keys
from .scoring import FIN, bonus


def agreement(x, left, right):
    return np.array([bonus(x.task, p, q) for p, q in x.pred[:, [left, right]]])


class LocalGrid(Grid):
    """Two local exits, with the remote model reserved for the residual scan."""
    def __init__(self, x, agree, tie):
        self.x = x
        self.keys = x.equivalence()
        exits = []
        for j, size in enumerate((13, 9)):
            eligible = agree & (x.s[:, j] == 1)
            if x.task in FIN:
                eligible &= x.loss[:, j+1, 1] == 0  # observed arithmetic trace
            order = np.lexsort((tie, -x.s[:, 1-j]))
            ids = order[eligible[order]]
            rank = np.full(x.N, x.N)
            rank[ids] = np.arange(len(ids))
            cuts = np.unique(np.linspace(0, len(ids), size).round().astype(int))
            exits.append(rank < cuts[:, None])
        actions = np.where(exits[0][:, None], 1, 2*exits[1][None, :]).reshape(-1, x.N)
        # Prefer higher local coverage, then more stage-1 exits. Review comes last.
        order = np.lexsort((-(actions == 1).sum(1), -(actions > 0).sum(1)))
        self.table = actions[order].astype(np.int8)
        self.t = np.arange(len(order))
        self.u = np.full(len(order), np.inf)

    def actions(self, k, rows):
        return self.table[k, rows]


def paired_ranks(keys):
    """Position of each real key and its best possible key in one total order."""
    merged = [np.r_[v, best] for v, best in keys]
    order = np.lexsort(tuple(merged[::-1]))
    return np.argsort(order).reshape(2, -1)


def admits(pool, ranks, rows, need):
    positions, ledger = pool
    before = ledger[np.searchsorted(positions, ranks[rows])]
    return (before >= need[rows]).all(axis=1)


class Router:
    """Cache only quantities independent of the audit. Reuse for multiple draws."""
    def __init__(self, x, method):
        self.x = x
        self.late_only = method == "Late scan lazy"
        self.finance = x.task in FIN
        self.need = x.g.copy()
        self.best_need = x.g.copy()
        tie = tie_keys(x.N)
        top = -np.ones(x.N)
        if self.late_only:
            keys = [(-x.s[:, -1], top)]
        else:
            if x.M != 3:
                raise ValueError("CLEAR-Recover and CLEAR-Rank use three cached stages")
            agree = agreement(x, 0, 1).astype(bool)
            self.local_rank = np.argsort(np.lexsort((tie, ~agree, -x.s[:, 1])))
            self.local_need = x.g.copy()
            if self.finance:
                self.local_need[:, 1] = x.loss[:, 2, 1]
            if method == "CLEAR-Recover":
                self.grid = Grid(x)
                keys = [(-np.round(x.s[:, -1] + .05*x.e, 12), top - .05)]
            else:
                self.grid = LocalGrid(x, agree, tie)
                keys = [(-x.s[:, 2], top)]
                if self.finance:
                    self.need[:, 1] = x.loss[:, 3, 1]
                    self.best_need[:, 1] = 0
                    keys.append((self.need[:, 1], np.zeros(x.N)))
                keys += [(-agreement(x, 1, 2), top), (-x.s[:, 1], -x.s[:, 1]),
                         (-x.e, top), (-x.s[:, 0], -x.s[:, 0])]
        self.rank, self.best = paired_ranks([*keys, (tie, tie)])

    def run(self, S, b):
        x = self.x
        if self.late_only:
            audit = membership(x.N, S)
            out = Decision(np.zeros(x.N, np.int8), audit.copy())
            self._fill(out, S, np.flatnonzero(~audit), b, True, True)
            return out
        w = Window(self.grid, S, b)
        out = w.pass1()
        pool = w.agree & (w.last == 0) & (w.p1[w.I] == 0)
        closers = np.unique(w.d[pool])
        for d in closers:
            group = np.flatnonzero(pool & (w.d == d))
            rows = w.I[group]
            deferred = S[self.grid.actions(d, S) == 0]
            empty = w.end[group] == 0
            late = empty | (self.grid.keys[rows, 3] == w.first[group])
            local = empty | (self.grid.keys[rows, 2] == w.first[group])
            self._fill(out, deferred, rows, b-w.C[d], late, local)
        out.info["closers"] = len(closers)
        return out

    def _fill(self, out, audit, rows, balance, late_ok, local_ok):
        x = self.x
        primary = scan(x, audit, self.rank, balance, x.M, need=self.need)
        # Only audited predecessors can debit the balance. A failed optimistic
        # check is conclusive without the candidate's late answer or score.
        possible = admits(primary, self.best, rows, self.best_need)
        out.called[rows[possible]] = True
        accepted = np.zeros(len(rows), bool)
        accepted[possible] = admits(primary, self.rank, rows[possible], self.need)
        out.action[rows[accepted & late_ok]] = x.M
        if self.late_only or not self.finance:
            return
        # Retry only actual scan rejections. A prefix mismatch after admission
        # cannot be retried since its augmented-audit reference already answered.
        rest = primary[1][-1]
        retry = ~accepted & local_ok & (self.local_need[rows, 1] == 0)
        if rest[0] == 0 or not retry.any():
            return
        rejected = ~admits(primary, self.rank, audit, self.need)
        candidates = audit[rejected & (self.local_need[audit, 1] == 0)]
        secondary = scan(x, candidates, self.local_rank, rest, 2, need=self.local_need)
        ids = rows[retry]
        out.action[ids[admits(secondary, self.local_rank, ids, self.local_need)]] = 2
