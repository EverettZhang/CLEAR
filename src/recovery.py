"""Three-stage offline routing. No training, inference or changes to grading."""
import numpy as np

from .core import Decision, Grid, Window, membership, scan, tie_keys
from .scoring import CLASSES, FIN, bonus, canonical


GATES = ("Gate-Agree", "Gate-1", "Gate-0.8", "Gate-Band", "Gate-Mask",
         "Gate-Strict", "Gate-Prior", "Gate-Selective", "Gate-Local",
         "Gate-Blend", "Gate-Balance")
SCREEN = ("Late scan lazy", "CLEAR-Recover", "CLEAR-Rank", "Ranked scan",
          "Rank-Wide", "Rank-Balance", *GATES)
METHODS = (*SCREEN, "Balance scan")
PAPER = ("Rank-Balance", "CLEAR-Rank", "Balance scan", "Gate-Balance")


def balanced(x):
    """Route concentrated classes to the late scan using only local predictions."""
    keep = np.ones(x.N, bool)
    if x.task in CLASSES:
        labels = CLASSES[x.task]
        for label in labels:
            if np.all((x.pred[:, :2] == label).mean(0) > 1.1/len(labels)):
                keep &= x.pred[:, 1] != label
    return keep


def agreement(x, left, right):
    return np.array([bonus(x.task, p, q) for p, q in x.pred[:, [left, right]]])


class LocalGrid(Grid):
    """Two local exits, with the remote model reserved for the residual scan."""
    def __init__(self, x, agree, tie, method="CLEAR-Rank"):
        self.x = x
        self.keys = x.equivalence()
        exits = []
        for j, size in enumerate((13, 9)):
            eligible = agree & (x.s[:, j] == 1)
            if method == "Rank-Wide" and j == 1:
                eligible = x.s[:, 1] == 1
            if method == "Rank-Balance" and x.task in CLASSES:
                if j == 1:
                    eligible = x.s[:, 1] == 1
                eligible &= balanced(x)
            if x.task in FIN:
                eligible &= x.loss[:, j+1, 1] == 0  # observed arithmetic trace
            order = np.lexsort((tie, -x.s[:, 1-j], ~agree))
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
        if method not in METHODS:
            raise ValueError(method)
        self.gate = method in GATES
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
                raise ValueError(f"{method} needs three stages")
            agree = agreement(x, 0, 1).astype(bool)
            self.local_rank = np.argsort(np.lexsort((tie, ~agree, -x.s[:, 1])))
            self.local_need = x.g.copy()
            if self.finance:
                self.local_need[:, 1] = x.loss[:, 2, 1]
            if method == "CLEAR-Recover":
                self.grid = Grid(x)
                keys = [(-np.round(x.s[:, -1] + .05*x.e, 12), top - .05)]
            else:
                if self.gate:
                    high = x.s[:, 1] == 1
                    if method == "Gate-Agree":
                        high &= agree
                    elif method in ("Gate-Strict", "Gate-Prior"):
                        high &= agree & (x.s[:, 0] >= .8)
                    elif method in ("Gate-Blend", "Gate-Balance"):
                        if self.finance:
                            high &= agree & (x.s[:, 0] >= .4)
                        if method == "Gate-Balance":
                            high &= balanced(x)
                    elif method in ("Gate-Selective", "Gate-Local"):
                        if self.finance:
                            high &= x.s[:, 0] >= .4
                        elif x.task in CLASSES:
                            high &= agree & (x.s[:, 0] >= .8)
                    elif method == "Gate-0.8":
                        high = x.s[:, 1] >= .8
                    elif method in ("Gate-Band", "Gate-Mask"):
                        if x.task in CLASSES:
                            high |= agree & (x.s[:, 1] >= .8)
                        elif not self.finance:
                            high &= agree
                    if self.finance:
                        high &= (x.loss[:, 2, 1] == 0) & np.array(
                            [canonical(x.task, p) is not None for p in x.pred[:, 1]])
                    self.eligible = high
                    self.local_rank = np.argsort(np.lexsort((tie, -x.s[:, 0], ~agree, -x.s[:, 1])))
                else:
                    variant = "Rank-Balance" if method == "Balance scan" else method
                    self.grid = LocalGrid(x, agree, tie, variant)
                    if method in ("Ranked scan", "Balance scan"):
                        self.grid.table = self.grid.table[-1:]
                        self.grid.t, self.grid.u = self.grid.t[:1], self.grid.u[:1]
                keys = [(-x.s[:, 2], top)]
                if self.finance:
                    self.need[:, 1] = x.loss[:, 3, 1]
                    self.best_need[:, 1] = 0
                    keys.append((self.need[:, 1], np.zeros(x.N)))
                keys += [(-agreement(x, 1, 2), top), (-x.s[:, 1], -x.s[:, 1]),
                         (-x.e, top), (-x.s[:, 0], -x.s[:, 0])]
                if method == "Gate-Mask":
                    flags = x.g[:, 1:].sum(1)
                    keys.insert(0, (flags, flags))
                    self.local_rank = np.argsort(np.lexsort((self.local_rank, flags)))
                if method in ("Gate-Prior", "Gate-Local", "Gate-Blend", "Gate-Balance",
                              "Rank-Balance", "Balance scan"):
                    # A local score band is known before making any late calls.
                    band = -(x.s[:, 1] == 1).astype(int)
                    keys.insert(0, (band, band))
        self.rank, self.best = paired_ranks([*keys, (tie, tie)])

    def run(self, S, b):
        x = self.x
        if self.late_only or self.gate:
            audit = membership(x.N, S)
            out = Decision(np.zeros(x.N, np.int8), audit.copy())
            if self.gate:
                # One fixed local scan. Only admitted audit items spend the shared budget.
                pool = scan(x, S[self.eligible[S]], self.local_rank, b, 2, need=self.local_need)
                local = self.eligible & admits(pool, self.local_rank, np.arange(x.N), self.local_need)
                out.action[local & ~audit] = 2
                out.p1 = out.action.copy()
                S = S[~local[S]]
                b = pool[1][-1]
                audit |= local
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
