"""Algorithms 1–3. Only counts and admitted audit rows can consume labels."""
from dataclasses import dataclass, field
from decimal import Decimal
from itertools import product
import numpy as np
from .scoring import CLASSES, FIN, JOINT_TASKS, canonical, financial_patterns, grade

CAPS = (.10, .03, .03)


def budget(n, u=CAPS, multiplier="1", pad=1):
    return np.array([int(Decimal(str(v)) * (n + pad) * Decimal(multiplier)) for v in u])


@dataclass
class Batch:
    task: str
    s: np.ndarray                # N × M
    g: np.ndarray                # N × R
    loss: np.ndarray             # N × (M+1) × R, review at 0
    e: np.ndarray                # ordered agreement bonus
    pred: np.ndarray             # N × M
    tok: np.ndarray              # N × M × 2, main input and output
    gold: np.ndarray
    ids: np.ndarray

    @property
    def N(self):
        return len(self.s)

    @property
    def M(self):
        return self.s.shape[1]

    def subset(self, idx):
        return Batch(self.task, *(v[idx] for v in
                     (self.s, self.g, self.loss, self.e, self.pred, self.tok, self.gold, self.ids)))

    def equivalence(self, mode="sound"):
        keys = np.zeros((self.N, self.M+1), np.int8)
        for i, predictions in enumerate(self.pred):
            classes = {}
            for j, p in enumerate(predictions, 1):
                key = canonical(self.task, p)
                if mode == "string":
                    key = (key, str(p))
                if self.task in FIN:
                    key = (key, int(self.loss[i, j, 1]))  # observable, never E or B
                keys[i, j] = j if mode == "route" else classes.setdefault(key, j)
        return keys


def tie_keys(N):
    return np.random.default_rng(2026).random(N)


def priority(x, gamma=.05, order="bonus", indexed=False):
    tie = np.arange(x.N) if indexed else tie_keys(x.N)
    values = {"bonus": np.round(x.s[:, -1]+gamma*x.e, 12), "late": x.s[:, -1],
              "s1": x.s[:, 0], "ascending": -x.s[:, -1], "random": np.zeros(x.N)}
    return np.lexsort((tie, -values[order]))


class Grid:
    """Independent switching cutoffs followed by a monotone late cutoff."""
    def __init__(self, x, sizes=None, order="cost", equiv="sound"):
        self.x = x
        sizes = sizes or ((13, 9, 9) if x.M == 3 else (16, 22))
        self.tracks = int(np.prod(sizes[:-1]))
        axes = []
        for j, m in enumerate(sizes):
            levels = np.linspace(0, 1, m-1)
            axis = levels if j == x.M-1 else np.unique(np.quantile(x.s[:, j], levels, method="linear"))
            axes.append(np.r_[axis, np.inf])
        self.shape = tuple(map(len, axes))
        cuts = np.array(list(product(*axes)))
        # 1 + (1-p1) * (10 + (1-p2) * (100 + 1000*phi(t3))).
        cost = 10**x.M * np.minimum(1, cuts[:, -1])
        cost += 10**(x.M-1)
        for j in reversed(range(x.M-1)):
            below = np.searchsorted(np.sort(x.s[:, j]), cuts[:, j])/x.N
            cost = 10**j + below*cost
        if order == "random":
            idx = np.r_[np.random.default_rng(2026).permutation(len(cuts)-1), len(cuts)-1]
        else:
            key = {"cost": cost.round(12), "diagonal": cuts.sum(axis=1),
                   "row": np.zeros(len(cuts))}[order]
            idx = np.lexsort((*cuts.T[::-1], key))
        self.cuts = cuts[idx]
        self.t, self.u = self.cuts[:, 0], self.cuts[:, -1]
        self.position = np.argsort(idx).reshape(-1, self.shape[-1])
        self.keys = x.equivalence(equiv)
        self.tables = None

    def actions(self, k, rows, x=None):
        x = self.x if x is None else x
        a = np.where(x.s[rows, -1] >= self.u[k], x.M, 0).astype(np.int8)
        for j in reversed(range(x.M-1)):
            a = np.where(x.s[rows, j] >= self.cuts[k, j], j+1, a)
        return a

    def losses(self, rows):
        return self.x.loss[rows, self.actions(np.arange(len(self.t))[:, None], rows)]

    def joint_tables(self):
        if self.tables is None:
            x = self.x
            if x.task in FIN:
                # Pad shorter lists with the feasible all-wrong pattern. Only
                # trace status A and the input mask are known about each item.
                tables = np.zeros((2**x.M, *x.loss.shape), dtype=np.int8)
                tables[:, :, 1:, 0] = 1
                tables[:, :, 1:, 1] = x.loss[:, 1:, 1]
                for i, pred in enumerate(x.pred):
                    patterns = financial_patterns(pred)
                    tables[:len(patterns), i, 1:, 0] = patterns
                tables[:, :, 1:, 2] = tables[:, :, 1:, 0]*x.g[:, 2, None]
                self.tables = tables
                return tables
            if x.task not in CLASSES:
                raise ValueError("Joint requires financial QA or classification")
            self.tables = np.zeros((len(CLASSES[x.task]), *x.loss.shape), dtype=np.int8)
            for k, y in enumerate(CLASSES[x.task]):
                for i, pred in enumerate(x.pred):
                    for j, p in enumerate(pred, 1):
                        self.tables[k, i, j] = grade(x.task, p, y, *x.g[i, 1:])
        return self.tables

    def counts(self, S):
        # Stream the audit only. No policy-by-batch loss table.
        counts = np.zeros((len(self.t), self.x.g.shape[1]), np.int32)
        for start in range(0, len(S), 64):
            counts += self.losses(S[start:start+64]).sum(axis=1, dtype=np.int32)
        return counts


@dataclass
class Decision:
    action: np.ndarray
    called: np.ndarray             # actual last-stage need under lazy replay
    p1: np.ndarray | None = None
    widths: np.ndarray | None = None
    spent: np.ndarray | None = None
    trip: bool | None = None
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
    ledger = np.empty((len(audited)+1, len(balance)), dtype=np.int64)
    ledger[0] = balance
    for j, h in enumerate(audited):
        ledger[j+1] = ledger[j]
        if (ledger[j] >= need[h]).all():
            ledger[j+1] -= x.loss[h, q]
    # Only a nonzero debit changes the answer to a later query.
    changed = (ledger[1:] != ledger[:-1]).any(axis=1)
    return rank[audited[changed]], ledger[np.r_[True, changed]]


class Window:
    """Walk feasible policies until the first conflict, defer or unanimous stop."""
    def __init__(self, grid, S, b=None, *, counts=None, reserve=0, q=None, gamma=.05,
                 order="bonus", tight=False, split="shared", bypass=False, original=None):
        self.grid = grid
        x = self.x = grid.x
        self.S = np.asarray(S, int)
        audited = membership(x.N, self.S)
        self.I = I = np.flatnonzero(~audited)
        self.b = b = budget(len(S)) if b is None else np.asarray(b)
        self.q = x.M if q is None else q
        self.rank = np.argsort(priority(x, gamma, order)) if original is None else original.rank
        self.reserve, self.split = reserve, split
        self.C = grid.counts(self.S) if counts is None else counts
        cap = b//2 if split == "half" else b
        self.F = F = np.flatnonzero((self.C <= cap).all(axis=1))
        self.slack = cap-self.C[F]
        self.maxima = grid.joint_tables().max(axis=0) if tight else None
        self.called = audited.copy()
        self.first = grid.keys[I, grid.actions(F[0], I)]
        self.agree = np.ones(len(I), bool)
        self.end = np.zeros(len(I), int)
        self.last = np.zeros(len(I), np.int8)
        self.recovery = None
        self.p1 = np.zeros(x.N, np.int8)
        if original is not None:
            previous = original.pass2()
            self.called |= previous.called
            self.p1[:] = previous.action
        pending = np.flatnonzero(self.p1[I] == 0)
        self._walk(pending, bypass=bypass)
        self.p1[I[pending]] = np.where(self.agree[pending], self.last[pending], 0)
        self.z = np.zeros(len(I), np.int8)
        self.pools = {}
        self.base = None

    def _walk(self, pending, *, rebuild=False, bypass=False):
        x = self.x
        for pos, k in enumerate(self.F):
            if not len(pending):
                break
            rows = self.I[pending]
            a = self.grid.actions(k, rows)
            need = x.g[rows] if self.maxima is None else self.maxima[rows, a]
            stop = (a == 0) | (need <= self.slack[pos]).all(axis=1) | bypass
            if not rebuild:
                self.called[rows] |= np.isfinite(self.grid.u[k]) & ((a == x.M) | (a == 0))
                conflict = (a != 0) & (self.grid.keys[rows, a] != self.first[pending])
                self.agree[pending[conflict]] = False
                stop |= conflict
            self.end[pending[stop]] = pos
            self.last[pending[stop]] = a[stop]
            pending = pending[~stop]
        self.d = self.F[self.end]

    def widths(self):
        # Reopen conflicting prefixes only for Joint or the window diagnostic.
        self._walk(np.flatnonzero(~self.agree), rebuild=True)
        return self.end+1

    def _scan(self, choose):
        for d in np.unique(self.d[choose]):
            group = np.flatnonzero(choose & (self.d == d))
            cost = self.C[d]
            residual = {"shared": self.b-cost, "half": self.b-self.b//2,
                        "separate": self.b}[self.split]
            if d not in self.pools:
                deferred = self.S[self.grid.actions(d, self.S) == 0]
                self.pools[d] = scan(self.x, deferred, self.rank,
                                     np.maximum(0, residual-self.reserve), self.q)
            ranks, ledger = self.pools[d]
            rows = self.I[group]
            before = ledger[np.searchsorted(ranks, self.rank[rows])]
            yes = (before >= self.x.g[rows]).all(axis=1)
            self.z[group[yes]] = self.q

    def pass1(self):
        return Decision(self.p1.copy(), self.called.copy(), self.p1, self.end+1)

    def pass2(self):
        if self.base is not None:
            return self.base
        pool = self.agree & (self.last == 0) & (self.p1[self.I] == 0)
        self._scan(pool)
        valid = (self.end == 0) | (self.grid.keys[self.I, self.q] == self.first)
        out = self.pass1()
        out.called[self.I[pool]] = True
        accept = pool & valid
        out.action[self.I[accept]] = self.z[accept]
        out.info["closers"] = len(self.pools)
        self.base = out
        return out

    def tight(self):
        base = self.pass2()
        if self.x.task not in JOINT_TASKS or self.maxima is not None:
            return base
        if self.recovery is None:
            self.recovery = Window(self.grid, self.S, self.b, counts=self.C, tight=True,
                                   reserve=self.reserve, q=self.q, split=self.split, original=self)
            d = self.recovery.pass2()
            d.p1 = base.p1
            d.info["closers"] = len(self.pools.keys() | self.recovery.pools.keys())
        return self.recovery.pass2()

    def joint(self):
        base = self.tight()
        if self.x.task not in JOINT_TASKS:
            return base
        window = self.recovery or self
        out = window._recover_joint(base)
        out.info["closers"] = len(self.pools.keys() | window.pools.keys())
        return out

    def _recover_joint(self, base):
        x = self.x
        unresolved = base.action[self.I] == 0
        self.widths()
        self._scan(unresolved & (self.last == 0))
        J = np.flatnonzero(unresolved)
        I = self.I[J]
        allowed = np.ones((len(J), x.M), bool)
        for table in self.grid.joint_tables():
            pending = np.arange(len(I))
            for pos, k in enumerate(self.F):
                if not len(pending):
                    break
                rows = I[pending]
                a = self.grid.actions(k, rows)
                win = (table[rows, a] <= self.slack[pos]).all(axis=1)
                idx = pending[win]
                z = np.where(a[win] == 0, self.z[J[idx]], a[win])
                allowed[idx] &= (table[I[idx], 1:] <= table[I[idx], z][:, None]).all(axis=2)
                pending = pending[~win]
        out = Decision(base.action.copy(), base.called.copy(), base.p1, self.end+1)
        out.action[I] = np.where(allowed.any(axis=1), allowed.argmax(axis=1)+1, 0)
        out.called[I] = True
        return out


def relay(x, S, phases, *, b, alpha=.15, credit=1., prefix=False):
    """A phase is (route, ordered rows, optional admission cap, charge credit?)."""
    audit = membership(x.N, S)
    admitted = np.zeros(x.N, bool)
    called = np.zeros(x.N, bool)
    action = np.zeros(x.N, np.int8)
    spent = np.zeros_like(b)
    tripped = False
    early_actions = None
    for route, candidates, limit, gate in phases:
        rows = candidates[~admitted[candidates]]
        if route == x.M:
            called[rows] = True
        cap = b if limit is None else limit(spent.copy())
        # Within a phase state changes only at audited admissions.
        start = 0
        for pos in np.r_[np.flatnonzero(audit[rows]), len(rows)]:
            if start == len(rows):
                break
            if gate and credit < 1-alpha-1e-12:
                tripped |= route == 1
                break
            block = rows[start:pos+1]
            need = np.ones_like(x.g[block]) if prefix else x.g[block]
            eligible = (need <= cap-spent).all(axis=1)
            if prefix and not eligible.all():
                eligible[np.argmin(eligible):] = False
            take = block[eligible]
            admitted[take] = True
            action[take] = route
            if pos < len(rows) and eligible[-1]:
                h = rows[pos]
                spent += x.loss[h, route]
                if gate:
                    credit -= int(x.loss[h, route, 0])-alpha
                    tripped |= route == 1 and pos+1 < len(rows) and credit < 1-alpha-1e-12
            if prefix and not eligible.all():
                break
            start = pos+1
        if route == 1:
            early_actions = np.where(audit, 0, action)
    action[audit] = 0
    return Decision(action, called, p1=early_actions, spent=spent, trip=bool(tripped),
                    info={"credit": credit, "alpha": alpha})


def phased(x, S, mode="CB", b=None, *, floor=.8, rho=.7, alpha=.15, credit=None, gamma=.05,
           indexed=None):
    if mode not in ("Phased", "CB", "Q"):
        raise ValueError(mode)
    b = budget(len(S)) if b is None else b
    tau = max(floor, np.quantile(x.s[:, 0], rho))
    indexed = mode == "CB" if indexed is None else indexed
    early = priority(x, order="s1", indexed=indexed)
    early = early[x.s[early, 0] >= tau]
    late = priority(x, gamma, indexed=indexed)
    if credit is None:
        credit = 1.70 if mode == "Q" else 1.
    return relay(x, S, [(1, early, None, mode != "Phased"), (x.M, late, None, mode == "Q")],
                 b=b, credit=credit, alpha=alpha)


def route(x, S, method=None, u=CAPS):
    """One audit. Default to Rank-Balance for three stages and CLEAR otherwise."""
    b = budget(len(S), u)
    from .clear_plus import METHODS as CLEAR_PLUS_METHODS, ClearPlusRouter
    from .recovery import METHODS, Router
    if method is None:
        method = "Rank-Balance" if x.M == 3 else "CLEAR"
    if method in METHODS:
        return Router(x, method).run(S, b)
    if method in CLEAR_PLUS_METHODS:
        return ClearPlusRouter(x, method).run(S, b)
    if method in ("CLEAR-Phased", "CLEAR-CB", "CLEAR-Q"):
        return phased(x, S, method.split("-")[1], b=b)
    w = Window(Grid(x), S, b)
    return {"CLEAR": w.pass2, "CLEAR-1": w.pass1, "CLEAR+Joint": w.joint,
            "Tight": w.tight}[method]()
