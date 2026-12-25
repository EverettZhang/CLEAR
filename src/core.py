"""Algorithms 1–3. Only counts and admitted audit rows can consume labels."""
from dataclasses import dataclass, field
from decimal import Decimal
import numpy as np
from .scoring import CLASSES, FIN, canonical, grade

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
    values = {"bonus": np.round(x.s[:, -1]+gamma*x.e, 12), "s2": x.s[:, -1],
              "s1": x.s[:, 0], "ascending": -x.s[:, -1], "random": np.zeros(x.N)}
    return np.lexsort((tie, -values[order]))


class Grid:
    """M=3 extension shares t1 between the first two routes."""
    def __init__(self, x, early=15, late=21, order="cost", equiv="sound"):
        self.x = x
        self.t1 = np.r_[np.unique(np.quantile(x.s[:, 0], np.linspace(0, 1, early),
                                              method="linear")), np.inf]
        self.t2 = np.r_[np.linspace(0, 1, late), np.inf]
        t, u = np.repeat(self.t1, len(self.t2)), np.tile(self.t2, len(self.t1))
        p = (x.s[:, 0] >= t[:, None]).mean(axis=1)
        cost = np.round(1+(1-p)*(10+100*np.minimum(1, u)), 12)
        if order == "random":
            idx = np.r_[np.random.default_rng(2026).permutation(len(t)-1), len(t)-1]
        else:
            key = {"cost": cost, "diagonal": t+u, "row": np.zeros_like(t)}[order]
            idx = np.lexsort((u, t, key))
        self.t, self.u = t[idx], u[idx]
        self.position = np.argsort(idx).reshape(len(self.t1), -1)
        self.A = ((x.s[:, -1] >= self.u[:, None])*x.M).astype(np.int8)
        before = x.s[:, :-1].max(axis=1)
        self.need = (before < self.t[:, None]) & np.isfinite(self.u[:, None])
        for j in reversed(range(x.M-1)):
            self.A[x.s[:, j] >= self.t[:, None]] = j+1
        self.L = x.loss[np.arange(x.N), self.A].astype(np.int8, copy=False)
        self.keys = x.equivalence(equiv)
        self.tables = None

    def joint_tables(self):
        if self.tables is None:
            x = self.x
            if x.M != 2 or x.task not in CLASSES or x.g.shape[1] != 3:
                raise ValueError("Joint requires a two-route discrete classification batch")
            self.tables = np.zeros((len(CLASSES[x.task]), *x.loss.shape), dtype=np.int8)
            for k, y in enumerate(CLASSES[x.task]):
                for i, pred in enumerate(x.pred):
                    for j, p in enumerate(pred, 1):
                        self.tables[k, i, j] = grade(x.task, p, y, *x.g[i, 1:])
        return self.tables

    def counts(self, S):
        return self.L[:, S, :].sum(axis=1, dtype=np.int32)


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
    if S.ndim != 1 or len(S) >= N or np.any((S < 0) | (S >= N)) or len(np.unique(S)) != len(S):
        raise ValueError("Expected an ordered sample without replacement, n < N")
    mask = np.zeros(N, bool)
    mask[S] = True
    return mask


def scan(x, S, queries, rank, balance, q):
    """Replay S in order. Querying a prefix balance never changes that balance."""
    audited = S[np.argsort(rank[S])]
    ledger = np.empty((len(audited)+1, len(balance)), dtype=np.int64)
    ledger[0] = balance
    for j, h in enumerate(audited):
        ledger[j+1] = ledger[j]
        if (ledger[j] >= x.g[h]).all():
            ledger[j+1] -= x.loss[h, q]
    index = np.searchsorted(rank[audited], rank[queries])
    return (ledger[index] >= x.g[queries]).all(axis=1), ledger[-1]


class Window:
    """Cache complete windows even when Pass 1 stops early. No query gold is read."""
    def __init__(self, grid, S, b=None, *, counts=None, reserve=0, q=None, gamma=.05,
                 order="bonus", tight=False, split="shared", bypass=False):
        self.grid = grid
        x = self.x = grid.x
        self.S = np.asarray(S, int)
        audited = membership(x.N, self.S)
        self.I = I = np.flatnonzero(~audited)
        self.b = b = budget(len(S)) if b is None else np.asarray(b)
        self.q = x.M if q is None else q
        self.rank = np.argsort(priority(x, gamma, order))
        self.reserve, self.split = reserve, split
        self.C = grid.counts(self.S) if counts is None else counts
        cap = b//2 if split == "half" else b
        self.F = F = np.flatnonzero((self.C <= cap).all(axis=1))
        act = self.act = grid.A[np.ix_(F, I)]
        slack = cap-self.C[F]
        clear = np.ones_like(act, bool)
        maxima = grid.joint_tables().max(axis=0) if tight else None
        for r in range(len(cap)):
            need = x.g[I, r] if maxima is None else maxima[I, act, r]
            clear &= slack[:, r, None] >= need
        clear |= act == 0
        self.end = end = np.zeros(len(I), int) if bypass else clear.argmax(axis=0)
        self.d = F[end]
        self.last = act[end, np.arange(len(I))]
        self.first = first = grid.keys[I, act[0]]
        bad = (act != 0) & (grid.keys[I, act] != first)
        conflict = np.where(bad.any(axis=0), bad.argmax(axis=0), len(F))
        self.agree = conflict > end
        self.p1 = np.zeros(x.N, np.int8)
        self.p1[I] = np.where(self.agree, self.last, 0)
        visited = np.minimum(conflict, end)
        needs = grid.need[np.ix_(F, I)]
        self.called = audited.copy()
        self.called[I] = needs.any(axis=0) & (needs.argmax(axis=0) <= visited)
        self.z = np.zeros(len(I), np.int8)
        self.pools = set()
        self.base = None

    def _scan(self, choose):
        for d in np.unique(self.d[choose]):
            if d in self.pools:
                continue
            self.pools.add(d)
            # Also cache rejected-prefix items for Algorithm 2. No extra balance debit.
            group = np.flatnonzero((self.d == d) & (self.last == 0))
            cost = self.C[d]
            residual = {"shared": self.b-cost, "half": self.b-self.b//2,
                        "separate": self.b}[self.split]
            deferred = self.S[self.grid.A[d, self.S] == 0]
            yes, _ = scan(self.x, deferred, self.I[group], self.rank,
                          np.maximum(0, residual-self.reserve), self.q)
            self.z[group[yes]] = self.q

    def pass1(self):
        return Decision(self.p1.copy(), self.called.copy(), self.p1, self.end+1)

    def pass2(self):
        if self.base is not None:
            return self.base
        pool = self.agree & (self.last == 0)
        self._scan(pool)
        valid = (self.end == 0) | (self.grid.keys[self.I, self.q] == self.first)
        out = self.pass1()
        out.called[self.I[pool]] = True
        accept = pool & valid
        out.action[self.I[accept]] = self.z[accept]
        out.info["closers"] = len(self.pools)
        self.base = out
        return out

    def joint(self):
        base = self.pass2()
        x = self.x
        if x.task not in CLASSES:
            return base
        unresolved = base.action[self.I] == 0
        self._scan(unresolved & (self.last == 0))
        J = np.flatnonzero(unresolved)
        I = self.I[J]
        allowed = np.ones((len(J), x.M), bool)
        act = self.act[:, J]
        for table in self.grid.joint_tables():
            feasible = np.ones_like(act, bool)
            for r in range(len(self.b)):
                feasible &= table[I, act, r] <= (self.b[r]-self.C[self.F, r])[:, None]
            # Closer always qualifies. No winner after the closer can matter.
            win = act[feasible.argmax(axis=0), np.arange(len(J))]
            z = np.where(win == 0, self.z[J], win)
            allowed &= (table[I, 1:] <= table[I, z][:, None]).all(axis=2)
        out = Decision(base.action.copy(), base.called.copy(), self.p1, self.end+1)
        out.action[I] = np.where(allowed.any(axis=1), allowed.argmax(axis=1)+1, 0)
        out.called[I] = True
        out.info["closers"] = len(self.pools)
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
                    info={"credit": credit})


def phased(x, S, mode="CB", b=None, *, floor=.8, rho=.7, alpha=.15, credit=None, gamma=.05):
    if mode not in ("Phased", "CB", "Q"):
        raise ValueError(mode)
    b = budget(len(S)) if b is None else b
    tau = max(floor, np.quantile(x.s[:, 0], rho))
    early = priority(x, order="s1", indexed=mode == "CB")
    early = early[x.s[early, 0] >= tau]
    late = priority(x, gamma, indexed=mode == "CB")
    if credit is None:
        credit = 1.70 if mode == "Q" else 1.
    return relay(x, S, [(1, early, None, mode != "Phased"), (x.M, late, None, mode == "Q")],
                 b=b, credit=credit, alpha=alpha)
