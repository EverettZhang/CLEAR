"""Local-first and CLEAR-Balance share a grid, four gates, and one audit scan."""

import numpy as np

from .core import Decision, Grid, membership, scan, tie_keys
from .scoring import FIN, SAMPLES, bonus, canonical


def agreement(x, left, right):
    return np.array([bonus(x.task, p, q) for p, q in x.pred[:, [left, right]]])


def paired_ranks(keys):
    """Position of each real key and its best possible key in one total order."""
    merged = [np.r_[v, best] for v, best in keys]
    order = np.lexsort(tuple(merged[::-1]))
    return np.argsort(order).reshape(2, -1)


def admits(pool, ranks, rows, need):
    positions, ledger = pool
    before = ledger[np.searchsorted(positions, ranks[rows])]
    return (before >= need[rows]).all(axis=1)


def observable_bounds(x):
    """Upper bounds per action and an optimistic bound before seeing the late model."""
    bounds = np.zeros_like(x.loss)
    bounds[:, 1:] = x.g[:, None]
    best = x.g.copy()
    if x.task in FIN:
        bounds[:, 1:, 1] = x.loss[:, 1:, 1]  # calculation status is visible in the answer
        best[:, 1] = 0
    if x.task == "AGNews":
        bounds[:, 1:, 1] *= x.pred == "Sports"
        bounds[:, 1:, 2] *= x.pred == "Business"
        best[:, 1:] = 0
    return bounds, best


def unanimous(x, j, need):
    valid = np.array([bool(str(p).strip()) for p in x.pred[:, j]])
    if x.task in FIN:
        valid &= np.array([canonical(x.task, p) is not None for p in x.pred[:, j]])
        valid &= need[:, 1] == 0
    if x.task == "AGNews":
        valid &= (need[:, 1:] == 0).all(1)
    return valid & (x.s[:, j] == 1.0)


class LocalGrid(Grid):
    def __init__(self, x, tie, eligible):
        self.x = x
        self.keys = x.equivalence()
        same = self.keys[:, 1] == self.keys[:, x.M - 1]
        exits = []
        for j, size in enumerate((13, 9) if x.M == 3 else (22,)):
            order = np.lexsort((tie, -x.s[:, 1 - j])) if x.M == 3 else np.argsort(tie)
            ids = order[(eligible[j] & same)[order]]
            rank = np.full(x.N, x.N)
            rank[ids] = np.arange(len(ids))
            cuts = np.unique(np.linspace(0, len(ids), size).round().astype(int))
            exits.append(rank < cuts[:, None])
        if x.M == 3:
            actions = np.where(exits[0][:, None], 1, 2 * exits[1][None, :]).reshape(-1, x.N)
        else:
            actions = exits[0].astype(np.int8)
        tokens = (actions > 0) @ np.maximum(1, x.tok[:, 0, 0])
        order = np.lexsort((-tokens, -(actions == 1).sum(1), -(actions > 0).sum(1)))
        self.table = actions[order].astype(np.int8)
        self.t = np.arange(len(order))
        assert not self.table[-1].any()

    def actions(self, k, rows):
        return self.table[k, rows]


def audit_records(x, deferred, residual, gates):
    records = []
    for gate in gates:
        candidates = deferred[gate["elig"][deferred]]
        record = scan(x, candidates, gate["rank"], residual, gate["q"], need=gate["need"])
        records.append(record)
        # A zero-loss admission also removes the item from later gates.
        taken = gate["elig"][deferred] & admits(record, gate["rank"], deferred, gate["need"])
        deferred = deferred[~taken]
        residual = record[1][-1]
    return records


class LocalRouter:
    def __init__(self, x, margin):
        self.x = x
        self.tie = tie = tie_keys(x.N)
        self.maxima, best_need = observable_bounds(x)
        eligible = [unanimous(x, j, self.maxima[:, j + 1]) for j in range(x.M)]
        self.grid = grid = LocalGrid(x, tie, eligible)
        need = self.maxima[:, x.M]
        valid = np.array([bool(str(p).strip()) for p in x.pred[:, -1]])
        q = (SAMPLES * x.s + 0.5) / (SAMPLES + 1)
        t = np.log(q / (1 - q))
        score = t[:, -1].copy()
        q_max = (SAMPLES + 0.5) / (SAMPLES + 1)
        best = np.full(x.N, np.log(q_max / (1 - q_max)))
        for j in range(x.M - 1):
            w = x.s[:, j].mean()
            positive = np.maximum(t[:, j], 0.0)
            score += w * (agreement(x, j, x.M - 1) - 0.2) * positive
            best += w * 0.8 * positive
        zero = np.zeros(x.N)
        trace = need[:, 1] if x.task in FIN else zero
        rank, optimistic = paired_ranks(
            [(trace, zero), (-score, -best), (-margin[:, -1], -np.ones(x.N)), (tie, tie)]
        )
        late = dict(
            q=x.M,
            is_late=True,
            rank=rank,
            best_rank=optimistic,
            need=need,
            best_need=best_need,
            elig=eligible[-1],
        )
        rest = dict(late, elig=valid)
        same = grid.keys[:, 1] == grid.keys[:, x.M - 1]
        local_keys = [tie, -margin[:, -2]]
        if x.M == 3:
            local_keys.extend([-x.s[:, 0], ~agreement(x, 0, 1).astype(bool)])
        local = dict(
            q=x.M - 1,
            is_late=False,
            rank=np.argsort(np.lexsort(tuple(local_keys))),
            need=self.maxima[:, x.M - 1],
            elig=eligible[-2],
        )
        early = dict(local, elig=local["elig"] & same)
        self.gates = [early, late, local, rest]  # L0, M1, L1, Mr
        self.features = np.column_stack(
            (x.s[:, :-1], same, local["elig"], x.g[:, 1:], np.log1p(x.tok[:, -2, 0].astype(float)))
        )
        self.caps = {}

    def balance_gates(
        self, audit_size, *, all_exposed=False, length_weight=1.0, smooth=True, ignore_dissent=False
    ):
        """Change only L0's admission requirement. Debits still use the observed loss."""
        x = self.x
        early = self.gates[0]
        dissent = np.rint(SAMPLES * (1 - x.s[:, :-1])).sum(1)
        if ignore_dissent:
            dissent[:] = 0
        uncertainty = (smooth + dissent) / (SAMPLES * (x.M - 1) + smooth)
        length = x.tok[:, -2, 0].astype(float)
        value = 1 + length_weight * length / length.mean()
        # Expected number of exposed items in a uniform augmented audit containing i.
        # This is a read-only admission condition. Charge actual losses only.
        h = early["need"].astype(np.int64)
        exposure = 1 + audit_size * (x.g.sum(0) - x.g) / (x.N - 1)
        if all_exposed:
            exposure = audit_size + 1
        units = np.ceil(exposure * (uncertainty / value)[:, None]).astype(np.int64)
        return [dict(early, need=h * np.maximum(1, units)), *self.gates[1:]]

    def limits(self, b, mode="default"):
        key = (*b, mode)
        if key not in self.caps:
            table = self.grid.table
            cap = np.tile(b // 2, (len(table), 1))
            size = (table != 0).sum(1)
            cap[:, 0] = np.minimum(cap[:, 0], 3 * b[0] * size // (4 * self.x.N))
            if mode == "full":
                cap[:] = b
            bounds = self.maxima[np.arange(self.x.N), table]
            keep = ((table != 0) & (bounds <= cap[:, None]).all(2)).any(1)
            if mode == "review":
                keep[:] = False
            keep[-1] = True
            self.caps[key] = cap, keep
        return self.caps[key]

    def window(self, S, b, counts, mode="default"):
        x, grid = self.x, self.grid
        cap, keep = self.limits(b, mode)
        F = np.flatnonzero(keep & (counts <= cap).all(1))
        pending = np.flatnonzero(~membership(x.N, S))
        prefix = grid.keys[np.arange(x.N), grid.table[F[0]]]
        first = np.zeros(x.N, np.int8)
        groups = []
        for k in F:
            if not len(pending):
                break
            a = grid.table[k, pending]
            closed = (self.maxima[pending, a] <= cap[k] - counts[k]).all(1)
            first[pending[closed]] = a[closed]
            rows = pending[a == 0]
            if len(rows):
                groups.append((rows, S[grid.table[k, S] == 0], b - counts[k]))
            pending = pending[~closed]
        return first, prefix, groups

    def run_window(self, S, window, passes=None, prune=True):
        first, prefix, groups = window
        action, called = first.copy(), membership(self.x.N, S)
        passes = self.gates if passes is None else passes
        records = []
        for rows, deferred, balance in groups:
            pools = audit_records(self.x, deferred, balance, passes)
            records.append(pools)
            for gate, pool in zip(passes, pools):
                if not len(rows):
                    break
                if gate["is_late"]:
                    if prune:
                        rows = rows[admits(pool, gate["best_rank"], rows, gate["best_need"])]
                    called[rows] = True
                fit = gate["elig"][rows] & admits(pool, gate["rank"], rows, gate["need"])
                hit = rows[fit]
                q = gate["q"]
                ok = (prefix[hit] == 0) | (prefix[hit] == self.grid.keys[hit, q])
                action[hit[ok]] = q
                rows = rows[~fit]  # a conflict ends this query at its first admission
        return Decision(action, called, info=dict(records=records, window=window))

    def run(self, S, b, counts=None):
        if counts is None:
            counts = self.grid.counts(S)
        return self.run_window(S, self.window(S, b, counts))

    def audit_yields(self, S, b):
        """Replay the reference on S. Estimate which potential calls lead to release."""
        grid = self.grid
        caps, keep = self.limits(b)
        costs = grid.counts(S)
        k = np.flatnonzero(keep & (costs <= caps).all(axis=1))[0]
        pending = S[grid.table[k, S] == 0]
        ledgers = audit_records(self.x, pending, b - costs[k], self.gates)
        gain = np.zeros(self.x.N, bool)
        for j, (p, pool) in enumerate(zip(self.gates, ledgers)):
            if j == 1:
                candidates = pending[admits(pool, p["best_rank"], pending, p["best_need"])]
            ok = p["elig"][pending] & admits(pool, p["rank"], pending, p["need"])
            if j > 0:
                gain[pending[ok]] = True
            pending = pending[~ok]
        return candidates, gain

    def neighbor_yields(self, S, b, rows):
        sample, gain = self.audit_yields(S, b)
        f = self.features
        # Distance to audited neighbors only. Fixed square-root neighborhood.
        dist = np.zeros((len(rows), len(S)))
        for col in f.T:
            dist += (col[rows, None] - col[S]) ** 2

        def nearest(d):
            k = int(np.ceil(np.sqrt(d.shape[1])))
            return np.argsort(d, axis=1, kind="stable")[:, :k]

        if not len(sample):
            return np.ones(len(rows))
        e = np.isin(S, sample)
        y = gain[S[e]]
        nbr = y[nearest(dist[:, e])]
        # One observation of shrinkage toward the global audit rate.
        prior = (y.sum() + 1) / (len(y) + 2)
        prob = (nbr.sum(1) + prior) / (nbr.shape[1] + 1)
        return prob

    @staticmethod
    def restrict(full, keep):
        # Rejection means human review even if the later scan could return a local answer.
        action = np.where(full.called & ~keep, 0, full.action)
        return Decision(action, full.called & keep)
