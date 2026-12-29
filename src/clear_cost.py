"""Cost-oriented routing on the unchanged CLEAR-Bal grid and budgets."""
from dataclasses import replace
import numpy as np

from .clear_plus import ClearPlusRouter, SPECS, _build_gr_ledgers
from .core import Decision, membership
from .recovery import admits


class CostRouter(ClearPlusRouter):
    def __init__(self, x, margin, *, reserve=None):
        # The two new rules use exactly the same first pass and caps.
        super().__init__(x, sample_margin=margin, spec=replace(
            SPECS["CLEAR-Pro-Bal"], joint_mode="none"))
        late, local, rest = self.gr_passes_cfg
        same = self.grid.keys[:, 1] == self.grid.keys[:, x.M-1]
        # With one local model its unanimous proposal has no competing local route.
        easy = local["elig"] & same
        # Reserve is a condition for early admission, never a debit.
        # Retest deferred locals after the late gate with no reserve.
        need = local["need"]
        if reserve is not None:
            need = need + (need > 0) * reserve
        self.gr_passes_cfg = [dict(local, code="L0", elig=easy, need=need), late, local, rest]
        # All features exist before the late call. No historical test labels.
        length = np.log1p(x.tok[:, -2, 0].astype(float))
        self.features = np.column_stack((x.s[:, :-1], same, local["elig"],
                                         x.g[:, 1:], length))

    def audit_yields(self, S, b):
        """Replay the reference on S. Estimate which potential calls lead to release."""
        grid, caps, _ = self._get_grid_and_cap1(b)
        costs = grid.counts(S)
        k = np.flatnonzero((costs <= caps).all(axis=1))[0]
        pending = S[grid.table[k, S] == 0]
        ledgers = _build_gr_ledgers(self.x, pending, b-costs[k], self.gr_passes_cfg)
        gain = np.zeros(self.x.N, bool)
        for j, (p, pool) in enumerate(zip(self.gr_passes_cfg, ledgers)):
            if j == 1:
                candidates = pending[admits(pool, p["best_rank"], pending, p["best_need"])]
            ok = p["elig"][pending] & admits(pool, p["rank"], pending, p["need"])
            if j > 0:
                gain[pending[ok]] = True
            pending = pending[~ok]
        return candidates, gain

    def forecast(self, S, b, rows):
        sample, gain = self.audit_yields(S, b)
        f = self.features
        # Distance to audited neighbors only. Fixed square-root neighborhood.
        dist = np.zeros((len(rows), len(S)))
        for col in f.T:
            dist += (col[rows, None] - col[S])**2
        def nearest(d):
            k = int(np.ceil(np.sqrt(d.shape[1])))
            return np.argpartition(d, k-1, axis=1)[:, :k]
        label = self.x.tok[S, -1].sum(1)
        cost = label[nearest(dist)].mean(1)
        if not len(sample):
            return np.ones(len(rows)), cost
        e = np.isin(S, sample)
        y = gain[S[e]]
        nbr = y[nearest(dist[:, e])]
        # One observation of shrinkage toward the global audit rate.
        prior = (y.sum()+1)/(len(y)+2)
        prob = (nbr.sum(1) + prior)/(nbr.shape[1]+1)
        return prob, cost

    def allocate(self, S, b, candidates, retention=0.90):
        """Minimum forecast cost fractional cover, rounded up at one call."""
        rows = np.flatnonzero(candidates & ~membership(self.x.N, S))
        prob, cost = self.forecast(S, b, rows)
        order = np.lexsort((self.tie[rows], cost / prob))
        size = int(np.searchsorted(np.cumsum(prob[order]), retention*prob.sum())+1) if len(rows) else 0
        keep = np.zeros(self.x.N, bool)
        keep[S] = True
        keep[rows[order[:size]]] = True
        return keep, rows, cost

    @staticmethod
    def restrict(full, keep):
        # Rejection means human review even if the later scan could return a local answer.
        action = np.where(full.called & ~keep, 0, full.action)
        return Decision(action, full.called & keep, full.p1)

    def plan_pro(self, S, b, retention=0.90):
        """Call on a batch with late outputs visible only for the audit."""
        candidates = self.run(S, b).called
        return self.allocate(S, b, candidates, retention)[0]

    def resolve_pro(self, S, b, keep):
        """Call on a batch with late outputs visible only for keep."""
        return self.restrict(self.run(S, b), keep)
