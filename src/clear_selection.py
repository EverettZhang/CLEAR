"""CLEAR with a single nested list of local proposals. No fitted parameters."""
from dataclasses import dataclass, replace

import numpy as np

from .clear_plus import (ClearPlusRouter, SPECS, _local_valid, _obs_a_fin,
                         _agnews_obs_ab_bool, compute_need, sym_skew_guard)
from .core import Grid
from .recovery import agreement


@dataclass(frozen=True)
class Recipe:
    gate: str
    cap: str
    cost: bool
    recovery: str
    order: str = "s1_logodds"


def candidates():
    # A simple window + one residual scan, then two alternative recovery orders.
    for gate in ("consensus", "gap", "specialist"):
        for cost in (False, True):
            for cap in ("share", "half"):
                yield Recipe(gate, cap, cost, "single")
            for cap in ("one", "share", "half"):
                yield Recipe(gate, cap, cost, "late_first")
            yield Recipe(gate, "share", cost, "local_first")
            yield Recipe(gate, "share", cost, "late_first", "s5_signfix_lex")


def local_list(x, margin, tie, recipe):
    """At most one offer per item. The last stage is invisible here."""
    j = x.M - 2
    s = x.s[:, j]
    valid = _local_valid(x, j) & (_obs_a_fin(x, j) == 0) & ~_agnews_obs_ab_bool(x, j)
    unanimous = s == 1
    if x.M == 3:
        same = agreement(x, 0, 1).astype(bool) & _local_valid(x, 0)
        partner = x.s[:, 0]
        # A dissenting, uncertain first model can be overruled. A confident
        # disagreement is passed downstream unless the specialist rule is used.
        if recipe.gate == "consensus":
            accept = same & (s >= .8) & (partner >= .6) & (s + partner >= 1.6)
        elif recipe.gate == "gap":
            accept = (same & (s >= .8) & (partner >= .6)) | (unanimous & (partner <= .6))
        else:
            accept = unanimous | (same & (s >= .8) & (partner >= .8))
        support = np.where(same, partner, -partner)
    else:
        same = np.zeros(x.N, bool)
        support = np.zeros(x.N)
        accept = unanimous
    keep, _ = sym_skew_guard(x, 2.)
    eligible = valid & accept & keep
    # Cost is a tie break within evidence strata. Never inspect late usage.
    length = x.tok[:, j, 0].astype(float) if recipe.cost else np.zeros(x.N)
    ids = np.lexsort((tie, -length, -margin[:, j], -support, -s, ~same))
    return ids[eligible[ids]], j + 1


class PrefixGrid(Grid):
    def __init__(self, x, margin, tie, recipe):
        self.x = x
        ids, route = local_list(x, margin, tie, recipe)
        rank = np.full(x.N, x.N)
        rank[ids] = np.arange(len(ids))
        # Include short prefixes as well as the regular coverage quantiles.
        cuts = np.unique(np.r_[np.linspace(0, len(ids), 22).round().astype(int),
                               np.arange(1, min(len(ids), 4)+1)])[::-1]
        self.table = (route * (rank < cuts[:, None])).astype(np.int8)
        self.t = np.arange(len(cuts))
        self.u = np.full(len(cuts), np.inf)
        # The algorithm compares route identities only, never cross-route losses.
        self.keys = np.broadcast_to(np.arange(x.M+1), (x.N, x.M+1))
        self.tables = None

    def actions(self, k, rows, x=None):
        return self.table[k, rows]


class SelectedRouter(ClearPlusRouter):
    """A nested local window followed by a scan over its residual audit."""
    def __init__(self, x, margin, recipe):
        phases = {"single": ("Mr",), "late_first": ("M1", "L1", "Mr"),
                  "local_first": ("L1", "M1", "Mr")}
        spec = replace(SPECS["CLEAR-Pro"], name="Nested CLEAR", kind="scan",
                       order_kind=recipe.order, gr_passes=phases[recipe.recovery],
                       grid_kind="nested", prune_ghost=False, joint_mode="none")
        super().__init__(x, sample_margin=margin, spec=spec)
        self.recipe = recipe
        self.grid = PrefixGrid(x, margin, self.tie, recipe)
        self.maxima = np.zeros_like(x.loss)
        # Per-route observable bounds. No need to enumerate joint outcomes.
        for q in range(1, x.M+1):
            self.maxima[:, q] = compute_need(x, q, use_obsA_fin=True, use_obsAB_ag=True,
                                              filter_invalid=False)[0]

    def _get_grid_and_cap1(self, b):
        key = tuple(b)
        if key not in self._cap1_cache:
            count = (self.grid.table != 0).sum(axis=1)
            cap = np.broadcast_to(b, (len(count), len(b))).copy()
            if self.recipe.cap == "one":
                units = 1
            elif self.recipe.cap == "half":
                units = max(1, int(b[0]) // 2)
            else:
                units = np.maximum(1, (b[0]*count) // self.x.N)
            # An empty prefix costs nothing. A positive prefix can use one
            # existing credit even when its proportional share rounds to zero.
            cap[:, 0] = np.where(count, np.minimum(b[0], units), 0)
            self._cap1_cache[key] = (self.grid, cap, None)
        return self._cap1_cache[key]
