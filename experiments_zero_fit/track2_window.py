"""Track 2: Conflict-Free, Risk-Stratified Non-Monotone Pass-1 Windows & Asymmetric Budget Protection.

Read-only reuse of data_utils.py, engine.py, formulas.py, and src/.
Never modifies any existing file or touches seed=2027.
Strictly caps ProcessPoolExecutor at workers=4.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass, replace
import io
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback
from typing import Any

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
CODE_DIR = THIS_DIR.parent
for _p in (str(THIS_DIR), str(CODE_DIR), str(CODE_DIR / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from data_utils import (  # noqa: E402
    BatchContext,
    CLEAN_CACHE,
    EXTRACTED_DIR,
    RESULTS_DIR,
    SETTINGS,
    load_sample_stats,
    load_setting,
    make_context,
)
from engine import (  # noqa: E402
    TokenCostGrid,
    UniversalLocalGrid,
    _local_valid,
    compute_need,
    log_wealth_stop_fn,
    pair_ranks,
    run_clear,
    run_order_scan,
    scan_masked,
    verify_loo,
)
from formulas import _agree_keys, compute_cap1  # noqa: E402
from src.baselines import critical, log_wealth  # noqa: E402
from src.core import Batch, CAPS, Decision, Grid, budget, membership  # noqa: E402
from src.recovery import Router, admits  # noqa: E402
from src.scoring import FIN, JOINT_TASKS, TASKS  # noqa: E402
from suites import audits  # noqa: E402
from test_safety import flip_unaudited_labels, hide_context  # noqa: E402

OUT_DIR = RESULTS_DIR / "track2"
CKPT_DIR = OUT_DIR / "ckpt"

WORKERS = 4
SCREEN_DRAWS = 80
SCREEN_LOO_DRAWS = 5
PROMOTE_DRAWS = 200
PROMOTE_LOO_DRAWS = 10
DIAG_DRAWS_SCREEN = 10
DIAG_DRAWS_PROMOTE = 25

RHO_E_GRID: tuple[float | str, ...] = (0.5, 0.7, 0.85, "sqrt", 1.0)
RHO_TIGHT_GRID: tuple[float | str, ...] = (0.0, 0.35, 0.5, "sqrt", 1.0)

# ---------------------------------------------------------------------------
# Observable local safety helpers (zero gold, zero late-stage access)
# ---------------------------------------------------------------------------


def _obs_a_fin(x: Batch, j: int) -> np.ndarray:
    if x.task in FIN:
        return x.loss[:, j + 1, 1].astype(np.int8)
    return np.zeros(x.N, dtype=np.int8)


def _obs_ab_ag(x: Batch, j: int) -> tuple[np.ndarray, np.ndarray]:
    if x.task == "AGNews":
        pred_j = x.pred[:, j]
        oa = x.g[:, 1] * np.array([p == "Sports" for p in pred_j], dtype=np.int8)
        ob = x.g[:, 2] * np.array([p == "Business" for p in pred_j], dtype=np.int8)
        return oa, ob
    z = np.zeros(x.N, dtype=np.int8)
    return z, z


def _eff_tight_mask(x: Batch, j: int) -> np.ndarray:
    """True iff stage j (0-indexed) can incur non-zero tight risk A or B under some label.

    Strictly observable from (x.g, x.pred[:, j], FIN derivation_missing).
    Non-tight items (~eff_tight_mask) spend ONLY channel E budget and zero A/B budget!
    - FIN: obsA_fin==0 (filtered) or g_B==1 -> eff_A | eff_B
    - AGNews: obsA_ag==1 | obsB_ag==1
    - HotpotQA / SST-2: g_A==1 | g_B==1 (since both A and B have cap 0.03 <= 0.05)
    """
    if x.task in FIN:
        eff_a = _obs_a_fin(x, j)
        eff_b = x.g[:, 2]
    elif x.task == "AGNews":
        eff_a, eff_b = _obs_ab_ag(x, j)
    else:
        eff_a = x.g[:, 1]
        eff_b = x.g[:, 2]
    return (eff_a > 0) | (eff_b > 0)


def _base_local_elig(x: Batch, j: int, *, use_obs_ab: bool, min_s: float = 1.0) -> np.ndarray:
    elig = _local_valid(x, j) & (_obs_a_fin(x, j) == 0)
    if min_s >= 1.0 - 1e-12:
        elig &= x.s[:, j] == 1.0
    else:
        elig &= x.s[:, j] >= min_s - 1e-12
    if use_obs_ab:
        oa, ob = _obs_ab_ag(x, j)
        elig &= (oa == 0) & (ob == 0)
    return elig


# ---------------------------------------------------------------------------
# Breakthrough Pass-1 Grids: W1 (Conflict-Free) and W2 (Risk-Stratified 2D)
# ---------------------------------------------------------------------------


def _structural_conflict_count(grid: Grid) -> int:
    """Exact count of items i where two distinct non-zero actions in grid have different keys."""
    if not hasattr(grid, "table"):
        return -1
    tbl = grid.table  # (K, N)
    keys = grid.keys  # (N, M+1)
    N = tbl.shape[1]
    bad = 0
    for i in range(N):
        nz = np.unique(tbl[:, i])
        nz = nz[nz > 0]
        if len(nz) > 1 and len(np.unique(keys[i, nz])) > 1:
            bad += 1
    return bad


class ConflictFreeLocalGrid(Grid):
    """W1: Conflict-free mutually-exclusive LocalGrid unified for M=2 and M=3.

    Invariant: for every item i, ALL non-zero actions across the entire Pass-1 grid
    belong to the SAME strict equivalence class grid.keys[i, a].
    - M=3: stage 1 and stage 2 are both allowed ONLY when keys[i, 1] == keys[i, 2].
           Otherwise only the stronger eligible stage is allowed (stage 2 if eligible, else stage 1).
    - M=2: 1D grid over stage 1 (only 1 local stage exists).
    ZERO late calls (u = inf) and 0.00% Pass-1 conflict guaranteed structurally.
    """

    def __init__(self, ctx: BatchContext, variant: str):
        x = self.x = ctx.x
        self.keys = x.equivalence("sound")
        self.tables = None
        tie = ctx.tie
        self.variant = variant

        if variant not in ("W1a_strict", "W1b_obsAB", "W1c_agree08", "W1d_risk_ord", "W1e_risk_ord_agree08", "W1f_obsAB_s1agree"):
            raise ValueError(f"Unknown W1 variant: {variant}")

        use_obs_ab = variant != "W1a_strict"
        risk_ord = variant in ("W1d_risk_ord", "W1e_risk_ord_agree08")
        allow_agree08 = variant in ("W1c_agree08", "W1e_risk_ord_agree08")
        s1_needs_agree = variant == "W1f_obsAB_s1agree"

        if x.M == 3:
            local_agree = self.keys[:, 1] == self.keys[:, 2]
            elig0 = _base_local_elig(x, 0, use_obs_ab=use_obs_ab, min_s=1.0)
            elig1 = _base_local_elig(x, 1, use_obs_ab=use_obs_ab, min_s=1.0)
            if allow_agree08:
                elig1 |= local_agree & _base_local_elig(x, 1, use_obs_ab=use_obs_ab, min_s=0.8)
            if s1_needs_agree:
                elig0 &= local_agree
            # Conflict-free resolution: drop stage 1 whenever both are eligible with distinct keys.
            conflict_both = elig0 & elig1 & (~local_agree)
            elig0 = elig0 & (~conflict_both)
            eligs = (elig0, elig1)
            sizes = (13, 9)
        elif x.M == 2:
            local_agree = np.zeros(x.N, dtype=bool)
            elig0 = _base_local_elig(x, 0, use_obs_ab=use_obs_ab, min_s=1.0)
            eligs = (elig0,)
            sizes = (22,)
        else:
            raise ValueError(f"Unsupported M={x.M}")

        tok_in0 = np.maximum(1.0, x.tok[:, 0, 0].astype(np.float64))
        exits = []
        for j, (elig, size) in enumerate(zip(eligs, sizes, strict=True)):
            if risk_ord:
                is_tight = _eff_tight_mask(x, j).astype(np.int8)
                other_s = x.s[:, 1 - j] if x.M == 3 else np.zeros(x.N, dtype=np.float64)
                tok_in_j = np.maximum(1.0, x.tok[:, j, 0].astype(np.float64))
                # Sort keys (ascending): non-tight first -> local_agree -> -s_j -> -other_s -> -margin_j -> tok_in_j -> tie
                order = np.lexsort((
                    tie,
                    tok_in_j,
                    -ctx.margin[:, j],
                    -other_s,
                    -x.s[:, j],
                    ~local_agree,
                    is_tight,
                ))
            else:
                if x.M == 3:
                    order = np.lexsort((tie, -x.s[:, 1 - j], ~local_agree, -x.s[:, j]))
                else:
                    order = np.lexsort((tie, -x.s[:, 0]))
            ids = order[elig[order]]
            rank = np.full(x.N, x.N, dtype=np.int64)
            rank[ids] = np.arange(len(ids))
            cuts = np.unique(np.linspace(0, len(ids), size).round().astype(int))
            exits.append(rank < cuts[:, None])

        if x.M == 3:
            actions = np.where(exits[0][:, None], 1, 2 * exits[1][None, :]).reshape(-1, x.N)
            # Prefer higher local coverage, then more stage-1 exits, then higher local token savings.
            tok_saved = (actions > 0).astype(np.float64) @ tok_in0
            order = np.lexsort((-tok_saved, -(actions == 1).sum(1), -(actions > 0).sum(1)))
        else:
            actions = exits[0].astype(np.int8)
            order = np.argsort(-(actions > 0).sum(1), kind="stable")

        self.table = actions[order].astype(np.int8)
        self.t = np.arange(len(order))
        self.u = np.full(len(order), np.inf)
        self.tracks = len(order)
        self.n_safe_elig = int(np.sum([(e & ~_eff_tight_mask(x, j)).any() for j, e in enumerate(eligs)]))
        self.structural_conflicts = _structural_conflict_count(self)
        assert self.structural_conflicts == 0, f"{variant}/{x.task}: structural conflict={self.structural_conflicts}"

    def actions(self, k, rows, x=None):
        return self.table[k, rows]


class RiskStratifiedLocalGrid(Grid):
    """W2: Risk-stratified non-monotone 2D LocalGrid (unified M=2 and M=3).

    Splits eligible local items into two orthogonal prefix axes:
      - Axis 1 (safe / E-only): items where eff_A == 0 and eff_B == 0 (spend ZERO A/B budget!).
      - Axis 2 (tight): items where eff_A == 1 or eff_B == 1.
    Each item is assigned AT MOST ONE local action a_best[i] in {1..M-1}:
      - M=3: stage 1 if elig0 and (~elig1 or keys[1]==keys[2]); else stage 2 if elig1; else 0.
      - M=2: stage 1 if elig0; else 0.
    Thus Pass-1 conflict rate is structurally 0.00% and zero late calls occur in Pass 1.
    """

    def __init__(self, ctx: BatchContext, variant: str):
        x = self.x = ctx.x
        self.keys = x.equivalence("sound")
        self.tables = None
        tie = ctx.tie
        self.variant = variant

        allowed_variants = (
            "W2_cov_first",
            "W2_safe_first",
            "W2_tok_first",
            "W2_s1agree_cov",
            "W2_s1agree_safe",
            "W2b_stricter_tight",
            "W2c_safe08_tight_strict",
            "W2d_safe_only_s1",
            "W2e_safe_only_s1agree",
            "W2f_safe_only_s08",
        )
        if variant not in allowed_variants:
            raise ValueError(f"Unknown W2 variant: {variant}")

        safe_only = variant in ("W2d_safe_only_s1", "W2e_safe_only_s1agree", "W2f_safe_only_s08")
        safe_min_s = 0.8 if variant in ("W2c_safe08_tight_strict", "W2f_safe_only_s08") else 1.0
        s1_needs_agree = variant in ("W2_s1agree_cov", "W2_s1agree_safe", "W2e_safe_only_s1agree")
        strict_tight = variant in ("W2b_stricter_tight", "W2c_safe08_tight_strict")

        if x.M == 3:
            local_agree = self.keys[:, 1] == self.keys[:, 2]
            t0 = _eff_tight_mask(x, 0)
            t1 = _eff_tight_mask(x, 1)

            elig0_safe = (~t0) & _base_local_elig(x, 0, use_obs_ab=True, min_s=safe_min_s)
            elig1_safe = (~t1) & _base_local_elig(x, 1, use_obs_ab=True, min_s=safe_min_s)
            if s1_needs_agree:
                elig0_safe &= local_agree

            if safe_only:
                elig0_tight = np.zeros(x.N, dtype=bool)
                elig1_tight = np.zeros(x.N, dtype=bool)
            else:
                elig0_tight = t0 & _base_local_elig(x, 0, use_obs_ab=True, min_s=1.0)
                elig1_tight = t1 & _base_local_elig(x, 1, use_obs_ab=True, min_s=1.0)
                if strict_tight:
                    elig0_tight &= local_agree
                    elig1_tight &= local_agree
                elif s1_needs_agree:
                    elig0_tight &= local_agree

            elig0 = elig0_safe | elig0_tight
            elig1 = elig1_safe | elig1_tight

            # Assign at most ONE local action per item (0.00% conflict guaranteed):
            # - If stage 1 is eligible and (not elig1 or strictly loss-equivalent to stage 2) -> stage 1 (cheaper!).
            # - Else if stage 2 is eligible -> stage 2 (stronger!).
            # - Else 0.
            pick1 = elig0 & ((~elig1) | local_agree)
            pick2 = elig1 & (~pick1)
            a_best = np.where(pick1, 1, np.where(pick2, 2, 0)).astype(np.int8)
            j_best = np.where(pick1, 0, 1)
            s_best = np.where(pick1, x.s[:, 0], x.s[:, 1])
            other_s = np.where(pick1, x.s[:, 1], x.s[:, 0])
            mg_best = np.where(pick1, ctx.margin[:, 0], ctx.margin[:, 1])
            is_tight = np.where(a_best == 1, t0, np.where(a_best == 2, t1, False))
        elif x.M == 2:
            local_agree = np.zeros(x.N, dtype=bool)
            t0 = _eff_tight_mask(x, 0)
            elig0_safe = (~t0) & _base_local_elig(x, 0, use_obs_ab=True, min_s=safe_min_s)
            if safe_only:
                elig0_tight = np.zeros(x.N, dtype=bool)
            else:
                elig0_tight = t0 & _base_local_elig(x, 0, use_obs_ab=True, min_s=1.0)
            elig0 = elig0_safe | elig0_tight
            a_best = elig0.astype(np.int8)
            j_best = np.zeros(x.N, dtype=int)
            s_best = x.s[:, 0]
            other_s = np.zeros(x.N, dtype=np.float64)
            mg_best = ctx.margin[:, 0]
            is_tight = t0
        else:
            raise ValueError(f"Unsupported M={x.M}")

        tok_in0 = np.maximum(1.0, x.tok[:, 0, 0].astype(np.float64))
        tok_in_best = np.where(j_best == 0, x.tok[:, 0, 0], x.tok[:, min(1, x.M - 1), 0]).astype(np.float64)
        tok_in_best = np.maximum(1.0, tok_in_best)

        # Within each axis, rank strictly by local reliability/cost signals (zero late leakage).
        cand_order = np.lexsort((tie, tok_in_best, -mg_best, -other_s, -s_best, ~local_agree))
        safe_mask = (a_best > 0) & (~is_tight)
        tight_mask = (a_best > 0) & is_tight
        safe_ids = cand_order[safe_mask[cand_order]]
        tight_ids = cand_order[tight_mask[cand_order]]

        n_safe_lvl = 22 if safe_only else 17
        n_tight_lvl = 1 if safe_only else 13

        safe_rank = np.full(x.N, x.N, dtype=np.int64)
        safe_rank[safe_ids] = np.arange(len(safe_ids))
        safe_cuts = np.unique(np.linspace(0, len(safe_ids), n_safe_lvl).round().astype(int))
        safe_sel = safe_rank < safe_cuts[:, None]  # (S_lvl, N)

        tight_rank = np.full(x.N, x.N, dtype=np.int64)
        tight_rank[tight_ids] = np.arange(len(tight_ids))
        tight_cuts = np.unique(np.linspace(0, len(tight_ids), n_tight_lvl).round().astype(int))
        tight_sel = tight_rank < tight_cuts[:, None]  # (T_lvl, N)

        sel = safe_sel[:, None, :] | tight_sel[None, :, :]  # (S_lvl, T_lvl, N)
        actions = (sel * a_best[None, None, :]).reshape(-1, x.N).astype(np.int8)

        tot_cov = (actions > 0).sum(axis=1)
        safe_cov = (actions[:, safe_mask] > 0).sum(axis=1) if safe_mask.any() else np.zeros(len(actions), dtype=np.int64)
        s1_cov = (actions == 1).sum(axis=1)
        tok_saved = (actions > 0).astype(np.float64) @ tok_in0

        if variant in ("W2_safe_first", "W2_s1agree_safe"):
            order = np.lexsort((-tok_saved, -s1_cov, -tot_cov, -safe_cov))
        elif variant == "W2_tok_first":
            order = np.lexsort((-s1_cov, -safe_cov, -tot_cov, -tok_saved))
        else:
            order = np.lexsort((-tok_saved, -safe_cov, -s1_cov, -tot_cov))

        self.table = actions[order]
        self.t = np.arange(len(order))
        self.u = np.full(len(order), np.inf)
        self.tracks = len(order)
        self.n_safe = int(len(safe_ids))
        self.n_tight = int(len(tight_ids))
        self.structural_conflicts = _structural_conflict_count(self)
        assert self.structural_conflicts == 0, f"{variant}/{x.task}: structural conflict={self.structural_conflicts}"

    def actions(self, k, rows, x=None):
        return self.table[k, rows]


# ---------------------------------------------------------------------------
# Spec & asymmetric cap1
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class T2Spec:
    name: str
    family: str
    kind: str  # "scan", "clear", "recovery"
    use_obsA_fin: bool = True
    use_obsAB_ag: bool = True
    requires_all_late: bool = False
    grid_kind: str = "standard"  # "standard", "tok_cost", "local_consensus", "local_eff", "W1*", "W2*"
    cap1_mode: str = "half"      # standard modes or "asym_param"
    rho_E: float | str = 0.5
    rho_tight: float | str = 0.5
    gamma_E: float | None = None
    tight_prop: bool = False
    gamma_tight: float = 1.0
    shared_res: bool = True
    tight: bool = True
    eliminated: bool = False
    note: str = ""


def _rho_cap(val: int, rho: float | str) -> int:
    if isinstance(rho, str):
        if rho == "sqrt":
            return max(0, int(val - math.ceil(math.sqrt(float(val)))))
        raise ValueError(f"Unknown rho string: {rho}")
    return max(0, min(val, int(math.floor(float(rho) * float(val) + 1e-12))))


def compute_t2_cap1(x: Batch, b: np.ndarray, S: np.ndarray, spec: T2Spec, grid: Grid | None = None) -> np.ndarray:
    b = np.asarray(b, dtype=np.int64)
    if spec.cap1_mode not in ("asym_param", "prop_asym"):
        return compute_cap1(x, b, S, spec.cap1_mode)
    out = np.empty_like(b)
    out[0] = _rho_cap(int(b[0]), spec.rho_E)
    for r in range(1, len(b)):
        is_relaxed = (CAPS[r] > 0.05) or (x.task in FIN and r == 1)
        if is_relaxed:
            out[r] = int(b[r])
        else:
            out[r] = _rho_cap(int(b[r]), spec.rho_tight)
    if spec.cap1_mode == "asym_param":
        return out
    if grid is None or not hasattr(grid, "table"):
        raise ValueError("prop_asym requires a local Grid with .table (zero late calls)")
    # Unlabeled batch coverage fraction p_k = M_k(D) / N (strictly audit- & label-independent!)
    # Guarantees F(S U {i}) <= F(S) monotonically => deterministic LOO dom == 0!
    p_k = (grid.table > 0).mean(axis=1)
    mat = np.broadcast_to(out, (len(p_k), len(b))).copy()
    if spec.gamma_E is not None:
        raw_e = np.floor(float(spec.gamma_E) * float(b[0]) * p_k + 1e-12).astype(np.int64)
        mat[:, 0] = np.minimum(out[0], raw_e)
    if spec.tight_prop:
        for r in range(1, len(b)):
            is_relaxed = (CAPS[r] > 0.05) or (x.task in FIN and r == 1)
            if not is_relaxed:
                raw_r = np.floor(float(spec.gamma_tight) * float(b[r]) * p_k + 1e-12).astype(np.int64)
                mat[:, r] = np.minimum(out[r], raw_r)
    return mat


# ---------------------------------------------------------------------------
# Diagnostic Pass-1 tracker (verified exact equality with engine.run_clear)
# ---------------------------------------------------------------------------


def run_clear_tracked(
    x: Batch,
    S: np.ndarray,
    b: np.ndarray,
    grid: Grid,
    cap1: np.ndarray,
    rank: np.ndarray,
    need: np.ndarray,
    *,
    best_rank: np.ndarray,
    best_need: np.ndarray,
    requires_all_late: bool = False,
    valid_mask: np.ndarray | None = None,
    tight: bool = True,
    shared_res: bool = True,
    dynamic_stop_fn=None,
    maxima: np.ndarray | None = None,
    counts: np.ndarray | None = None,
) -> tuple[Decision, dict[str, float]]:
    """Run exact CLEAR logic matching engine.run_clear while logging conflict & anchor-block rates."""
    audit = membership(x.N, S)
    I = np.flatnonzero(~audit)
    C = grid.counts(S) if counts is None else counts
    cap1 = np.asarray(cap1, dtype=np.int64)
    if dynamic_stop_fn is not None:
        F, slack = dynamic_stop_fn(grid, S, b, C)
    elif cap1.ndim == 2:
        F = np.flatnonzero((C <= cap1).all(axis=1))
        if len(F) == 0:
            raise ValueError(f"{x.task}: empty feasible Pass-1 set for 2D cap1_mat")
        slack = cap1[F] - C[F]
    else:
        F = np.flatnonzero((C <= cap1).all(axis=1))
        if len(F) == 0:
            raise ValueError(f"{x.task}: empty feasible Pass-1 set for cap1={cap1}")
        slack = cap1 - C[F]

    eff_maxima = maxima if (tight and x.task in JOINT_TASKS) else None
    called = np.ones(x.N, dtype=bool) if requires_all_late else audit.copy()
    first = grid.keys[I, grid.actions(F[0], I)]
    agree = np.ones(len(I), dtype=bool)
    end = np.zeros(len(I), dtype=int)
    last = np.zeros(len(I), dtype=np.int8)
    pending = np.arange(len(I))

    for pos, k in enumerate(F):
        if not len(pending):
            break
        rows = I[pending]
        a = grid.actions(k, rows)
        need_p1 = x.g[rows] if eff_maxima is None else eff_maxima[rows, a]
        stop = (a == 0) | (need_p1 <= slack[pos]).all(axis=1)
        if not requires_all_late:
            called[rows] |= np.isfinite(grid.u[k]) & ((a == x.M) | (a == 0))
        conflict = (a != 0) & (grid.keys[rows, a] != first[pending])
        agree[pending[conflict]] = False
        stop |= conflict
        end[pending[stop]] = pos
        last[pending[stop]] = a[stop]
        pending = pending[~stop]

    d = F[end]
    p1 = np.zeros(x.N, dtype=np.int8)
    p1[I] = np.where(agree, last, 0)
    action = p1.copy()

    pool = agree & (last == 0) & (p1[I] == 0)
    closers = np.unique(d[pool])
    anchor_blocked = 0
    pools_count = 0

    for d_val in closers:
        group = np.flatnonzero(pool & (d == d_val))
        rows = I[group]
        deferred = S[grid.actions(d_val, S) == 0]
        residual = np.maximum(0, (b - C[d_val]) if shared_res else (b - cap1))
        primary = scan_masked(x, deferred, rank, residual, x.M, need=need, valid_mask=valid_mask)
        pools_count += 1

        if requires_all_late:
            possible = np.ones(len(rows), dtype=bool)
        else:
            possible = admits(primary, best_rank, rows, best_need)
            called[rows[possible]] = True

        accepted = np.zeros(len(rows), dtype=bool)
        acc_mask = admits(primary, rank, rows[possible], need)
        if valid_mask is not None:
            acc_mask &= valid_mask[rows[possible]]
        accepted[possible] = acc_mask

        empty = end[group] == 0
        late_ok = empty | (grid.keys[rows, x.M] == first[group])
        anchor_blocked += int((accepted & (~late_ok)).sum())
        action[rows[accepted & late_ok]] = x.M

    stats = {
        "p1_conflict_pct": 100.0 * float((~agree).mean()),
        "p2_anchor_blocked_pct": 100.0 * float(anchor_blocked) / float(len(I)),
        "p1_defer_pct": 100.0 * float(pool.mean()),
        "p1_all_defer": float(len(F) == 1 and F[0] == len(grid.t) - 1),
    }
    return Decision(action, called, p1=p1, widths=end + 1, info={"closers": pools_count}), stats


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


class T2Runner:
    def __init__(self, ctx: BatchContext, spec: T2Spec, cache: dict[str, Any] | None = None):
        self.ctx = ctx
        self.x = ctx.x
        self.spec = spec
        self.cache = {} if cache is None else cache
        self.skip_reason: str | None = None

        if spec.kind == "recovery":
            if self.x.M != 3:
                self.skip_reason = "3-stage only"
                return
            self.router = Router(self.x, spec.name)
            return

        self.need, self.best_need, self.valid_mask = compute_need(
            self.x,
            self.x.M,
            use_obsA_fin=spec.use_obsA_fin,
            use_obsAB_ag=spec.use_obsAB_ag,
        )
        rk_key = ("rank", spec.use_obsA_fin)
        if rk_key not in self.cache:
            obs_a = self.x.loss[:, self.x.M, 1].astype(np.float64) if (spec.use_obsA_fin and self.x.task in FIN) else np.zeros(self.x.N, dtype=np.float64)
            real_k, best_k = _agree_keys(self.x, obs_a, ctx.tie)
            self.cache[rk_key] = pair_ranks(real_k, best_k)
        self.rank, self.best_rank = self.cache[rk_key]

        self.grid: Grid | None = None
        self.maxima: np.ndarray | None = None
        self.dynamic_stop_fn = log_wealth_stop_fn() if spec.cap1_mode == "log_wealth" else None

        if spec.kind == "clear":
            gk = ("grid", spec.grid_kind)
            if gk not in self.cache:
                g = _build_grid(ctx, spec.grid_kind)
                self.cache[gk] = g
            self.grid = self.cache[gk]
            if spec.tight and self.x.task in JOINT_TASKS:
                mk = ("maxima", spec.grid_kind)
                if mk not in self.cache:
                    # joint_tables depends only on x, independent of grid structure!
                    base_mk = ("maxima_shared",)
                    if base_mk not in self.cache:
                        self.cache[base_mk] = self.grid.joint_tables().max(axis=0)
                    self.cache[mk] = self.cache[base_mk]
                self.maxima = self.cache[mk]

    def run(self, S: np.ndarray, b: np.ndarray, counts: np.ndarray | None = None) -> tuple[Decision, dict[str, float]]:
        if self.skip_reason is not None:
            raise RuntimeError(f"{self.spec.name} skipped: {self.skip_reason}")
        if self.spec.kind == "recovery":
            dec = self.router.run(S, b)
            return dec, {"p1_conflict_pct": 0.0, "p2_anchor_blocked_pct": 0.0, "p1_defer_pct": 0.0, "p1_all_defer": 0.0}
        if self.spec.kind == "scan":
            dec = run_order_scan(
                self.x, S, b, self.rank, self.need,
                best_rank=self.best_rank, best_need=self.best_need,
                requires_all_late=self.spec.requires_all_late, valid_mask=self.valid_mask,
            )
            return dec, {"p1_conflict_pct": 0.0, "p2_anchor_blocked_pct": 0.0, "p1_defer_pct": 100.0, "p1_all_defer": 0.0}
        cap1 = compute_t2_cap1(self.x, b, S, self.spec, self.grid)
        return run_clear_tracked(
            self.x, S, b, self.grid, cap1, self.rank, self.need,
            best_rank=self.best_rank, best_need=self.best_need,
            requires_all_late=self.spec.requires_all_late, valid_mask=self.valid_mask,
            tight=self.spec.tight, shared_res=self.spec.shared_res,
            dynamic_stop_fn=self.dynamic_stop_fn, maxima=self.maxima, counts=counts,
        )

    def verify(self, S: np.ndarray, b: np.ndarray, dec: Decision, counts: np.ndarray | None = None, draw_idx: int | None = None) -> dict:
        if self.spec.kind == "recovery":
            from replay_recovery import reference as rr_reference
            rr_reference(self.router, S, b, dec)
            return {"dom": 0, "total": int(self.x.N - len(S)), "budget_exceed": 0, "p1_revised": 0, "first_example": None}
        cap1 = compute_t2_cap1(self.x, b, S, self.spec, self.grid) if self.spec.kind == "clear" else None
        if cap1 is not None and cap1.ndim == 2:
            return verify_loo_prop(
                self.x, S, b, dec, self.grid, cap1, self.rank, self.need,
                valid_mask=self.valid_mask, shared_res=self.spec.shared_res,
                counts=counts, task_label=self.x.task, draw_idx=draw_idx,
            )
        return verify_loo(
            self.x, S, b, dec,
            grid=self.grid, cap1=cap1, rank=self.rank, need=self.need,
            valid_mask=self.valid_mask, shared_res=self.spec.shared_res,
            dynamic_stop_fn=self.dynamic_stop_fn, counts=counts,
            task_label=self.x.task, draw_idx=draw_idx,
        )


def verify_loo_prop(
    x: Batch,
    S: np.ndarray,
    b: np.ndarray,
    dec: Decision,
    grid: Grid,
    cap1_mat: np.ndarray,
    rank: np.ndarray,
    need: np.ndarray,
    *,
    valid_mask: np.ndarray | None = None,
    shared_res: bool = True,
    counts: np.ndarray | None = None,
    task_label: str | None = None,
    draw_idx: int | None = None,
) -> dict:
    """Independent vectorized augmented-audit LOO verification for per-policy cap1_mat (K, R)."""
    audit = membership(x.N, S)
    assert not (dec.action[S] != 0).any(), "Admitted an audited item"
    assert dec.called[S].all(), "Skipped calling late model on audited item"
    assert not ((dec.action == x.M) & ~dec.called).any(), "Assigned late action without calling"
    p1_revised = int(((dec.p1 != 0) & (dec.action != dec.p1)).any()) if dec.p1 is not None else 0

    I = np.flatnonzero(~audit)
    V = np.column_stack((np.broadcast_to(S, (len(I), len(S))), I))
    b = np.asarray(b, dtype=np.int64)
    C_S = grid.counts(S) if counts is None else counts
    F = np.flatnonzero((C_S <= cap1_mat).all(axis=1))
    acts_I = grid.actions(F[:, None], I)
    fits = (C_S[F, None] + x.loss[I, acts_I] <= cap1_mat[F, None]).all(axis=2)
    assert fits.any(axis=0).all(), "No feasible Pass-1 policy in augmented audit (prop)"
    k_star = F[fits.argmax(axis=0)]
    a = grid.actions(k_star[:, None], V)
    if shared_res:
        balance = b - x.loss[V, a].sum(axis=1)
    else:
        balance = np.broadcast_to(np.maximum(0, b - cap1_mat[k_star]), (len(I), len(b))).copy()

    budget_exceed = int((balance < 0).any())
    row = np.arange(len(I))
    for col in np.argsort(rank[V], axis=1).T:
        h = V[row, col]
        take = (a[row, col] == 0) & (balance >= need[h]).all(axis=1)
        if valid_mask is not None:
            take &= valid_mask[h]
        a[take, col[take]] = x.M
        balance[take] -= x.loss[h[take], x.M]

    budget_exceed += int((balance < 0).any())
    loss_dec = x.loss[I, dec.action[I]]
    loss_ref = x.loss[I, a[:, -1]]
    dom_mask = (loss_dec > loss_ref).any(axis=1)
    first_example = None
    if dom_mask.any():
        j = int(np.flatnonzero(dom_mask)[0])
        item_idx = int(I[j])
        first_example = {
            "task": task_label or x.task,
            "draw": draw_idx,
            "item_id": str(x.ids[item_idx]),
            "action": int(dec.action[item_idx]),
            "ref_action": int(a[j, -1]),
            "loss_action": loss_dec[j].tolist(),
            "loss_ref": loss_ref[j].tolist(),
        }
    return {
        "dom": int(dom_mask.sum()),
        "total": int(len(I)),
        "budget_exceed": budget_exceed,
        "p1_revised": p1_revised,
        "first_example": first_example,
    }


def _build_grid(ctx: BatchContext, grid_kind: str) -> Grid:
    if grid_kind == "standard":
        return Grid(ctx.x)
    if grid_kind == "tok_cost":
        return TokenCostGrid(ctx.x)
    if grid_kind == "local_consensus":
        return UniversalLocalGrid(ctx.x, "consensus", ctx.tie)
    if grid_kind == "local_eff":
        return UniversalLocalGrid(ctx.x, "efficiency", ctx.tie)
    if grid_kind.startswith("W1"):
        return ConflictFreeLocalGrid(ctx, grid_kind)
    if grid_kind.startswith("W2"):
        return RiskStratifiedLocalGrid(ctx, grid_kind)
    raise ValueError(f"Unknown grid_kind: {grid_kind}")


# ---------------------------------------------------------------------------
# Spec builders
# ---------------------------------------------------------------------------


def build_phase1_specs() -> list[T2Spec]:
    specs: list[T2Spec] = [
        # References
        T2Spec("Order-Scan (Agree+C5)", "Ref", "scan", use_obsAB_ag=True, note="Primary Pass-2 base"),
        T2Spec("Order-Scan (Agree)", "Ref", "scan", use_obsAB_ag=False, note="Historical Pass-2 base"),
        T2Spec("Rank-Balance", "Ref", "recovery", note="3-stage ref (SwapS2 skip)"),
        T2Spec("Balance scan", "Ref", "recovery", note="3-stage ref (SwapS2 skip)"),
        # Original Family D (Primary base Agree+C5)
        T2Spec("D1_reserve1", "D", "clear", grid_kind="standard", cap1_mode="reserve1"),
        T2Spec("D2_sqrt_reserve", "D", "clear", grid_kind="standard", cap1_mode="sqrt"),
        T2Spec("D3_exact_half", "D", "clear", grid_kind="standard", cap1_mode="half", shared_res=True),
        T2Spec("D3_split_half", "D", "clear", grid_kind="standard", cap1_mode="half", shared_res=False),
        T2Spec("D4_asym_sqrt", "D", "clear", grid_kind="standard", cap1_mode="asym_sqrt"),
        T2Spec("D4_asym_half", "D", "clear", grid_kind="standard", cap1_mode="asym_half"),
        T2Spec("D5a_hypergeom_sym", "D", "clear", grid_kind="standard", cap1_mode="hypergeom"),
        T2Spec("D5b_log_wealth", "D", "clear", grid_kind="standard", cap1_mode="log_wealth"),
        # Original Family E1-E3 (Primary base Agree+C5)
        T2Spec("E1_tok_cost_grid", "E", "clear", grid_kind="tok_cost", cap1_mode="half", requires_all_late=True),
        T2Spec("E2_consensus_localgrid", "E", "clear", grid_kind="local_consensus", cap1_mode="half"),
        T2Spec("E3_eff_local_order", "E", "clear", grid_kind="local_eff", cap1_mode="half"),
        # Historical-base (Agree, without C5) comparisons
        T2Spec("Hist_D3_exact_half", "Hist", "clear", use_obsAB_ag=False, grid_kind="standard", cap1_mode="half"),
        T2Spec("Hist_E2_consensus_localgrid", "Hist", "clear", use_obsAB_ag=False, grid_kind="local_consensus", cap1_mode="half"),
        T2Spec("Hist_E3_eff_local_order", "Hist", "clear", use_obsAB_ag=False, grid_kind="local_eff", cap1_mode="half"),
        # W1: Conflict-Free Mutually-Exclusive LocalGrid (cap1=0.5b)
        T2Spec("W1a_strict", "W1", "clear", grid_kind="W1a_strict", cap1_mode="half"),
        T2Spec("W1b_obsAB", "W1", "clear", grid_kind="W1b_obsAB", cap1_mode="half"),
        T2Spec("W1c_agree08", "W1", "clear", grid_kind="W1c_agree08", cap1_mode="half"),
        T2Spec("W1d_risk_ord", "W1", "clear", grid_kind="W1d_risk_ord", cap1_mode="half"),
        T2Spec("W1e_risk_ord_agree08", "W1", "clear", grid_kind="W1e_risk_ord_agree08", cap1_mode="half"),
        T2Spec("W1f_obsAB_s1agree", "W1", "clear", grid_kind="W1f_obsAB_s1agree", cap1_mode="half"),
        # W2: Risk-Stratified Non-Monotone 2D LocalGrid (cap1=0.5b; safe_only uses asym 0.5/0.0 or 0.5b)
        T2Spec("W2_cov_first", "W2", "clear", grid_kind="W2_cov_first", cap1_mode="half"),
        T2Spec("W2_safe_first", "W2", "clear", grid_kind="W2_safe_first", cap1_mode="half"),
        T2Spec("W2_tok_first", "W2", "clear", grid_kind="W2_tok_first", cap1_mode="half"),
        T2Spec("W2_s1agree_cov", "W2", "clear", grid_kind="W2_s1agree_cov", cap1_mode="half"),
        T2Spec("W2_s1agree_safe", "W2", "clear", grid_kind="W2_s1agree_safe", cap1_mode="half"),
        T2Spec("W2b_stricter_tight", "W2", "clear", grid_kind="W2b_stricter_tight", cap1_mode="half"),
        T2Spec("W2c_safe08_tight_strict", "W2", "clear", grid_kind="W2c_safe08_tight_strict", cap1_mode="half"),
        T2Spec("W2d_safe_only_s1", "W2", "clear", grid_kind="W2d_safe_only_s1", cap1_mode="asym_param", rho_E=0.5, rho_tight=0.0),
        T2Spec("W2e_safe_only_s1agree", "W2", "clear", grid_kind="W2e_safe_only_s1agree", cap1_mode="asym_param", rho_E=0.5, rho_tight=0.0),
        T2Spec("W2f_safe_only_s08", "W2", "clear", grid_kind="W2f_safe_only_s08", cap1_mode="asym_param", rho_E=0.5, rho_tight=0.0),
    ]
    return specs


def _fmt_rho(r: float | str) -> str:
    if isinstance(r, str):
        return r
    return f"{r:.2f}".rstrip("0").rstrip(".") if r not in (0.0, 1.0) else f"{int(r)}"


def build_w3_specs(best_w1: str, best_w2: str, extra_w2: str | None = None) -> list[T2Spec]:
    specs: list[T2Spec] = []
    # Full 5x5 sweep on best W1 and best W2 2D grid
    targets = [best_w1, best_w2]
    if extra_w2 and extra_w2 not in targets:
        targets.append(extra_w2)
    for gname in targets:
        for re_v in RHO_E_GRID:
            for rt_v in RHO_TIGHT_GRID:
                nm = f"W3_{gname}_e{_fmt_rho(re_v)}_t{_fmt_rho(rt_v)}"
                specs.append(
                    T2Spec(nm, "W3", "clear", grid_kind=gname, cap1_mode="asym_param", rho_E=re_v, rho_tight=rt_v)
                )
    # Safe-only 1D grids (no tight items in Pass 1 -> only sweep rho_E with rho_tight=0)
    for gname in ("W2d_safe_only_s1", "W2e_safe_only_s1agree", "W2f_safe_only_s08"):
        for re_v in RHO_E_GRID:
            nm = f"W3_{gname}_e{_fmt_rho(re_v)}_t0"
            specs.append(
                T2Spec(nm, "W3", "clear", grid_kind=gname, cap1_mode="asym_param", rho_E=re_v, rho_tight=0.0)
            )
    return specs


def build_w4_prop_specs(best_w1: str, best_w2: str) -> list[T2Spec]:
    """W4: Proportional-Budget Pass-1 CRC (zero task heuristics, zero 1.1/K, LOO dom == 0).

    cap1_k[r] = min(cap1_global[r], floor(gamma_r * b[r] * M_k(D) / N))
    where M_k(D) / N is the unlabeled local coverage fraction of policy k.
    """
    specs: list[T2Spec] = []
    # Main grid on best_w1 (W1f_obsAB_s1agree)
    for gE in (0.5, 0.75, 1.0, 1.25):
        for tp in (False, True):
            suf = "_tP1" if tp else ""
            specs.append(
                T2Spec(
                    f"W4_{best_w1}_gE{_fmt_rho(gE)}_t1{suf}", "W4", "clear",
                    grid_kind=best_w1, cap1_mode="prop_asym",
                    rho_E=1.0, rho_tight=1.0, gamma_E=gE, tight_prop=tp, gamma_tight=1.0,
                )
            )
    # Asymmetric tight=0 / tight=sqrt with proportional E on best_w1
    for gE in (0.75, 1.0):
        specs.append(
            T2Spec(
                f"W4_{best_w1}_gE{_fmt_rho(gE)}_t0", "W4", "clear",
                grid_kind=best_w1, cap1_mode="prop_asym",
                rho_E=1.0, rho_tight=0.0, gamma_E=gE, tight_prop=False,
            )
        )
    # Proportional E on best_w2 (2D) & safe_only 1D grids
    for gname in (best_w2, "W2d_safe_only_s1", "W2e_safe_only_s1agree"):
        rt = 0.0 if "safe_only" in gname else 1.0
        for gE in (0.5, 0.75, 1.0, 1.25):
            tp = False
            specs.append(
                T2Spec(
                    f"W4_{gname}_gE{_fmt_rho(gE)}_t{_fmt_rho(rt)}", "W4", "clear",
                    grid_kind=gname, cap1_mode="prop_asym",
                    rho_E=1.0, rho_tight=rt, gamma_E=gE, tight_prop=tp,
                )
            )
    return specs


# ---------------------------------------------------------------------------
# Parallel task evaluator
# ---------------------------------------------------------------------------


def _eval_task_job(args: tuple) -> dict:
    pair, prompt, task, specs, draws, loo_draws = args
    t0 = time.perf_counter()
    batches, _, task_costs = load_setting(CLEAN_CACHE, pair, prompt)
    x = batches[task]
    cost = task_costs[task]
    main_tok = cost["main_tok"]
    usd_item = cost["usd_per_item"]
    tok_total = float(main_tok.sum())
    st = load_sample_stats(EXTRACTED_DIR, task, pair, prompt, ids=x.ids)
    ctx = make_context(x, pair, prompt, st, cost)
    n = TASKS[task][1]
    b = budget(n)
    caps = np.asarray(CAPS)

    shared_cache: dict[str, Any] = {}
    runners: dict[str, T2Runner] = {}
    active: list[T2Spec] = []
    for sp in specs:
        r = T2Runner(ctx, sp, shared_cache)
        if r.skip_reason is None:
            runners[sp.name] = r
            active.append(sp)

    acc = {
        sp.name: {
            "saved": np.empty(draws),
            "calls": np.empty(draws),
            "tok": np.empty(draws),
            "usd": np.empty(draws),
            "E": np.empty(draws),
            "A": np.empty(draws),
            "B": np.empty(draws),
            "over": np.empty(draws),
            "p1_saved": np.empty(draws),
            "p1_s1": np.empty(draws),
            "p1_s2": np.empty(draws),
            "p1_conflict": np.empty(draws),
            "p2_anchor_blk": np.empty(draws),
            "p1_all_defer": np.empty(draws),
            "dom": 0,
            "loo_total": 0,
            "budget_exceed": 0,
            "p1_revised": 0,
            "first_example": None,
            "ms": 0.0,
        }
        for sp in active
    }

    for draw, S in enumerate(audits(x.N, n, "C", draws)):
        counts_by_grid: dict[str, np.ndarray] = {}
        for sp in active:
            r = runners[sp.name]
            use_C = None
            if sp.kind == "clear":
                if sp.grid_kind not in counts_by_grid:
                    counts_by_grid[sp.grid_kind] = r.grid.counts(S)
                use_C = counts_by_grid[sp.grid_kind]
            ts = time.perf_counter()
            dec, diag = r.run(S, b, counts=use_C)
            a_st = acc[sp.name]
            a_st["ms"] += 1000.0 * (time.perf_counter() - ts)
            act = dec.action
            risk = x.loss[np.arange(x.N), act].sum(axis=0) / float(x.N - n)
            a_st["saved"][draw] = 100.0 * (act > 0).mean()
            a_st["calls"][draw] = 100.0 * dec.called.mean()
            a_st["tok"][draw] = 100.0 * float(main_tok[~dec.called].sum()) / tok_total
            a_st["usd"][draw] = float(usd_item[dec.called].sum()) / float(x.N)
            a_st["E"][draw] = 100.0 * risk[0]
            a_st["A"][draw] = 100.0 * risk[1]
            a_st["B"][draw] = 100.0 * risk[2]
            a_st["over"][draw] = 100.0 * float((risk > caps + 1e-12).any())
            if dec.p1 is not None:
                a_st["p1_saved"][draw] = 100.0 * (dec.p1 > 0).mean()
                a_st["p1_s1"][draw] = 100.0 * (dec.p1 == 1).mean()
                a_st["p1_s2"][draw] = 100.0 * (dec.p1 == 2).mean()
            else:
                a_st["p1_saved"][draw] = 0.0
                a_st["p1_s1"][draw] = 0.0
                a_st["p1_s2"][draw] = 0.0
            a_st["p1_conflict"][draw] = diag["p1_conflict_pct"]
            a_st["p2_anchor_blk"][draw] = diag["p2_anchor_blocked_pct"]
            a_st["p1_all_defer"][draw] = diag["p1_all_defer"]

            if draw < loo_draws:
                v = r.verify(S, b, dec, counts=use_C, draw_idx=draw)
                a_st["dom"] += v["dom"]
                a_st["loo_total"] += v["total"]
                a_st["budget_exceed"] += v["budget_exceed"]
                a_st["p1_revised"] += v["p1_revised"]
                if a_st["first_example"] is None and v["first_example"] is not None:
                    a_st["first_example"] = v["first_example"]

    rows = []
    for sp in active:
        a_st = acc[sp.name]
        rows.append({
            "setting": f"{pair}/{prompt}",
            "task": task,
            "N": x.N,
            "n": n,
            "M": x.M,
            "method": sp.name,
            "family": sp.family,
            "grid_kind": sp.grid_kind,
            "cap1_mode": sp.cap1_mode,
            "rho_E": str(sp.rho_E) if sp.cap1_mode in ("asym_param", "prop_asym") else "",
            "rho_tight": str(sp.rho_tight) if sp.cap1_mode in ("asym_param", "prop_asym") else "",
            "gamma_E": str(sp.gamma_E) if sp.gamma_E is not None else "",
            "tight_prop": bool(sp.tight_prop),
            "use_obsAB_ag": bool(sp.use_obsAB_ag),
            "requires_all_late": bool(sp.requires_all_late),
            "draws": draws,
            "saved": float(a_st["saved"].mean()),
            "calls": float(a_st["calls"].mean()),
            "tok": float(a_st["tok"].mean()),
            "usd_1k": float(a_st["usd"].mean()),
            "E": float(a_st["E"].mean()),
            "A": float(a_st["A"].mean()),
            "B": float(a_st["B"].mean()),
            "over": float(a_st["over"].mean()),
            "p1_saved": float(a_st["p1_saved"].mean()),
            "p1_s1": float(a_st["p1_s1"].mean()),
            "p1_s2": float(a_st["p1_s2"].mean()),
            "p1_conflict": float(a_st["p1_conflict"].mean()),
            "p2_anchor_blk": float(a_st["p2_anchor_blk"].mean()),
            "p1_all_defer": float(a_st["p1_all_defer"].mean()),
            "loo_draws": loo_draws,
            "loo_dom": int(a_st["dom"]),
            "loo_total": int(a_st["loo_total"]),
            "budget_exceed": int(a_st["budget_exceed"]),
            "p1_revised": int(a_st["p1_revised"]),
            "first_example": json.dumps(a_st["first_example"]) if a_st["first_example"] is not None else "",
            "ms_per_draw": float(a_st["ms"] / draws),
        })
    return {
        "label": f"{pair}/{prompt}/{task}",
        "elapsed_s": time.perf_counter() - t0,
        "rows": rows,
    }


def _run_parallel(specs: list[T2Spec], draws: int, loo_draws: int, tag: str, use_ckpt: bool = True) -> list[dict]:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CKPT_DIR / f"{tag}.json"
    if use_ckpt and ckpt_path.exists():
        data = json.loads(ckpt_path.read_text("utf-8"))
        spec_names = sorted({s.name for s in specs})
        if (
            data.get("draws") == draws
            and data.get("loo_draws") == loo_draws
            and data.get("spec_names") == spec_names
        ):
            print(f"[CKPT HIT] {tag} ({len(data['rows'])} rows)", flush=True)
            return data["rows"]

    jobs = []
    for pair, prompt in SETTINGS:
        tasks = [t for t in TASKS if not (prompt == "P2" and t == "FinanceBench")]
        for task in tasks:
            jobs.append((pair, prompt, task, specs, draws, loo_draws))

    t0 = time.perf_counter()
    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for res in pool.map(_eval_task_job, jobs):
            rows.extend(res["rows"])
    elapsed = time.perf_counter() - t0
    print(f"[DONE] {tag}: {len(specs)} specs x {draws} draws across 24 jobs in {elapsed:.1f}s (workers={WORKERS})", flush=True)
    if use_ckpt:
        ckpt_path.write_text(
            json.dumps({
                "tag": tag,
                "draws": draws,
                "loo_draws": loo_draws,
                "elapsed_s": elapsed,
                "spec_names": sorted({s.name for s in specs}),
                "rows": rows,
            }, ensure_ascii=False),
            encoding="utf-8",
        )
    return rows


# ---------------------------------------------------------------------------
# Diagnostics: D5a/D5b power floor + counterexample, W1/W2 stats, Safety Audits
# ---------------------------------------------------------------------------


def diagnose_d5() -> dict[str, Any]:
    """Inspect D5a cap1 power floor & D5b log_wealth threshold/counterexample."""
    out: dict[str, Any] = {"D5a": [], "D5b": [], "D5b_toy_counterexample": None}
    for pair, prompt in (("Primary", "P0"), ("SwapS2", "P0")):
        batches, _, costs = load_setting(CLEAN_CACHE, pair, prompt)
        for task, x in batches.items():
            n = TASKS[task][1]
            b = budget(n)
            K = budget(x.N, CAPS, pad=0) + 1
            S0 = next(audits(x.N, n, "C", 1))
            # D5a
            cap1_a = compute_cap1(x, b, S0, "hypergeom")
            from scipy.stats import hypergeom
            p0s = [round(float(hypergeom.cdf(0, x.N, int(K[r]), n + 1)), 4) for r in range(3)]
            out["D5a"].append({
                "setting": f"{pair}/{prompt}",
                "task": task,
                "N": x.N, "n": n, "b": b.tolist(), "K": K.tolist(),
                "p0_at_n+1": p0s,
                "cap1": cap1_a.tolist(),
            })
            # D5b
            g = Grid(x)
            tracks = max(1, g.tracks)
            thresh = math.log(tracks / 0.05)
            m0_vec = log_wealth(np.zeros((n, 3)), x.N, K, tracks, 0.05)
            max_lw_draws = []
            pass_cnt = 0
            for S in audits(x.N, n, "C", 20):
                lw = log_wealth(g.losses(S), x.N, K, tracks, 0.05)
                passed = (lw >= thresh).all(axis=1)
                # Exclude trivial all-zero policy (last row) when checking power floor
                non_trivial = passed[:-1].any()
                if non_trivial:
                    pass_cnt += 1
                max_lw_draws.append(float(np.min(lw[:-1], axis=1).max()))
            out["D5b"].append({
                "setting": f"{pair}/{prompt}",
                "task": task,
                "N": x.N, "n": n, "M": x.M, "tracks": tracks,
                "threshold": round(thresh, 4),
                "M0_log_wealth_zero_loss": [round(float(v), 4) for v in m0_vec],
                "max_nontrivial_min_lw_20draws": round(max(max_lw_draws), 4),
                "nontrivial_pass_draws_of_20": pass_cnt,
            })

    # Exact minimal flip counterexample for D5b log_wealth:
    # Check zero-loss flip on (N, n) where lw(S) < thresh <= lw(S U {i}).
    tracks = 1
    thresh = math.log(tracks / 0.05)  # 2.9957
    for N in (1000, 1147, 500, 200):
        K = budget(N, CAPS, pad=0) + 1
        for n in range(100, min(N - 1, 600)):
            loss_S = np.zeros((n, 3), dtype=np.int8)
            lw_S = log_wealth(loss_S, N, K, tracks, 0.05)
            loss_V = np.zeros((n + 1, 3), dtype=np.int8)
            lw_V = log_wealth(loss_V, N, K, tracks, 0.05)
            if not (lw_S >= thresh).all() and (lw_V >= thresh).all():
                out["D5b_toy_counterexample"] = {
                    "type": "monotone_flip_S_fail_Vi_pass_zero_loss",
                    "N": N, "n": n, "K": K.tolist(), "b": budget(n, CAPS, pad=1).tolist(),
                    "tracks": tracks, "threshold": round(thresh, 4),
                    "min_lw_S": [round(float(v), 4) for v in lw_S],
                    "min_lw_Vi_with_0loss_i": [round(float(v), 4) for v in lw_V],
                    "consequence": (
                        "F(S)=[full] defers item i (returns review/Pass-2), whereas "
                        "F(S+{i})=[k, full] admits action a=1 for i with 0 loss => "
                        "loss_dec(i) > loss_ref(i) => deterministic LOO dom=1!"
                    ),
                }
                break
        if out["D5b_toy_counterexample"] is not None:
            break
    return out


def diagnose_grid_coverage() -> list[dict]:
    """Measure safe/tight/eligible counts per task on Primary/P0 and SwapS2/P0."""
    rows = []
    for pair in ("Primary", "SwapS2"):
        batches, _, costs = load_setting(CLEAN_CACHE, pair, "P0")
        for task, x in batches.items():
            st = load_sample_stats(EXTRACTED_DIR, task, pair, "P0", ids=x.ids)
            ctx = make_context(x, pair, "P0", st, costs[task])
            for gname in ("W1a_strict", "W1b_obsAB", "W1c_agree08", "W1f_obsAB_s1agree",
                          "W2_cov_first", "W2_s1agree_cov", "W2b_stricter_tight",
                          "W2c_safe08_tight_strict", "W2d_safe_only_s1", "W2f_safe_only_s08"):
                g = _build_grid(ctx, gname)
                f0 = g.table[0]
                rows.append({
                    "setting": f"{pair}/P0",
                    "task": task,
                    "M": x.M,
                    "N": x.N,
                    "grid": gname,
                    "n_policies": int(len(g.table)),
                    "f0_cov_pct": round(100.0 * float((f0 > 0).mean()), 2),
                    "f0_s1_pct": round(100.0 * float((f0 == 1).mean()), 2),
                    "f0_s2_pct": round(100.0 * float((f0 == 2).mean()), 2),
                    "n_safe": getattr(g, "n_safe", -1),
                    "n_tight": getattr(g, "n_tight", -1),
                    "struct_conflicts": int(g.structural_conflicts),
                })
    return rows


def run_safety_audits(specs: list[T2Spec], tag: str) -> dict[str, Any]:
    """Run Label-Blindness, Masked-Replay Honesty, and run_clear equivalence checks."""
    lb_pass = lb_fail = 0
    mr_pass = mr_fail = 0
    eq_pass = eq_fail = 0
    errors: list[str] = []

    contexts: dict[tuple[str, str], BatchContext] = {}
    for pair in ("Primary", "SwapS2"):
        batches, _, costs = load_setting(CLEAN_CACHE, pair, "P0")
        for task, x in batches.items():
            st = load_sample_stats(EXTRACTED_DIR, task, pair, "P0", ids=x.ids)
            contexts[(f"{pair}/P0", task)] = make_context(x, pair, "P0", st, costs[task])

    active_specs = [sp for sp in specs if sp.kind != "recovery" and not sp.eliminated]
    for (setting, task), ctx in contexts.items():
        n = TASKS[task][1]
        S = np.random.default_rng(2026).permutation(ctx.x.N)[:n]
        b = budget(n)
        audit = membership(ctx.x.N, S)
        flipped = flip_unaudited_labels(ctx, audit)
        ctx_audit = hide_context(ctx, audit, audit)
        cache_a: dict[str, Any] = {}
        cache_b: dict[str, Any] = {}
        cache_p: dict[str, Any] = {}
        for sp in active_specs:
            try:
                ra = T2Runner(ctx, sp, cache_a)
                rb = T2Runner(flipped, sp, cache_b)
                da, _ = ra.run(S, b)
                db, _ = rb.run(S, b)
                if np.array_equal(da.action, db.action) and np.array_equal(da.called, db.called) and np.array_equal(ra.rank, rb.rank):
                    lb_pass += 1
                else:
                    lb_fail += 1
                    errors.append(f"Label-blind FAIL {setting}/{task}/{sp.name}")

                # Check exact equivalence between run_clear_tracked and engine.run_clear (on 1D cap1 clear specs)
                if sp.kind == "clear" and sp.cap1_mode != "prop_asym" and setting == "Primary/P0" and task in ("FinQA", "AGNews"):
                    cap1 = compute_t2_cap1(ctx.x, b, S, sp, ra.grid)
                    d_ref = run_clear(
                        ctx.x, S, b, ra.grid, cap1, ra.rank, ra.need,
                        best_rank=ra.best_rank, best_need=ra.best_need,
                        requires_all_late=sp.requires_all_late, valid_mask=ra.valid_mask,
                        tight=sp.tight, shared_res=sp.shared_res,
                        dynamic_stop_fn=ra.dynamic_stop_fn, maxima=ra.maxima,
                    )
                    if np.array_equal(da.action, d_ref.action) and np.array_equal(da.called, d_ref.called):
                        eq_pass += 1
                    else:
                        eq_fail += 1
                        errors.append(f"run_clear_tracked MISMATCH {setting}/{task}/{sp.name}")

                if not sp.requires_all_late:
                    rp = T2Runner(ctx_audit, sp, cache_p)
                    plan, _ = rp.run(S, b)
                    ctx_blind = hide_context(ctx, audit, plan.called)
                    rbl = T2Runner(ctx_blind, sp)
                    dbl, _ = rbl.run(S, b)
                    if (
                        np.array_equal(plan.called, da.called)
                        and np.array_equal(plan.called, dbl.called)
                        and np.array_equal(dbl.action, da.action)
                    ):
                        mr_pass += 1
                    else:
                        mr_fail += 1
                        errors.append(
                            f"MaskedReplay FAIL {setting}/{task}/{sp.name}: "
                            f"plan_diff={int((plan.called != da.called).sum())}, "
                            f"act_diff={int((dbl.action != da.action).sum())}"
                        )
            except Exception as exc:
                errors.append(f"Safety EXC {setting}/{task}/{sp.name}: {exc}\n{traceback.format_exc(limit=2)}")
                lb_fail += 1

    res = {
        "tag": tag,
        "label_blind_pass": lb_pass,
        "label_blind_fail": lb_fail,
        "masked_replay_pass": mr_pass,
        "masked_replay_fail": mr_fail,
        "run_clear_eq_pass": eq_pass,
        "run_clear_eq_fail": eq_fail,
        "errors": errors[:30],
    }
    print(
        f"[SAFETY {tag}] LB={lb_pass}/{lb_pass+lb_fail} (fail={lb_fail}), "
        f"MR={mr_pass}/{mr_pass+mr_fail} (fail={mr_fail}), "
        f"EQ={eq_pass}/{eq_pass+eq_fail} (fail={eq_fail})",
        flush=True,
    )
    if errors:
        for e in errors[:10]:
            print("  ERR:", e, flush=True)
    return res


# ---------------------------------------------------------------------------
# Aggregation, Pareto selection, LOSO
# ---------------------------------------------------------------------------


def aggregate_rows(by_task_rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Return (by_setting_rows, mean_5set_rows)."""
    by_setting: list[dict] = []
    methods = list(dict.fromkeys(r["method"] for r in by_task_rows))
    for pair, prompt in SETTINGS:
        setting = f"{pair}/{prompt}"
        for m in methods:
            grp = [r for r in by_task_rows if r["setting"] == setting and r["method"] == m]
            if not grp:
                continue
            weights = np.array([r["N"] for r in grp], dtype=np.float64)
            saved = np.array([r["saved"] for r in grp], dtype=np.float64)
            r0 = grp[0]
            by_setting.append({
                "setting": setting,
                "method": m,
                "family": r0["family"],
                "grid_kind": r0["grid_kind"],
                "cap1_mode": r0["cap1_mode"],
                "rho_E": r0["rho_E"],
                "rho_tight": r0["rho_tight"],
                "use_obsAB_ag": r0["use_obsAB_ag"],
                "requires_all_late": r0["requires_all_late"],
                "tasks": len(grp),
                "macro_saved": float(saved.mean()),
                "micro_saved": float(np.average(saved, weights=weights)),
                "tok_pct": float(np.mean([r["tok"] for r in grp])),
                "usd_1k": float(np.mean([r["usd_1k"] for r in grp])),
                "calls_pct": float(np.mean([r["calls"] for r in grp])),
                "E": float(np.mean([r["E"] for r in grp])),
                "A": float(np.mean([r["A"] for r in grp])),
                "B": float(np.mean([r["B"] for r in grp])),
                "over_pct": float(np.mean([r["over"] for r in grp])),
                "p1_saved": float(np.mean([r["p1_saved"] for r in grp])),
                "p1_s1": float(np.mean([r["p1_s1"] for r in grp])),
                "p1_s2": float(np.mean([r["p1_s2"] for r in grp])),
                "p1_conflict": float(np.mean([r["p1_conflict"] for r in grp])),
                "p2_anchor_blk": float(np.mean([r["p2_anchor_blk"] for r in grp])),
                "p1_all_defer": float(np.mean([r["p1_all_defer"] for r in grp])),
                "loo_dom": int(sum(r["loo_dom"] for r in grp)),
                "loo_total": int(sum(r["loo_total"] for r in grp)),
                "budget_exceed": int(sum(r["budget_exceed"] for r in grp)),
                "p1_revised": int(sum(r["p1_revised"] for r in grp)),
                "ms_per_batch": float(sum(r["ms_per_draw"] for r in grp)),
            })

    mean_rows: list[dict] = []
    # Lookup Order-Scan (Agree+C5) per setting for deltas
    os_map = {r["setting"]: r for r in by_setting if r["method"] == "Order-Scan (Agree+C5)"}
    for m in methods:
        grp = [r for r in by_setting if r["method"] == m]
        if not grp:
            continue
        sm = {r["setting"]: r for r in grp}
        r0 = grp[0]
        p0 = sm.get("Primary/P0")
        s1 = sm.get("SwapS1/P0")
        s2 = sm.get("SwapS2/P0")
        p1 = sm.get("Primary/P1")
        p2 = sm.get("Primary/P2")
        os_5_saved = float(np.mean([os_map[k]["macro_saved"] for k in sm if k in os_map]))
        os_5_tok = float(np.mean([os_map[k]["tok_pct"] for k in sm if k in os_map]))
        os_5_usd = float(np.mean([os_map[k]["usd_1k"] for k in sm if k in os_map]))
        mean_saved = float(np.mean([r["macro_saved"] for r in grp]))
        mean_tok = float(np.mean([r["tok_pct"] for r in grp]))
        mean_usd = float(np.mean([r["usd_1k"] for r in grp]))
        mean_rows.append({
            "method": m,
            "family": r0["family"],
            "grid_kind": r0["grid_kind"],
            "cap1_mode": r0["cap1_mode"],
            "rho_E": r0["rho_E"],
            "rho_tight": r0["rho_tight"],
            "use_obsAB_ag": r0["use_obsAB_ag"],
            "requires_all_late": r0["requires_all_late"],
            "settings": len(grp),
            "mean5_macro": mean_saved,
            "mean5_micro": float(np.mean([r["micro_saved"] for r in grp])),
            "mean5_tok": mean_tok,
            "mean5_usd": mean_usd,
            "mean5_calls": float(np.mean([r["calls_pct"] for r in grp])),
            "mean5_over": float(np.mean([r["over_pct"] for r in grp])),
            "mean5_p1_saved": float(np.mean([r["p1_saved"] for r in grp])),
            "mean5_p1_s1": float(np.mean([r["p1_s1"] for r in grp])),
            "mean5_p1_s2": float(np.mean([r["p1_s2"] for r in grp])),
            "mean5_p1_conflict": float(np.mean([r["p1_conflict"] for r in grp])),
            "mean5_p2_anchor_blk": float(np.mean([r["p2_anchor_blk"] for r in grp])),
            "mean5_p1_all_defer": float(np.mean([r["p1_all_defer"] for r in grp])),
            "d_os_macro": mean_saved - os_5_saved,
            "d_os_tok": mean_tok - os_5_tok,
            "d_os_usd": mean_usd - os_5_usd,
            "P0_macro": p0["macro_saved"] if p0 else float("nan"),
            "P0_micro": p0["micro_saved"] if p0 else float("nan"),
            "P0_tok": p0["tok_pct"] if p0 else float("nan"),
            "P0_usd": p0["usd_1k"] if p0 else float("nan"),
            "P0_E": p0["E"] if p0 else float("nan"),
            "P0_A": p0["A"] if p0 else float("nan"),
            "P0_B": p0["B"] if p0 else float("nan"),
            "P0_over": p0["over_pct"] if p0 else float("nan"),
            "P0_p1_saved": p0["p1_saved"] if p0 else float("nan"),
            "P0_p1_conflict": p0["p1_conflict"] if p0 else float("nan"),
            "P0_anchor_blk": p0["p2_anchor_blk"] if p0 else float("nan"),
            "S1_macro": s1["macro_saved"] if s1 else float("nan"),
            "S1_tok": s1["tok_pct"] if s1 else float("nan"),
            "S2_macro": s2["macro_saved"] if s2 else float("nan"),
            "S2_tok": s2["tok_pct"] if s2 else float("nan"),
            "P1_macro": p1["macro_saved"] if p1 else float("nan"),
            "P1_tok": p1["tok_pct"] if p1 else float("nan"),
            "P2_macro": p2["macro_saved"] if p2 else float("nan"),
            "P2_tok": p2["tok_pct"] if p2 else float("nan"),
            "loo_dom": int(sum(r["loo_dom"] for r in grp)),
            "loo_total": int(sum(r["loo_total"] for r in grp)),
            "budget_exceed": int(sum(r["budget_exceed"] for r in grp)),
            "p1_revised": int(sum(r["p1_revised"] for r in grp)),
            "ms_per_batch": float(np.mean([r["ms_per_batch"] for r in grp])),
        })
    return by_setting, mean_rows


def _pareto_front(rows: list[dict], x_key: str = "mean5_tok", y_key: str = "mean5_macro") -> list[dict]:
    """Non-dominated points maximizing both x_key (Tok%) and y_key (Macro Saved%)."""
    front = []
    for r in rows:
        dom = False
        for q in rows:
            if q["method"] == r["method"]:
                continue
            if (q[x_key] >= r[x_key] - 1e-12 and q[y_key] >= r[y_key] - 1e-12) and (
                q[x_key] > r[x_key] + 1e-12 or q[y_key] > r[y_key] + 1e-12
            ):
                dom = True
                break
        if not dom:
            front.append(r)
    return sorted(front, key=lambda r: (-r[y_key], -r[x_key]))


def _pick_best_grids(phase1_mean: list[dict]) -> tuple[str, str, str]:
    def _score(r: dict) -> float:
        # Balanced score favoring Saved + Pareto Tok% without sacrificing SwapS2
        return r["mean5_macro"] + 0.025 * r["mean5_tok"] + 0.15 * (r["S2_macro"] - 55.0)

    w1 = [r for r in phase1_mean if r["family"] == "W1" and r["loo_dom"] == 0 and r["mean5_p1_conflict"] == 0.0]
    w2_2d = [
        r for r in phase1_mean
        if r["family"] == "W2" and r["loo_dom"] == 0 and r["mean5_p1_conflict"] == 0.0
        and "safe_only" not in r["grid_kind"]
    ]
    w1_best = max(w1, key=_score)["grid_kind"]
    w2_sorted = sorted(w2_2d, key=_score, reverse=True)
    w2_best = w2_sorted[0]["grid_kind"]
    # Pick a second distinct W2 grid favoring highest Macro Saved (or W2b/W2c if distinct)
    w2_macro_best = max(w2_2d, key=lambda r: (r["mean5_macro"], r["mean5_tok"]))["grid_kind"]
    extra = w2_macro_best if w2_macro_best != w2_best else (w2_sorted[1]["grid_kind"] if len(w2_sorted) > 1 else None)
    return w1_best, w2_best, extra


def _select_top10(all_mean: list[dict]) -> list[str]:
    """Select 10 diverse Pareto-optimal/high-value W1/W2/W3/W4 candidates."""
    elig = [
        r for r in all_mean
        if r["family"] in ("W1", "W2", "W3", "W4")
        and not r["requires_all_late"]
        and r["loo_dom"] == 0
        and r["budget_exceed"] == 0
        and r["p1_revised"] == 0
        and r["mean5_p1_conflict"] == 0.0
    ]
    chosen: list[str] = []

    def _add(name: str) -> None:
        if name not in chosen and len(chosen) < 10:
            chosen.append(name)

    # 1-2: Highest 5-setting Macro Saved (closing/beating Order-Scan!)
    for r in sorted(elig, key=lambda r: (-r["mean5_macro"], -r["mean5_tok"]))[:2]:
        _add(r["method"])
    # 3: Best zero-hyperparameter W4 gamma_E=1.0 (self-supporting Pass-1!)
    w4_g1 = [r for r in elig if r["family"] == "W4" and "_gE1_" in r["method"]]
    if w4_g1:
        _add(sorted(w4_g1, key=lambda r: (-r["mean5_macro"], -r["mean5_tok"]))[0]["method"])
    # 4: Best W4 with mean5_tok >= 42% (mid Pareto knee matching e23/RB dominance!)
    tok42 = [r for r in elig if r["mean5_tok"] >= 42.0]
    if tok42:
        _add(sorted(tok42, key=lambda r: (-r["mean5_macro"], -r["mean5_tok"]))[0]["method"])
    # 5: Best Macro with mean5_tok >= 50%
    tok50 = [r for r in elig if r["mean5_tok"] >= 50.0]
    if tok50:
        _add(sorted(tok50, key=lambda r: (-r["mean5_macro"], -r["mean5_tok"]))[0]["method"])
    # 6-7: Best Macro with mean5_tok >= 60% (high-savings Pareto frontier!)
    tok60 = [r for r in elig if r["mean5_tok"] >= 60.0]
    for r in sorted(tok60, key=lambda r: (-r["mean5_macro"], -r["mean5_tok"]))[:2]:
        _add(r["method"])
    # 8: Best SwapS2 with mean5_tok >= 24% (M=2 strength!)
    s2_24 = [r for r in elig if r["mean5_tok"] >= 24.0]
    if s2_24:
        _add(sorted(s2_24, key=lambda r: (-r["S2_macro"], -r["mean5_macro"]))[0]["method"])
    # 9: Best W1 baseline (non-W3/W4)
    w1_cands = [r for r in elig if r["family"] == "W1"]
    if w1_cands:
        _add(sorted(w1_cands, key=lambda r: (-r["mean5_macro"], -r["mean5_tok"]))[0]["method"])
    # 10: Fill remaining slots from Pareto front balancing Macro and Tok%
    pf = _pareto_front(elig, "mean5_tok", "mean5_macro")
    for r in sorted(pf, key=lambda r: -(r["mean5_macro"] + 0.05 * r["mean5_tok"])):
        _add(r["method"])
    for r in sorted(elig, key=lambda r: -(r["mean5_macro"] + 0.05 * r["mean5_tok"])):
        _add(r["method"])
    return chosen[:10]


def run_loso_check(by_setting_200: list[dict], top10_names: list[str]) -> list[dict]:
    """Leave-One-Setting-Out check: select knee & max-saved on 4 settings, evaluate on held-out 5th."""
    settings = [f"{p}/{pr}" for p, pr in SETTINGS]
    os_map = {r["setting"]: r for r in by_setting_200 if r["method"] == "Order-Scan (Agree+C5)"}
    out = []
    for held in settings:
        train = [s for s in settings if s != held]
        for mode in ("max_saved", "knee_tok60"):
            best_m = None
            best_val = -1e9
            for m in top10_names:
                tr = [r for r in by_setting_200 if r["method"] == m and r["setting"] in train]
                if len(tr) != 4:
                    continue
                mac = float(np.mean([r["macro_saved"] for r in tr]))
                tok = float(np.mean([r["tok_pct"] for r in tr]))
                if mode == "knee_tok60" and tok < 60.0:
                    continue
                val = mac + (0.005 * tok if mode == "max_saved" else 0.01 * tok)
                if val > best_val:
                    best_val = val
                    best_m = m
            if best_m is None:
                continue
            te = next(r for r in by_setting_200 if r["method"] == best_m and r["setting"] == held)
            # Best among top10 on held-out under same criterion
            cands_te = [r for r in by_setting_200 if r["method"] in top10_names and r["setting"] == held]
            if mode == "knee_tok60":
                cands_te_filt = [r for r in cands_te if r["tok_pct"] >= 60.0]
                cands_te = cands_te_filt if cands_te_filt else cands_te
            oracle_best = max(cands_te, key=lambda r: r["macro_saved"])
            out.append({
                "held_out": held,
                "criterion": mode,
                "selected": best_m,
                "held_macro": round(te["macro_saved"], 2),
                "held_tok": round(te["tok_pct"], 2),
                "held_usd": round(te["usd_1k"], 3),
                "held_d_os_macro": round(te["macro_saved"] - os_map[held]["macro_saved"], 2),
                "oracle_top10": oracle_best["method"],
                "regret_pp": round(oracle_best["macro_saved"] - te["macro_saved"], 2),
            })
    return out


# ---------------------------------------------------------------------------
# CSV / Report writers
# ---------------------------------------------------------------------------


def _csv_write(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    keys = list(dict.fromkeys(k for r in rows for k in r))
    w = csv.DictWriter(buf, keys, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    path.write_text(buf.getvalue(), encoding="utf-8", newline="")


def _pick_top3_recs(top10_mean: list[dict]) -> dict[str, dict]:
    elig = [r for r in top10_mean if r["loo_dom"] == 0 and r["mean5_p1_conflict"] == 0.0]
    rec_max = max(elig, key=lambda r: (r["mean5_macro"], r["mean5_tok"]))
    # Pareto knee: prefer W4 (zero-heuristic proportional budget) or best high-Tok point with Tok >= 40% and dOS >= -0.8pp
    mid_cands = [r for r in elig if r["method"] != rec_max["method"] and r["mean5_tok"] >= 40.0]
    rec_knee = max(mid_cands if mid_cands else elig, key=lambda r: (r["mean5_macro"], r["mean5_tok"]))
    # High-savings / Tok% >= 60% showcase (or max Tok%)
    tok60 = [r for r in elig if r["method"] not in (rec_max["method"], rec_knee["method"]) and r["mean5_tok"] >= 60.0]
    rec_low = max(tok60 if tok60 else elig, key=lambda r: (r["mean5_macro"], r["mean5_tok"]))
    return {"max_saved": rec_max, "pareto_knee_mid": rec_knee, "high_tok_60": rec_low}


def write_report(
    *,
    total_elapsed: float,
    d5_diag: dict[str, Any],
    grid_cov: list[dict],
    safety_p1: dict[str, Any],
    safety_p2: dict[str, Any],
    safety_w4: dict[str, Any],
    safety_top: dict[str, Any],
    best_w1: str,
    best_w2: str,
    extra_w2: str | None,
    screen_mean: list[dict],
    top10_names: list[str],
    top200_mean: list[dict],
    top200_by_setting: list[dict],
    top200_by_task: list[dict],
    loso_rows: list[dict],
    recs: dict[str, dict],
) -> None:
    lines = [
        "# Track 2 报告：无冲突风险分层非单调 Pass-1 窗口与非对称/比例预算保护",
        "",
        f"- 运行参数：`seed=2026`（未触碰 `seed=2027`），`workers={WORKERS}`，本轮总耗时 **{total_elapsed:.1f}s**",
        f"- 全量初筛：`{len(screen_mean)}` 个配置 × `{SCREEN_DRAWS} draws` × 5 设置 + `{SCREEN_LOO_DRAWS} draws/task` 独立 LOO + Masked-Replay 诚实性审计",
        f"- Top 10 晋升：`{PROMOTE_DRAWS} draws` × 5 设置 + `{PROMOTE_LOO_DRAWS} draws/task` 独立 LOO + 标签盲测 + Masked-Replay + LOSO",
        "- 主对比底座：Pass-2 固定为 `Agree_scan + C5_agnews_obsAB`；历史对照底座：不带 C5 的 `Agree_scan`（用于与 `CLEAR+T+obsA+e23(0.50b)` 直接比较）。注：在当前干净缓存上，`Order-Scan (Agree+C5)` 与 `Order-Scan (Agree)` 数值完全一致（因 `Agree_scan` 下 AGNews 的 `A/B` 误判率已接近 `0.00%`）。",
        "- 风险分层定义说明：严格可观测且零金牌读取；`eff_A`（FIN=`obsA_fin`，AGNews=`obsA_ag`，HotpotQA/SST-2=`g_A`）与 `eff_B`（AGNews=`obsB_ag`，其余=`g_B`）共同决定紧通道掩码 `is_tight = (eff_A == 1) | (eff_B == 1)`，确保非紧样本在 Pass 1 仅消耗 `E` 预算、零消耗 `A/B` 紧预算。",
        "- **注**：`Rank-Balance` 与 `Balance scan` 仅支持 3 阶段（跳过 `SwapS2`），下表中其 `5-set`/`ΔOS` 均基于 **4-set (excl. S2)** 计算。",
        "",
        "## 1. 安全、LOO、Pass-1 冲突率与审计汇总",
        "",
        f"- Phase 1 审计：Label-Blind `{safety_p1['label_blind_pass']}/{safety_p1['label_blind_pass']+safety_p1['label_blind_fail']}` | Masked-Replay `{safety_p1['masked_replay_pass']}/{safety_p1['masked_replay_pass']+safety_p1['masked_replay_fail']}` | `run_clear` 等价 `{safety_p1['run_clear_eq_pass']}/{safety_p1['run_clear_eq_pass']+safety_p1['run_clear_eq_fail']}`",
        f"- W3 代表项审计：Label-Blind `{safety_p2['label_blind_pass']}/{safety_p2['label_blind_pass']+safety_p2['label_blind_fail']}` | Masked-Replay `{safety_p2['masked_replay_pass']}/{safety_p2['masked_replay_pass']+safety_p2['masked_replay_fail']}` | `run_clear` 等价 `{safety_p2['run_clear_eq_pass']}/{safety_p2['run_clear_eq_pass']+safety_p2['run_clear_eq_fail']}`",
        f"- W4 比例预算守卫审计：Label-Blind `{safety_w4['label_blind_pass']}/{safety_w4['label_blind_pass']+safety_w4['label_blind_fail']}` | Masked-Replay `{safety_w4['masked_replay_pass']}/{safety_w4['masked_replay_pass']+safety_w4['masked_replay_fail']}`",
        f"- Top 10 晋升审计：Label-Blind `{safety_top['label_blind_pass']}/{safety_top['label_blind_pass']+safety_top['label_blind_fail']}` | Masked-Replay `{safety_top['masked_replay_pass']}/{safety_top['masked_replay_pass']+safety_top['masked_replay_fail']}` | `run_clear` 等价 `{safety_top['run_clear_eq_pass']}/{safety_top['run_clear_eq_pass']+safety_top['run_clear_eq_fail']}`",
    ]
    w_screen = [r for r in screen_mean if r["family"] in ("W1", "W2", "W3", "W4")]
    max_w_conf = max((r["mean5_p1_conflict"] for r in w_screen), default=0.0)
    w_loo = sum(r["loo_dom"] for r in w_screen)
    w_bex = sum(r["budget_exceed"] for r in w_screen)
    w_p1r = sum(r["p1_revised"] for r in w_screen)
    lines += [
        f"- 全部 W1/W2/W3/W4（{len(w_screen)} 个配置）汇总：最大 Pass-1 冲突率 **`{max_w_conf:.2f}%`**（结构校验均为 0），LOO `dom={w_loo}`，`budget_exceed={w_bex}`，`p1_revised={w_p1r}`。",
        f"- 200-draw 晋升表全部保留项 LOO `dom={sum(r['loo_dom'] for r in top200_mean)}`，`budget_exceed={sum(r['budget_exceed'] for r in top200_mean)}`，`p1_revised={sum(r['p1_revised'] for r in top200_mean)}`。",
        f"- Stage 0 参照（200 draws）：`Agree_scan` P0 `57.43(62.69)` Tok `14.75%` `$28.10` / 5-set `58.34`；`CLEAR+T+obsA+e23(0.50b)` P0 `56.79(61.98)` Tok `30.20%` `$23.85` / 5-set `57.84`；`Rank-Balance` (4-set) P0 `56.69(62.19)` Tok `62.98%` `$12.90`；`Balance scan` (4-set) P0 `57.26(62.51)` Tok `22.61%` `$24.59`。",
        "",
        "## 2. 原始 Family D 与 E1–E3（80 draws 初筛，主底座 `Agree+C5`）",
        "",
        "| Method | Fam | P0 Macro | P0 Micro | P0 Tok% | P0 $/1k | S1 | S2 | P1 | P2 | 5-set | ΔOS | P1Conf% | P1Sav% | Over% | LOO dom | Status |",
        "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    d5b_row = next((r for r in screen_mean if r["method"] == "D5b_log_wealth"), None)
    d5b_elim = False
    if d5b_row is not None:
        d5b_elim = (d5b_row["loo_dom"] > 0 or d5b_row["budget_exceed"] > 0 or d5b_row["mean5_p1_all_defer"] > 0.99 or d5b_row["mean5_p1_saved"] < 0.01)
    for r in screen_mean:
        if r["family"] not in ("Ref", "D", "E", "Hist"):
            continue
        status = "REF" if r["family"] == "Ref" else ("HIST" if r["family"] == "Hist" else "OK")
        if r["method"] in ("Rank-Balance", "Balance scan"):
            status = "4SET_REF"
        if r["requires_all_late"]:
            status = "ALL_LATE"
        if r["method"] == "D5b_log_wealth" and d5b_elim:
            status = "ELIMINATED"
        elif r["method"] == "D5a_hypergeom_sym":
            status = "AB_PWR_FLOOR"
        lines.append(
            f"| {r['method']} | {r['family']} | {r['P0_macro']:.2f} | {r['P0_micro']:.2f} | {r['P0_tok']:.2f} | {r['P0_usd']:.3f} | "
            f"{r['S1_macro']:.2f} | {r['S2_macro']:.2f} | {r['P1_macro']:.2f} | {r['P2_macro']:.2f} | "
            f"{r['mean5_macro']:.2f} | {r['d_os_macro']:+.2f} | {r['mean5_p1_conflict']:.2f} | {r['mean5_p1_saved']:.2f} | "
            f"{r['P0_over']:.2f} | {r['loo_dom']} | {status} |"
        )

    lines += [
        "",
        "### 2.1 `D5a_hypergeom_sym` 功效下限与 `D5b_log_wealth` 淘汰依据",
        "",
        "- **`D5a_hypergeom_sym` 精确 `cap1` 向量（`Primary/P0`）**：通道 `E` 正常放行（`cap1_E=[6,1,5,4,5]`），但通道 `A/B` 全部触发功效下限（`cap1_A=cap1_B=0`）：",
    ]
    for d in d5_diag["D5a"]:
        if d["setting"] == "Primary/P0":
            lines.append(f"  - `{d['task']}` (`N={d['N']}, n={d['n']}, b={d['b']}, K={d['K']}`): `p0(n+1)={d['p0_at_n+1']}` → `cap1={d['cap1']}`")
    lines.append("- **`D5b_log_wealth` 实测 `log_wealth` 门槛与精确反例**：")
    for d in d5_diag["D5b"]:
        if d["setting"] == "Primary/P0":
            lines.append(
                f"  - `{d['task']}` (`tracks={d['tracks']}, thresh={d['threshold']}`): `M0(0误差)={d['M0_log_wealth_zero_loss']}`，"
                f"20 draw 非平凡策略最大 `min(lw)={d['max_nontrivial_min_lw_20draws']}`，通过 draw 数 **`{d['nontrivial_pass_draws_of_20']}/20`**"
            )
    if d5b_row is not None and d5b_row["loo_dom"] > 0:
        lines.append(f"  - 实测 LOO 违例：`dom={d5b_row['loo_dom']}`, `budget_exceed={d5b_row['budget_exceed']}` → 标记 **`ELIMINATED`**。")
    elif d5b_row is not None:
        lines.append(
            f"  - 实测 5 设置全部因功效下限退化为全递延（`p1_all_defer={d5b_row['mean5_p1_all_defer']:.2%}`, `p1_saved={d5b_row['mean5_p1_saved']:.2f}%`, `LOO dom={d5b_row['loo_dom']}`）。"
        )
    ce = d5_diag.get("D5b_toy_counterexample")
    if ce:
        lines += [
            f"  - 精确最小翻转反例（`{ce['type']}`）：`N={ce['N']}, n={ce['n']}, K={ce['K']}, tracks={ce['tracks']}, thresh={ce['threshold']}` → "
            f"全 0 误差下 `lw(S)={ce['min_lw_S']}`（未过门槛）但增广样本 `lw(S∪{{i}})={ce['min_lw_Vi_with_0loss_i']}`（跨过门槛）。"
            f"后果：{ce['consequence']} 且 `log_wealth` 依赖样本顺序并缺乏确定性预算上限，因此标记 **`ELIMINATED`**。",
        ]

    lines += [
        "",
        "## 3. W1/W2/W3 与突破性 W4 比例预算守卫（80 draws 初筛）",
        "",
        f"- W3 扫描选取的底座网格：最佳 W1 = **`{best_w1}`**，最佳 W2 = **`{best_w2}`**"
        + (f"，附加 W2 = **`{extra_w2}`**" if extra_w2 else "")
        + "，另加 3 个 `safe_only` 网格扫描 `rho_E`。",
        "- **根因诊断（为何全局 `cap1` 在高 `Tok%` 下失血）**：",
        "  1. `Primary/P0 FinanceBench` 局部 `s1==1 & obsA==0` 错误率高达 **`32.7%`**（`n=55`）；全局 `cap1` 以整批 `n=38` 作分母，允许 Pass 1 在少数样本上烧掉 `b_E=3` 中绝大多数额度（`W3_e0.85_t1` 放行 `8.57%` 导致跌至 `20.23%`，`-4.26 pp` vs `Rank-Balance`）。",
        "  2. `AGNews` 局部模型严重偏预测 `Business`（`Primary/P0`: `p0=0.404, p1=0.309`, `s1==1` 错误率 `19.8%`；`SwapS2/P0`: `s0==1` 错误率 `28.2%`），而 `World/Sports/Sci/Tech` 错误率仅 `2.8%-7.5%`；无 `1.1/K` 启发式时，全局 `cap1` 放行 `Business` 消耗 `E` 预算。",
        "- **W4 零启发式解法 — 比例预算 Pass-1 CRC（Proportional-Budget Pass-1）**：对每个策略 `k` 定义仅依赖无标签批次覆盖率 `p_k = M_k(D)/N` 的上限 `cap1_k[r] = min(cap1_global[r], floor(γ_r · b[r] · p_k))`。",
        "  - 零任务名、零 `1.1/K` 启发式、零晚期泄漏；在 **`γ=1.0` 时零新增超参**（严格自洽：覆盖 `p_k` 比例样本的局部策略最多占用 `p_k` 比例风险预算）。",
        "  - 因 `cap1_k` 严格与审计 `S` 无关，增广审计满足 `F(S∪{i}) ⊆ F(S)`，**数学保证 `LOO dom == 0`**（实测全过）。",
        "- 以下是 W1/W2 全部 + W4 全部 + W3 帕累托前沿代表点（均 `LOO dom=0`, `P1Conf=0.00%`）：",
        "",
        "| Method | Fam | 5-set | ΔOS | Tok% | $/1k | P0 Macro | P0 Tok% | S2 | P1Sav% | s1/s2% | P1Conf% | AnchorBlk% | Over% |",
        "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |",
    ]
    w124_rows = [r for r in screen_mean if r["family"] in ("W1", "W2", "W4")]
    w3_rows = [r for r in screen_mean if r["family"] == "W3" and r["loo_dom"] == 0 and r["mean5_p1_conflict"] == 0.0]
    w3_pf = _pareto_front(w3_rows, "mean5_tok", "mean5_macro")
    show_rows = w124_rows + [r for r in w3_pf if r["method"] not in {x["method"] for x in w124_rows}]
    for r in sorted(show_rows, key=lambda x: (x["family"], -x["mean5_macro"], -x["mean5_tok"])):
        lines.append(
            f"| {r['method']} | {r['family']} | {r['mean5_macro']:.2f} | {r['d_os_macro']:+.2f} | {r['mean5_tok']:.2f} | {r['mean5_usd']:.3f} | "
            f"{r['P0_macro']:.2f} | {r['P0_tok']:.2f} | {r['S2_macro']:.2f} | {r['mean5_p1_saved']:.2f} | "
            f"{r['mean5_p1_s1']:.1f}/{r['mean5_p1_s2']:.1f} | {r['mean5_p1_conflict']:.2f} | {r['mean5_p2_anchor_blk']:.2f} | {r['mean5_over']:.2f} |"
        )

    lines += [
        "",
        "## 4. 200-draw 晋升对比表（Top 10 + 参考基线 + 历史无 C5 底座对照）",
        "",
        "| Method | Fam | P0 Macro | P0 Micro | P0 Tok% | P0 $/1k | S1 | S2 | P1 | P2 | 5-set | ΔOS | Tok% | $/1k | P1Conf% | P1Sav% | AnchorBlk% | Over% | LOO dom |",
        "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in top200_mean:
        lines.append(
            f"| {r['method']} | {r['family']} | {r['P0_macro']:.2f} | {r['P0_micro']:.2f} | {r['P0_tok']:.2f} | {r['P0_usd']:.3f} | "
            f"{r['S1_macro']:.2f} | {r['S2_macro']:.2f} | {r['P1_macro']:.2f} | {r['P2_macro']:.2f} | "
            f"{r['mean5_macro']:.2f} | {r['d_os_macro']:+.2f} | {r['mean5_tok']:.2f} | {r['mean5_usd']:.3f} | "
            f"{r['mean5_p1_conflict']:.2f} | {r['mean5_p1_saved']:.2f} | {r['mean5_p2_anchor_blk']:.2f} | {r['P0_over']:.2f} | {r['loo_dom']} |"
        )

    lines += [
        "",
        "### 4.1 相对历史 `CLEAR+T+obsA+e23(0.50b)`（无 C5）的直接增益（`Primary/P0` & 5-set）",
        "",
        "- Stage 0 `CLEAR+T+obsA+e23(0.50b)`: P0 `56.79(61.98)`, Tok `30.20%`, `$23.851`, 5-set `57.84`。",
        "",
        "| Method (无 C5 历史底座) | P0 Macro | Δ vs e23 | P0 Tok% | ΔTok | P0 $/1k | Δ$/1k | 5-set | Δ5-set |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in top200_mean:
        if r["family"] == "Hist":
            lines.append(
                f"| {r['method']} | {r['P0_macro']:.2f} | {r['P0_macro']-56.79:+.2f} | {r['P0_tok']:.2f} | "
                f"{r['P0_tok']-30.20:+.2f} | {r['P0_usd']:.3f} | {r['P0_usd']-23.851:+.3f} | "
                f"{r['mean5_macro']:.2f} | {r['mean5_macro']-57.84:+.2f} |"
            )

    lines += [
        "",
        "### 4.2 留一设置检验（LOSO，200 draws）",
        "",
        "| Held-out | Criterion | Selected | Held Macro | Held Tok% | Held $/1k | ΔOS | Oracle Top10 | Regret(pp) |",
        "| :--- | :---: | :--- | ---: | ---: | ---: | ---: | :--- | ---: |",
    ]
    for r in loso_rows:
        lines.append(
            f"| {r['held_out']} | {r['criterion']} | {r['selected']} | {r['held_macro']:.2f} | {r['held_tok']:.2f} | "
            f"{r['held_usd']:.3f} | {r['held_d_os_macro']:+.2f} | {r['oracle_top10']} | {r['regret_pp']:.2f} |"
        )

    lines += [
        "",
        "### 4.3 `Primary/P0` 逐任务拆解（200 draws，参考基线 + Top 3 推荐）",
        "",
        "| Method | Task | Saved% | Tok% | $/1k | P1Sav% | s1/s2% | P1Conf% | AnchorBlk% | E/A/B | Over% |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | :---: | ---: |",
    ]
    show_m = list(dict.fromkeys([
        "Order-Scan (Agree+C5)",
        "Rank-Balance",
        "D3_exact_half",
        "E2_consensus_localgrid",
        recs["max_saved"]["method"],
        recs["pareto_knee_mid"]["method"],
        recs["high_tok_60"]["method"],
    ]))
    for m in show_m:
        trows = [r for r in top200_by_task if r["setting"] == "Primary/P0" and r["method"] == m]
        for r in trows:
            lines.append(
                f"| {m} | {r['task']} | {r['saved']:.2f} | {r['tok']:.2f} | {r['usd_1k']:.3f} | {r['p1_saved']:.2f} | "
                f"{r['p1_s1']:.1f}/{r['p1_s2']:.1f} | {r['p1_conflict']:.2f} | {r['p2_anchor_blk']:.2f} | "
                f"{r['E']:.2f}/{r['A']:.2f}/{r['B']:.2f} | {r['over']:.2f} |"
            )

    lines += [
        "",
        "## 5. 推荐进入 Wave 2 的 Top 3 窗口与预算保护方案",
        "",
        f"1. **最高 Saved% 冠军（接近无损逼近 `Order-Scan`）**：**`{recs['max_saved']['method']}`** — 5-set **`{recs['max_saved']['mean5_macro']:.2f}`**（ΔOS `{recs['max_saved']['d_os_macro']:+.2f}`），P0 `{recs['max_saved']['P0_macro']:.2f}({recs['max_saved']['P0_micro']:.2f})`，Tok `{recs['max_saved']['mean5_tok']:.2f}%`（P0 `{recs['max_saved']['P0_tok']:.2f}%`, `${recs['max_saved']['P0_usd']:.3f}`），S2 `{recs['max_saved']['S2_macro']:.2f}`，P1Conf `0.00%`，LOO `dom=0`。",
        f"2. **均衡帕累托膝点（强于 `e23` 且大幅节省 Token，无 `1.1/K`）**：**`{recs['pareto_knee_mid']['method']}`** — 5-set **`{recs['pareto_knee_mid']['mean5_macro']:.2f}`**（ΔOS `{recs['pareto_knee_mid']['d_os_macro']:+.2f}`），P0 `{recs['pareto_knee_mid']['P0_macro']:.2f}({recs['pareto_knee_mid']['P0_micro']:.2f})`，Tok `{recs['pareto_knee_mid']['mean5_tok']:.2f}%`（P0 `{recs['pareto_knee_mid']['P0_tok']:.2f}%`, `${recs['pareto_knee_mid']['P0_usd']:.3f}`），S2 `{recs['pareto_knee_mid']['S2_macro']:.2f}`，P1Conf `0.00%`，LOO `dom=0`。",
        f"3. **高省费展示点（`Tok% ≥ 60%`）**：**`{recs['high_tok_60']['method']}`** — 5-set **`{recs['high_tok_60']['mean5_macro']:.2f}`**（ΔOS `{recs['high_tok_60']['d_os_macro']:+.2f}`），P0 `{recs['high_tok_60']['P0_macro']:.2f}({recs['high_tok_60']['P0_micro']:.2f})`，Tok `{recs['high_tok_60']['mean5_tok']:.2f}%`（P0 `{recs['high_tok_60']['P0_tok']:.2f}%`, `${recs['high_tok_60']['P0_usd']:.3f}`），S2 `{recs['high_tok_60']['S2_macro']:.2f}`，P1Conf `0.00%`，LOO `dom=0`。",
        "",
        "## 6. 网格覆盖诊断（`Primary/P0` 与 `SwapS2/P0`）",
        "",
        "| Setting | Task | M | Grid | Policies | F0 cov% | s1/s2% | n_safe | n_tight | StructConf |",
        "| :--- | :--- | :---: | :--- | ---: | ---: | :---: | ---: | ---: | ---: |",
    ]
    for g in grid_cov:
        if g["grid"] in ("W1b_obsAB", "W1f_obsAB_s1agree", "W2_cov_first", "W2_s1agree_cov", "W2d_safe_only_s1"):
            lines.append(
                f"| {g['setting']} | {g['task']} | {g['M']} | {g['grid']} | {g['n_policies']} | {g['f0_cov_pct']:.1f} | "
                f"{g['f0_s1_pct']:.1f}/{g['f0_s2_pct']:.1f} | {g['n_safe']} | {g['n_tight']} | {g['struct_conflicts']} |"
            )
    lines.append("")
    (OUT_DIR / "report.md").write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------


def main() -> int:
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Diagnostics: D5a/D5b + grid coverage
    print("=== Step 1: D5a/D5b power-floor diagnostics & W1/W2 grid coverage ===", flush=True)
    d5_diag = diagnose_d5()
    grid_cov = diagnose_grid_coverage()
    (CKPT_DIR / "d5_diag.json").write_text(json.dumps(d5_diag, indent=2, ensure_ascii=False), encoding="utf-8")
    _csv_write(CKPT_DIR / "grid_coverage.csv", grid_cov)
    print(f"D5b toy counterexample found: {d5_diag['D5b_toy_counterexample'] is not None}", flush=True)
    for row in d5_diag["D5a"]:
        if row["setting"] == "Primary/P0":
            print(f"  D5a P0/{row['task']}: b={row['b']} cap1={row['cap1']} p0={row['p0_at_n+1']}", flush=True)
    for row in d5_diag["D5b"]:
        if row["setting"] == "Primary/P0":
            print(f"  D5b P0/{row['task']}: thresh={row['threshold']} M0={row['M0_log_wealth_zero_loss']} pass={row['nontrivial_pass_draws_of_20']}/20", flush=True)

    # 2. Phase 1 specs + Safety Audit
    phase1_specs = build_phase1_specs()
    # Mark D5b skipped from label-blind/masked-replay fail spam only? No, keep checking it too!
    print("\n=== Step 2: Phase 1 Safety Audits ===", flush=True)
    safety_p1 = run_safety_audits(phase1_specs, "phase1")
    (CKPT_DIR / "safety_p1.json").write_text(json.dumps(safety_p1, indent=2, ensure_ascii=False), encoding="utf-8")
    if safety_p1["label_blind_fail"] > 0 or safety_p1["masked_replay_fail"] > 0 or safety_p1["run_clear_eq_fail"] > 0:
        print("CRITICAL: Phase 1 safety audit failed! Check errors above.", flush=True)
        return 1

    # 3. Phase 1 Screen (80 draws x 5 settings + 5-draw LOO)
    print("\n=== Step 3: Phase 1 Screen (34 specs, 80 draws x 5 settings, 5-draw LOO) ===", flush=True)
    p1_rows = _run_parallel(phase1_specs, SCREEN_DRAWS, SCREEN_LOO_DRAWS, "phase1_screen80")
    p1_by_setting, p1_mean = aggregate_rows(p1_rows)
    best_w1, best_w2, extra_w2 = _pick_best_grids(p1_mean)
    print(f"Picked W3 base grids: best_w1={best_w1}, best_w2={best_w2}, extra_w2={extra_w2}", flush=True)

    # 4. Phase 2: W3 Asymmetric cap1 sweep
    w3_specs = build_w3_specs(best_w1, best_w2, extra_w2)
    print(f"\n=== Step 4: Phase 2 W3 Asymmetric cap1 Sweep ({len(w3_specs)} specs) ===", flush=True)
    # Audit representative W3 specs (including extreme rho_E=1, rho_tight=0 and sqrt)
    rep_w3 = [s for s in w3_specs if (s.rho_E in (0.5, "sqrt", 1.0) and s.rho_tight in (0.0, 0.5, 1.0))]
    safety_p2 = run_safety_audits(rep_w3, "w3_rep")
    (CKPT_DIR / "safety_p2.json").write_text(json.dumps(safety_p2, indent=2, ensure_ascii=False), encoding="utf-8")
    if safety_p2["label_blind_fail"] > 0 or safety_p2["masked_replay_fail"] > 0 or safety_p2["run_clear_eq_fail"] > 0:
        print("CRITICAL: W3 safety audit failed!", flush=True)
        return 1

    w3_rows = _run_parallel(w3_specs, SCREEN_DRAWS, SCREEN_LOO_DRAWS, f"phase2_w3_{best_w1}_{best_w2}_{extra_w2}")

    # 4b. Phase 2b: W4 Proportional-Budget Pass-1 CRC
    w4_specs = build_w4_prop_specs(best_w1, best_w2)
    print(f"\n=== Step 4b: Phase 2b W4 Proportional-Budget Pass-1 Sweep ({len(w4_specs)} specs) ===", flush=True)
    safety_w4 = run_safety_audits(w4_specs, "w4_prop")
    (CKPT_DIR / "safety_w4.json").write_text(json.dumps(safety_w4, indent=2, ensure_ascii=False), encoding="utf-8")
    if safety_w4["label_blind_fail"] > 0 or safety_w4["masked_replay_fail"] > 0:
        print("CRITICAL: W4 safety audit failed!", flush=True)
        return 1
    w4_rows = _run_parallel(w4_specs, SCREEN_DRAWS, SCREEN_LOO_DRAWS, f"phase2b_w4_prop_{best_w1}_{best_w2}")

    all_screen_rows = p1_rows + w3_rows + w4_rows
    all_screen_by_setting, all_screen_mean = aggregate_rows(all_screen_rows)

    # Verify strict 0% conflict & 0 LOO dom across all W1/W2/W3/W4
    w_bad = [
        r["method"] for r in all_screen_mean
        if r["family"] in ("W1", "W2", "W3", "W4")
        and (r["loo_dom"] > 0 or r["budget_exceed"] > 0 or r["p1_revised"] > 0 or r["mean5_p1_conflict"] > 0.0)
    ]
    if w_bad:
        print(f"CRITICAL: W violations found: {w_bad}", flush=True)
        return 1

    _csv_write(OUT_DIR / "by_task.csv", all_screen_rows)
    _csv_write(OUT_DIR / "summary.csv", all_screen_mean)
    _csv_write(CKPT_DIR / "summary_by_setting_screen.csv", all_screen_by_setting)

    # 5. Select Top 10 Pareto + Promote to 200 draws x 5 settings + 10-draw LOO
    top10_names = _select_top10(all_screen_mean)
    print(f"\n=== Step 5: Promote Top 10 + Refs + Hist comparisons to {PROMOTE_DRAWS} draws ===", flush=True)
    print("Top 10:", top10_names, flush=True)

    spec_map = {s.name: s for s in phase1_specs + w3_specs + w4_specs}
    ref_promote = [
        "Order-Scan (Agree+C5)",
        "Order-Scan (Agree)",
        "Rank-Balance",
        "Balance scan",
        "D3_exact_half",
        "E2_consensus_localgrid",
        "E3_eff_local_order",
        "Hist_D3_exact_half",
        "Hist_E2_consensus_localgrid",
        "Hist_E3_eff_local_order",
    ]
    promote_specs = [spec_map[nm] for nm in ref_promote + top10_names]
    # Also evaluate Top 3 screen winners on Historical Agree_scan (without C5)
    top3_screen_w = [
        _pick_top3_recs([r for r in all_screen_mean if r["method"] in top10_names])[k]["method"]
        for k in ("max_saved", "pareto_knee_mid", "high_tok_60")
    ]
    for nm in list(dict.fromkeys(top3_screen_w)):
        base_sp = spec_map[nm]
        promote_specs.append(replace(base_sp, name=f"Hist_{nm}", family="Hist", use_obsAB_ag=False))

    # Full safety audit on promoted W specs (all 10 + Hist versions)
    promote_w_specs = [s for s in promote_specs if s.family in ("W1", "W2", "W3", "W4") or (s.family == "Hist" and s.grid_kind.startswith(("W1", "W2")))]
    safety_top = run_safety_audits(promote_w_specs, "top10_promoted_v2")
    if safety_top["label_blind_fail"] > 0 or safety_top["masked_replay_fail"] > 0 or safety_top["run_clear_eq_fail"] > 0:
        print("CRITICAL: Promoted Top 10 safety audit failed!", flush=True)
        return 1

    top200_rows = _run_parallel(promote_specs, PROMOTE_DRAWS, PROMOTE_LOO_DRAWS, "phase3_top200_v2")
    top200_by_setting, top200_mean = aggregate_rows(top200_rows)
    loso_rows = run_loso_check(top200_by_setting, top10_names)

    top10_200_mean = [r for r in top200_mean if r["method"] in top10_names]
    recs = _pick_top3_recs(top10_200_mean)

    _csv_write(OUT_DIR / "top_200.csv", top200_mean)
    _csv_write(CKPT_DIR / "top_200_by_setting.csv", top200_by_setting)
    _csv_write(CKPT_DIR / "top_200_by_task.csv", top200_rows)
    _csv_write(CKPT_DIR / "loso_200.csv", loso_rows)

    total_elapsed = time.perf_counter() - t_start
    write_report(
        total_elapsed=total_elapsed,
        d5_diag=d5_diag,
        grid_cov=grid_cov,
        safety_p1=safety_p1,
        safety_p2=safety_p2,
        safety_w4=safety_w4,
        safety_top=safety_top,
        best_w1=best_w1,
        best_w2=best_w2,
        extra_w2=extra_w2,
        screen_mean=all_screen_mean,
        top10_names=top10_names,
        top200_mean=top200_mean,
        top200_by_setting=top200_by_setting,
        top200_by_task=top200_rows,
        loso_rows=loso_rows,
        recs=recs,
    )

    print(f"\n=== Track 2 COMPLETE in {total_elapsed:.1f}s ===", flush=True)
    for k, v in recs.items():
        print(
            f"  REC {k}: {v['method']} | 5-set={v['mean5_macro']:.2f} (dOS={v['d_os_macro']:+.2f}) "
            f"| Tok={v['mean5_tok']:.2f}% | P0={v['P0_macro']:.2f} ({v['P0_tok']:.2f}%, ${v['P0_usd']:.3f}) "
            f"| S2={v['S2_macro']:.2f} | dom={v['loo_dom']}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
