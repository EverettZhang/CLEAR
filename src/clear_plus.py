"""Unified production CLEAR+ routers (zero-fit & Stage-C locked recipes).

Standalone module depending only on stdlib, numpy, and sibling ``src`` modules.
Never reads unaudited labels, never modifies legacy ``core``/``recovery``/``scoring``
behavior, and accepts optional A4 5-sample ``sample_margin`` (defaults to zeros).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from .core import CAPS, Batch, Decision, Grid, budget, membership, scan, tie_keys
from .recovery import admits, agreement, paired_ranks
from .scoring import CLASSES, FIN, JOINT_TASKS, SAMPLES, canonical


@dataclass(frozen=True)
class ClearPlusSpec:
    name: str
    stage_c_name: str
    kind: str  # "scan" or "clear"
    order_kind: str  # "s5_signfix_lex", "s1_logodds", "s5_sM_clip"
    alpha: float = 0.5
    eta: float = 1.0
    lam_pos: float = 0.8
    lam_neg: float = 0.2
    clip_neg_logit: bool = True
    margin_tie: bool = True
    grid_kind: str = "none"  # "none", "W1f", or "W1c" (local-consensus)
    require_local_agree: bool = False
    prune_ghost: bool = False
    tight: bool = True
    skew_guard_z: float | None = None
    cap_global_mode: str = "0.50b"  # "0.50b" or "0.75b"
    gamma_E: float | None = None
    c_slack: float = 0.0
    tP1: bool = False
    shared_res: bool = True
    gr_passes: tuple[str, ...] = ()
    joint_mode: str = "none"  # "none" or "free"
    use_obsA_fin: bool = True
    use_obsAB_ag: bool = True
    filter_invalid: bool = True


_GR_M1_L1_MR: tuple[str, ...] = ("M1", "L1", "Mr")

_SPECS_LIST: tuple[ClearPlusSpec, ...] = (
    ClearPlusSpec(
        name="Scan-S5clip-GR",
        stage_c_name="Scan_S5clip_GR",
        kind="scan",
        order_kind="s1_logodds",
        alpha=0.5,
        eta=1.0,
        lam_pos=0.8,
        lam_neg=0.2,
        clip_neg_logit=True,
        margin_tie=True,
        grid_kind="none",
        gr_passes=_GR_M1_L1_MR,
        joint_mode="none",
    ),
    ClearPlusSpec(
        name="CLEAR-Pro",
        stage_c_name="Pro_W1c_g0.5_gp",
        kind="clear",
        order_kind="s1_logodds",
        alpha=0.5,
        eta=1.0,
        lam_pos=0.8,
        lam_neg=0.2,
        clip_neg_logit=True,
        margin_tie=True,
        grid_kind="W1c",
        require_local_agree=True,
        prune_ghost=True,
        tight=True,
        skew_guard_z=None,
        cap_global_mode="0.50b",
        gamma_E=0.5,
        c_slack=0.0,
        tP1=False,
        shared_res=True,
        gr_passes=_GR_M1_L1_MR,
        joint_mode="free",
    ),
    ClearPlusSpec(
        name="CLEAR-Pro-Bal",
        stage_c_name="Pro_W1c_g0.75_gp",
        kind="clear",
        order_kind="s1_logodds",
        alpha=0.5,
        eta=1.0,
        lam_pos=0.8,
        lam_neg=0.2,
        clip_neg_logit=True,
        margin_tie=True,
        grid_kind="W1c",
        require_local_agree=True,
        prune_ghost=True,
        tight=True,
        skew_guard_z=None,
        cap_global_mode="0.50b",
        gamma_E=0.75,
        c_slack=0.0,
        tP1=False,
        shared_res=True,
        gr_passes=_GR_M1_L1_MR,
        joint_mode="free",
    ),
    ClearPlusSpec(
        name="CLEAR-Zero",
        stage_c_name="CLEAR_Zero_W1c_g1_tP1_gp",
        kind="clear",
        order_kind="s5_signfix_lex",
        alpha=0.5,
        eta=1.0,
        lam_pos=0.8,
        lam_neg=0.2,
        clip_neg_logit=False,
        margin_tie=True,
        grid_kind="W1c",
        require_local_agree=True,
        prune_ghost=True,
        tight=True,
        skew_guard_z=None,
        cap_global_mode="0.50b",
        gamma_E=1.0,
        c_slack=0.0,
        tP1=True,
        shared_res=True,
        gr_passes=_GR_M1_L1_MR,
        joint_mode="free",
    ),
    ClearPlusSpec(
        name="CLEAR-Eco",
        stage_c_name="Eco_W1f_skew_0.75b_gp",
        kind="clear",
        order_kind="s1_logodds",
        alpha=0.5,
        eta=1.0,
        lam_pos=0.8,
        lam_neg=0.2,
        clip_neg_logit=True,
        margin_tie=True,
        grid_kind="W1f",
        require_local_agree=False,
        prune_ghost=True,
        tight=True,
        skew_guard_z=2.0,
        cap_global_mode="0.75b",
        gamma_E=1.0,
        c_slack=1.0,
        tP1=False,
        shared_res=True,
        gr_passes=_GR_M1_L1_MR,
        joint_mode="free",
    ),
    ClearPlusSpec(
        name="Scan-S5clip",
        stage_c_name="Scan_S5clip",
        kind="scan",
        order_kind="s1_logodds",
        alpha=0.5,
        eta=1.0,
        lam_pos=0.8,
        lam_neg=0.2,
        clip_neg_logit=True,
        margin_tie=True,
        grid_kind="none",
        gr_passes=(),
        joint_mode="none",
    ),
    ClearPlusSpec(
        name="Scan-S5zero",
        stage_c_name="Scan_S5zero",
        kind="scan",
        order_kind="s5_signfix_lex",
        alpha=0.5,
        eta=1.0,
        lam_pos=0.8,
        lam_neg=0.2,
        clip_neg_logit=False,
        margin_tie=True,
        grid_kind="none",
        gr_passes=(),
        joint_mode="none",
    ),
    ClearPlusSpec(
        name="Scan-S5zero-GR",
        stage_c_name="Scan_S5zero_GR",
        kind="scan",
        order_kind="s5_signfix_lex",
        alpha=0.5,
        eta=1.0,
        lam_pos=0.8,
        lam_neg=0.2,
        clip_neg_logit=False,
        margin_tie=True,
        grid_kind="none",
        gr_passes=_GR_M1_L1_MR,
        joint_mode="none",
    ),
)

SPECS: dict[str, ClearPlusSpec] = {s.name: s for s in _SPECS_LIST}
METHODS: tuple[str, ...] = tuple(s.name for s in _SPECS_LIST)
LOCKED_METHODS: tuple[str, ...] = (
    "Scan-S5clip-GR",
    "CLEAR-Pro",
    "CLEAR-Pro-Bal",
    "CLEAR-Zero",
    "CLEAR-Eco",
)


# ---------------------------------------------------------------------------
# Observable helpers & probability transforms
# ---------------------------------------------------------------------------

def q_smoothed(s: np.ndarray, alpha: float) -> np.ndarray:
    """Beta(alpha, alpha) posterior mean for K=5 binomial self-consistency."""
    return (SAMPLES * s + alpha) / (SAMPLES + 2.0 * alpha)


def logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-9, 1.0 - 1e-9)
    return np.log(pc / (1.0 - pc))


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


def _agnews_obs_ab_bool(x: Batch, j: int) -> np.ndarray:
    oa, ob = _obs_ab_ag(x, j)
    return (oa > 0) | (ob > 0)


def _local_valid(x: Batch, j: int) -> np.ndarray:
    """Observable local output validity for 0-indexed stage j < M."""
    preds = x.pred[:, j]
    valid = np.array([str(p).strip() != "" for p in preds], dtype=bool)
    if x.task in FIN:
        valid &= np.array([canonical(x.task, p) is not None for p in preds], dtype=bool)
    return valid


def compute_need(
    x: Batch,
    q: int,
    *,
    use_obsA_fin: bool = True,
    use_obsAB_ag: bool = True,
    filter_invalid: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (need, best_need, valid_mask) using only observable signals.

    Never reads loss[:, :, 0], loss[:, :, 2], or gold.
    """
    need = x.g.copy()
    best_need = x.g.copy()
    if use_obsA_fin and x.task in FIN:
        need[:, 1] = x.loss[:, q, 1]
        best_need[:, 1] = 0
    if use_obsAB_ag and x.task == "AGNews":
        pred_q = x.pred[:, q - 1]
        need[:, 1] = x.g[:, 1] * np.array([p == "Sports" for p in pred_q], dtype=np.int8)
        need[:, 2] = x.g[:, 2] * np.array([p == "Business" for p in pred_q], dtype=np.int8)
        best_need[:, 1] = 0
        best_need[:, 2] = 0
    valid_mask = np.ones(x.N, dtype=bool)
    if filter_invalid:
        valid_mask &= np.array([str(p).strip() != "" for p in x.pred[:, q - 1]], dtype=bool)
    return need, best_need, valid_mask


def pair_ranks(real_keys: list[np.ndarray], best_keys: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Wrap paired_ranks for arbitrary finite lexsort key lists."""
    pairs = []
    for v, bv in zip(real_keys, best_keys, strict=True):
        if not np.all(np.isfinite(v)) or not np.all(np.isfinite(bv)):
            raise ValueError("Non-finite rank key encountered")
        pairs.append((v, bv))
    r, br = paired_ranks(pairs)
    return r, br


def sym_skew_guard(x: Batch, z: float = 2.0) -> tuple[np.ndarray, list[str]]:
    """Unlabeled permutation-symmetric binomial skew guard.

    For x.task in CLASSES, flags class c iff ALL local stages j in 0..M-2 satisfy:
        p_j(c) > 1/K_c + z * sqrt((1/K_c)*(1 - 1/K_c)/N).
    Excludes items whose highest local stage pred[:, M-2] == c from Pass-1 local exit.
    """
    keep = np.ones(x.N, dtype=bool)
    triggered: list[str] = []
    if x.task in CLASSES:
        labels = CLASSES[x.task]
        p0 = 1.0 / float(len(labels))
        thr = p0 + float(z) * math.sqrt(p0 * (1.0 - p0) / float(x.N))
        for c in labels:
            if all(float((x.pred[:, j] == c).mean()) > thr for j in range(x.M - 1)):
                triggered.append(c)
                keep &= x.pred[:, x.M - 2] != c
    return keep, triggered


def _structural_conflict_count(grid: Grid) -> int:
    tbl = grid.table
    keys = grid.keys
    bad = 0
    for i in range(tbl.shape[1]):
        nz = np.unique(tbl[:, i])
        nz = nz[nz > 0]
        if len(nz) > 1 and len(np.unique(keys[i, nz])) > 1:
            bad += 1
    return bad


# ---------------------------------------------------------------------------
# Conflict-free Pass-1 LocalGrid (W1f) & W4_prop_slack caps
# ---------------------------------------------------------------------------

class ConflictFreeLocalGrid(Grid):
    """Conflict-free local-only Pass-1 grid (W1f / W1c) with optional SymSkewGuard."""

    def __init__(
        self,
        x: Batch,
        *,
        require_local_agree: bool = False,
        skew_guard_z: float | None = None,
        tie: np.ndarray | None = None,
    ):
        self.x = x
        self.keys = x.equivalence("sound")
        self.tables = None
        self.grid_kind = "W1c" if require_local_agree else "W1f"
        self.require_local_agree = require_local_agree
        self.skew_guard_z = skew_guard_z
        tie_arr = tie_keys(x.N) if tie is None else tie

        if skew_guard_z is not None:
            skew_keep, self.skew_triggered = sym_skew_guard(x, z=skew_guard_z)
        else:
            skew_keep, self.skew_triggered = np.ones(x.N, dtype=bool), []

        def _base_elig(j: int) -> np.ndarray:
            elig = _local_valid(x, j) & (_obs_a_fin(x, j) == 0) & (x.s[:, j] == 1.0)
            oa, ob = _obs_ab_ag(x, j)
            elig &= (oa == 0) & (ob == 0)
            elig &= skew_keep
            return elig

        if x.M == 3:
            local_agree = self.keys[:, 1] == self.keys[:, 2]
            elig0 = _base_elig(0) & local_agree
            elig1 = (_base_elig(1) & local_agree) if require_local_agree else _base_elig(1)
            conflict_both = elig0 & elig1 & (~local_agree)
            elig0 = elig0 & (~conflict_both)
            eligs = (elig0, elig1)
            sizes = (13, 9)
        elif x.M == 2:
            local_agree = np.zeros(x.N, dtype=bool)
            eligs = (_base_elig(0),)
            sizes = (22,)
        else:
            raise ValueError(f"Unsupported M={x.M}")

        tok_in0 = np.maximum(1.0, x.tok[:, 0, 0].astype(np.float64))
        exits = []
        for j, (elig, size) in enumerate(zip(eligs, sizes, strict=True)):
            if x.M == 3:
                order = np.lexsort((tie_arr, -x.s[:, 1 - j], ~local_agree, -x.s[:, j]))
            else:
                order = np.lexsort((tie_arr, -x.s[:, 0]))
            ids = order[elig[order]]
            rank = np.full(x.N, x.N, dtype=np.int64)
            rank[ids] = np.arange(len(ids))
            cuts = np.unique(np.linspace(0, len(ids), size).round().astype(int))
            exits.append(rank < cuts[:, None])

        if x.M == 3:
            actions = np.where(exits[0][:, None], 1, 2 * exits[1][None, :]).reshape(-1, x.N)
            tok_saved = (actions > 0).astype(np.float64) @ tok_in0
            order = np.lexsort((-tok_saved, -(actions == 1).sum(1), -(actions > 0).sum(1)))
        else:
            actions = exits[0].astype(np.int8)
            order = np.argsort(-(actions > 0).sum(1), kind="stable")

        self.table = actions[order].astype(np.int8)
        assert (self.table[-1] == 0).all(), f"W1f/{x.task}: last policy must be all-zero review"
        self.t = np.arange(len(order))
        self.u = np.full(len(order), np.inf)
        self.tracks = len(order)
        self.structural_conflicts = _structural_conflict_count(self)
        assert self.structural_conflicts == 0, f"W1f/{x.task}: conflict={self.structural_conflicts}"

    def actions(self, k, rows, x=None):
        return self.table[k, rows]


def _cap_global_vec(b: np.ndarray, mode: str) -> np.ndarray:
    b = np.asarray(b, dtype=np.int64)
    if mode == "0.50b":
        return b // 2
    if mode == "0.75b":
        return np.floor(0.75 * b.astype(np.float64) + 1e-12).astype(np.int64)
    raise ValueError(f"Unknown cap_global_mode: {mode}")


def prune_nonclosing_policies(
    grid: ConflictFreeLocalGrid,
    cap1: np.ndarray,
    x: Batch,
    maxima: np.ndarray | None = None,
) -> tuple[ConflictFreeLocalGrid, np.ndarray, np.ndarray]:
    """Audit- and label-independent pruning of non-closing Pass-1 ("ghost") policies.

    A non-empty policy k whose local cap cap1[k] cannot cover the worst-case
    observable loss of any item it releases can never close a window (Eq. 4),
    yet can still enter F(S) and lock Pass-2 prefixes. Removing such policies
    prior to observing S satisfies Assumption A3 and preserves Theorem 1.
    """
    from copy import copy as _copy

    cap_arr = np.asarray(cap1, dtype=np.int64)
    is_2d = cap_arr.ndim == 2
    K = len(grid.table)
    keep = np.zeros(K, dtype=bool)
    keep[-1] = True  # always preserve all-review closer
    for k in range(K - 1):
        a = grid.table[k]
        nz = np.flatnonzero(a > 0)
        if len(nz) == 0:
            continue
        ck = cap_arr[k] if is_2d else cap_arr
        if ck[0] < 1:
            continue
        need = x.g[nz] if maxima is None else maxima[nz, a[nz]]
        if (need <= ck).all(axis=1).any():
            keep[k] = True
    if keep.all():
        return grid, cap_arr, keep
    g2 = _copy(grid)
    g2.table = grid.table[keep]
    g2.t = np.arange(len(g2.table))
    g2.u = np.full(len(g2.table), np.inf)
    g2.tracks = len(g2.table)
    cap2 = cap_arr[keep] if is_2d else cap_arr
    return g2, cap2, keep


def compute_cap1(
    x: Batch, b: np.ndarray, spec: ClearPlusSpec, grid: ConflictFreeLocalGrid | None = None
) -> np.ndarray:
    """Compute 1D cap_global or 2D W4_prop_slack cap1_mat (K, R), label- and audit-independent."""
    cap_g = _cap_global_vec(b, spec.cap_global_mode)
    if spec.gamma_E is None:
        return cap_g
    if grid is None or not hasattr(grid, "table"):
        raise ValueError(f"{spec.name}: W4_prop_slack requires ConflictFreeLocalGrid")
    b_f = np.asarray(b, dtype=np.float64)
    p_k = (grid.table > 0).mean(axis=1)
    mat = np.broadcast_to(cap_g, (len(p_k), len(b))).copy()

    rad_0 = np.sqrt(np.maximum(0.0, b_f[0] * p_k * (1.0 - p_k)))
    raw_0 = np.floor(float(spec.gamma_E) * b_f[0] * p_k + float(spec.c_slack) * rad_0 + 1e-12).astype(np.int64)
    mat[:, 0] = np.minimum(cap_g[0], raw_0)

    if spec.tP1:
        for r in range(1, len(b)):
            is_relaxed = (CAPS[r] > 0.05) or (x.task in FIN and r == 1)
            if not is_relaxed:
                rad_r = np.sqrt(np.maximum(0.0, b_f[r] * p_k * (1.0 - p_k)))
                raw_r = np.floor(1.0 * b_f[r] * p_k + float(spec.c_slack) * rad_r + 1e-12).astype(np.int64)
                mat[:, r] = np.minimum(cap_g[r], raw_r)
    return mat


# ---------------------------------------------------------------------------
# Ranking keys (exact parity with Stage B / Stage C locked specs)
# ---------------------------------------------------------------------------

def _local_weights(x: Batch, eta: float) -> np.ndarray:
    w = np.zeros(x.M - 1, dtype=np.float64)
    for j in range(x.M - 1):
        raw = float(np.mean(x.s[:, j].astype(np.float64)))
        w[j] = float(np.clip(raw ** eta, 0.0, 1.0))
    return w


def _s1_logodds_score(
    x: Batch, *, alpha: float, eta: float, lam_pos: float, lam_neg: float, clip_neg_logit: bool
) -> tuple[np.ndarray, np.ndarray]:
    q = q_smoothed(x.s, alpha)
    q_max = float(q_smoothed(np.array([1.0]), alpha)[0])
    l_max = float(logit(np.array([q_max]))[0])
    w = _local_weights(x, eta) if eta > 0.0 else np.ones(x.M - 1, dtype=np.float64)
    score = logit(q[:, -1]).copy()
    best_score = np.full(x.N, l_max, dtype=np.float64)
    for j in range(x.M - 1):
        eq = agreement(x, j, x.M - 1).astype(np.float64)
        lj = logit(q[:, j])
        if clip_neg_logit:
            lj = np.maximum(0.0, lj)
        pos_t = w[j] * lam_pos * lj
        neg_t = -w[j] * lam_neg * lj
        score += np.where(eq > 0.5, pos_t, neg_t)
        best_score += np.maximum(pos_t, neg_t)
    return score, best_score


def compute_rank_keys(
    x: Batch,
    spec: ClearPlusSpec,
    tie: np.ndarray,
    margin: np.ndarray,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Compute (real_keys, best_keys) for lexsort; smaller key = higher priority."""
    N, M = x.N, x.M
    zeros = np.zeros(N, dtype=np.float64)
    top_neg = -np.ones(N, dtype=np.float64)
    obs_a = x.loss[:, M, 1].astype(np.float64) if (spec.use_obsA_fin and x.task in FIN) else zeros
    ok = spec.order_kind

    if ok == "s5_signfix_lex":
        q = q_smoothed(x.s, spec.alpha)
        real = [obs_a, -x.s[:, -1]]
        best = [zeros, top_neg]
        for j in reversed(range(M - 1)):
            eq = agreement(x, j, M - 1).astype(np.float64)
            signed_q = (2.0 * eq - 1.0) * q[:, j]
            real.append(-signed_q)
            best.append(-q[:, j])
        if spec.margin_tie:
            real.append(-margin[:, -1])
            best.append(top_neg)
        real.append(tie)
        best.append(tie)
        return real, best

    if ok == "s1_logodds":
        sc, bsc = _s1_logodds_score(
            x,
            alpha=spec.alpha,
            eta=spec.eta,
            lam_pos=spec.lam_pos,
            lam_neg=spec.lam_neg,
            clip_neg_logit=spec.clip_neg_logit,
        )
        real = [obs_a, -sc]
        best = [zeros, -bsc]
        if spec.margin_tie:
            real.append(-margin[:, -1])
            best.append(top_neg)
        real.append(tie)
        best.append(tie)
        return real, best

    if ok == "s5_sM_clip":
        q = q_smoothed(x.s, spec.alpha)
        w = _local_weights(x, spec.eta) if spec.eta > 0.0 else np.ones(M - 1, dtype=np.float64)
        sc = zeros.copy()
        bsc = zeros.copy()
        for j in range(M - 1):
            eq = agreement(x, j, M - 1).astype(np.float64)
            lj = np.maximum(0.0, logit(q[:, j]))
            pos_t = w[j] * spec.lam_pos * lj
            neg_t = -w[j] * spec.lam_neg * lj
            sc += np.where(eq > 0.5, pos_t, neg_t)
            bsc += np.maximum(pos_t, neg_t)
        real = [obs_a, -x.s[:, -1], -sc]
        best = [zeros, top_neg, -bsc]
        if spec.margin_tie:
            real.append(-margin[:, -1])
            best.append(top_neg)
        real.append(tie)
        best.append(tie)
        return real, best

    raise ValueError(f"Unknown order_kind: {ok}")


# ---------------------------------------------------------------------------
# Gated-Relay (M1 -> L1 -> Mr) + free Joint recovery + lazy Order-Scan
# ---------------------------------------------------------------------------

def _local_stage_setup_strict(
    x: Batch, q_local: int, tie: np.ndarray, margin: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    j = q_local - 1
    assert 0 <= j < x.M - 1
    valid = _local_valid(x, j)
    obs_a_bad = (x.loss[:, q_local, 1] != 0) if x.task in FIN else np.zeros(x.N, dtype=bool)
    obs_ab_bad = _agnews_obs_ab_bool(x, j)
    need, _, _ = compute_need(x, q_local, use_obsA_fin=True, use_obsAB_ag=True, filter_invalid=False)
    elig = valid & (~obs_a_bad) & (~obs_ab_bad) & (x.s[:, j] == 1.0)
    prio_ok = (~(valid & (~obs_a_bad) & (~obs_ab_bad))).astype(np.int8)
    if x.M == 3:
        local_agree = (~agreement(x, 0, 1).astype(bool)).astype(np.int8)
        order = np.lexsort((tie, -margin[:, j], -x.s[:, 1 - j], -x.s[:, j], local_agree, prio_ok))
    else:
        order = np.lexsort((tie, -margin[:, j], -x.s[:, j], prio_ok))
    rank = np.argsort(order)
    return rank, need, elig


def build_gr_passes(
    x: Batch,
    pass_codes: tuple[str, ...],
    late_rank: np.ndarray,
    late_best_rank: np.ndarray,
    late_need: np.ndarray,
    late_best_need: np.ndarray,
    late_valid_mask: np.ndarray,
    tie: np.ndarray,
    margin: np.ndarray,
) -> list[dict[str, Any]]:
    M = x.M
    vm = np.array([str(p).strip() != "" for p in x.pred[:, M - 1]], dtype=bool)
    oa_m = (x.loss[:, M, 1] == 0) if x.task in FIN else np.ones(x.N, dtype=bool)
    ab_m = ~_agnews_obs_ab_bool(x, M - 1)
    l1_r, l1_n, l1_e = _local_stage_setup_strict(x, M - 1, tie, margin)

    passes: list[dict[str, Any]] = []
    for code in pass_codes:
        if code == "M1":
            el = vm & late_valid_mask & oa_m & ab_m & (x.s[:, M - 1] == 1.0)
            passes.append({
                "code": code, "q": M, "is_late": True,
                "rank": late_rank, "best_rank": late_best_rank,
                "need": late_need, "best_need": late_best_need, "elig": el,
            })
        elif code == "Mr":
            passes.append({
                "code": code, "q": M, "is_late": True,
                "rank": late_rank, "best_rank": late_best_rank,
                "need": late_need, "best_need": late_best_need, "elig": late_valid_mask,
            })
        elif code == "L1":
            passes.append({
                "code": code, "q": M - 1, "is_late": False,
                "rank": l1_r, "best_rank": l1_r,
                "need": l1_n, "best_need": l1_n, "elig": l1_e,
            })
        else:
            raise ValueError(f"Unknown GR pass code: {code}")
    return passes


def _build_gr_ledgers(
    x: Batch, deferred: np.ndarray, residual: np.ndarray, passes: list[dict[str, Any]]
) -> list[tuple[np.ndarray, np.ndarray]]:
    rem_s = deferred
    bal = residual
    ledgers: list[tuple[np.ndarray, np.ndarray]] = []
    for p in passes:
        if bal[0] <= 0 or len(rem_s) == 0:
            ledgers.append((np.empty(0, dtype=p["rank"].dtype), bal[None, :].copy()))
            continue
        cands = rem_s[p["elig"][rem_s]]
        if len(cands) == 0:
            ledgers.append((np.empty(0, dtype=p["rank"].dtype), bal[None, :].copy()))
            continue
        pool = scan(x, cands, p["rank"], bal, p["q"], need=p["need"])
        ledgers.append(pool)
        adm_s = p["elig"][rem_s] & admits(pool, p["rank"], rem_s, p["need"])
        rem_s = rem_s[~adm_s]
        bal = pool[1][-1]
    return ledgers


def _eval_gr_z(
    rows: np.ndarray, ledgers: list[tuple[np.ndarray, np.ndarray]], passes: list[dict[str, Any]]
) -> np.ndarray:
    z = np.zeros(len(rows), dtype=np.int8)
    rem = np.ones(len(rows), dtype=bool)
    for p, pool in zip(passes, ledgers, strict=True):
        if not rem.any():
            break
        if pool[1][-1][0] <= 0 and len(pool[0]) == 0:
            continue
        try_mask = rem & p["elig"][rows]
        if try_mask.any():
            acc = admits(pool, p["rank"], rows[try_mask], p["need"])
            idx = np.flatnonzero(try_mask)[acc]
            z[idx] = p["q"]
            rem[idx] = False
    return z


def _run_order_scan(
    x: Batch,
    S: np.ndarray,
    b: np.ndarray,
    rank: np.ndarray,
    need: np.ndarray,
    *,
    best_rank: np.ndarray,
    best_need: np.ndarray,
    valid_mask: np.ndarray,
) -> Decision:
    audit = membership(x.N, S)
    I = np.flatnonzero(~audit)
    called = audit.copy()
    S_valid = S[valid_mask[S]]
    primary = scan(x, S_valid, rank, b, x.M, need=need)
    possible = admits(primary, best_rank, I, best_need)
    called[I[possible]] = True
    accepted = np.zeros(len(I), dtype=bool)
    acc_mask = admits(primary, rank, I[possible], need) & valid_mask[I[possible]]
    accepted[possible] = acc_mask
    action = np.zeros(x.N, dtype=np.int8)
    action[I[accepted]] = x.M
    return Decision(action, called)


def _run_gated_relay(
    x: Batch,
    S: np.ndarray,
    b: np.ndarray,
    passes: list[dict[str, Any]],
    *,
    grid: ConflictFreeLocalGrid | None = None,
    cap1: np.ndarray | None = None,
    tight: bool = True,
    shared_res: bool = True,
    maxima: np.ndarray | None = None,
    joint_tables: np.ndarray | None = None,
    joint_mode: str = "none",
    counts: np.ndarray | None = None,
) -> Decision:
    audit = membership(x.N, S)
    I = np.flatnonzero(~audit)
    b = np.asarray(b, dtype=np.int64)
    called = audit.copy()
    p1 = np.zeros(x.N, dtype=np.int8)
    conflicts = 0
    is_2d = False
    cap1_arr = None

    if grid is None:
        agree = np.ones(len(I), dtype=bool)
        end = np.zeros(len(I), dtype=int)
        last = np.zeros(len(I), dtype=np.int8)
        d = np.zeros(len(I), dtype=int)
        first = np.zeros(len(I), dtype=np.int8)
        F = np.array([0], dtype=int)
        slack = b[None, :].copy()
        C = None
    else:
        C = grid.counts(S) if counts is None else counts
        cap1_arr = np.asarray(cap1, dtype=np.int64)
        is_2d = cap1_arr.ndim == 2
        F = np.flatnonzero((C <= cap1_arr).all(axis=1))
        if len(F) == 0:
            raise ValueError(f"{x.task}: empty feasible Pass-1 set ({'2D' if is_2d else '1D'} cap1)")
        slack = (cap1_arr[F] - C[F]) if is_2d else (cap1_arr - C[F])
        eff_maxima = maxima if (tight and x.task in JOINT_TASKS) else None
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
            called[rows] |= np.isfinite(grid.u[k]) & ((a == x.M) | (a == 0))
            conflict = (a != 0) & (grid.keys[rows, a] != first[pending])
            agree[pending[conflict]] = False
            stop |= conflict
            end[pending[stop]] = pos
            last[pending[stop]] = a[stop]
            pending = pending[~stop]
        d = F[end]
        p1[I] = np.where(agree, last, 0)
        conflicts = int((~agree).sum())

    action = p1.copy()
    pool_mask = agree & (last == 0) & (p1[I] == 0)
    pools: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
    p_counts = {p["code"]: 0 for p in passes}

    for d_val in np.unique(d[pool_mask]):
        group = np.flatnonzero(pool_mask & (d == d_val))
        rows = I[group]
        if grid is None:
            deferred = S
            residual = b
        else:
            deferred = S[grid.actions(d_val, S) == 0]
            if shared_res:
                residual = np.maximum(0, b - C[d_val])
            else:
                cap_d = cap1_arr[d_val] if is_2d else cap1_arr
                residual = np.maximum(0, b - cap_d)
        ledgers = _build_gr_ledgers(x, deferred, residual, passes)
        pools[int(d_val)] = ledgers
        empty = end[group] == 0
        already = np.zeros(len(rows), dtype=bool)
        for p, pool in zip(passes, ledgers, strict=True):
            rem_idx = np.flatnonzero(~already)
            if not len(rem_idx):
                break
            rows_rem = rows[rem_idx]
            if p["is_late"]:
                possible = admits(pool, p["best_rank"], rows_rem, p["best_need"])
                called[rows_rem[possible]] = True
                adm_mask = np.zeros(len(rem_idx), dtype=bool)
                if possible.any():
                    cand_rows = rows_rem[possible]
                    adm_mask[possible] = p["elig"][cand_rows] & admits(pool, p["rank"], cand_rows, p["need"])
            else:
                adm_mask = p["elig"][rows_rem] & admits(pool, p["rank"], rows_rem, p["need"])
            hit = rem_idx[adm_mask]
            already[hit] = True
            ok = np.ones(len(hit), dtype=bool) if grid is None else (
                empty[hit] | (grid.keys[rows[hit], p["q"]] == first[group[hit]])
            )
            take = hit[ok]
            action[rows[take]] = p["q"]
            p_counts[p["code"]] += int(len(take))

    joint_rec = 0
    if joint_mode == "free" and grid is not None and x.task in JOINT_TASKS:
        unresolved = (action[I] == 0) & called[I]
        if unresolved.any():
            eff_maxima = maxima if (tight and x.task in JOINT_TASKS) else None
            jt = grid.joint_tables() if joint_tables is None else joint_tables
            re_pending = np.flatnonzero(~agree)
            end_j = end.copy()
            last_j = last.copy()
            for pos, k in enumerate(F):
                if not len(re_pending):
                    break
                rows_r = I[re_pending]
                a_r = grid.actions(k, rows_r)
                need_r = x.g[rows_r] if eff_maxima is None else eff_maxima[rows_r, a_r]
                stop_r = (a_r == 0) | (need_r <= slack[pos]).all(axis=1)
                end_j[re_pending[stop_r]] = pos
                last_j[re_pending[stop_r]] = a_r[stop_r]
                re_pending = re_pending[~stop_r]
            d_j = F[end_j]
            need_z = unresolved & (last_j == 0)
            z_j = np.zeros(len(I), dtype=np.int8)
            for d_val in np.unique(d_j[need_z]):
                group = np.flatnonzero(need_z & (d_j == d_val))
                rows = I[group]
                if int(d_val) not in pools:
                    deferred = S[grid.actions(d_val, S) == 0]
                    if shared_res:
                        residual = np.maximum(0, b - C[d_val])
                    else:
                        cap_d = cap1_arr[d_val] if is_2d else cap1_arr
                        residual = np.maximum(0, b - cap_d)
                    pools[int(d_val)] = _build_gr_ledgers(x, deferred, residual, passes)
                z_j[group] = _eval_gr_z(rows, pools[int(d_val)], passes)
            J = np.flatnonzero(unresolved)
            I_u = I[J]
            allowed = np.ones((len(J), x.M), dtype=bool)
            for table in jt:
                pend_j = np.arange(len(I_u))
                for pos, k in enumerate(F):
                    if not len(pend_j):
                        break
                    rows_u = I_u[pend_j]
                    a_u = grid.actions(k, rows_u)
                    win = (table[rows_u, a_u] <= slack[pos]).all(axis=1)
                    if win.any():
                        idx_w = pend_j[win]
                        z_eff = np.where(a_u[win] == 0, z_j[J[idx_w]], a_u[win])
                        allowed[idx_w] &= (
                            table[I_u[idx_w], 1:] <= table[I_u[idx_w], z_eff][:, None]
                        ).all(axis=2)
                        pend_j = pend_j[~win]
                assert len(pend_j) == 0, f"Joint left {len(pend_j)} items unmatched"
            cert = allowed.any(axis=1)
            action[I_u] = np.where(cert, allowed.argmax(axis=1) + 1, 0).astype(np.int8)
            joint_rec = int(cert.sum())
    elif joint_mode not in ("none", "free"):
        raise ValueError(f"Unsupported joint_mode: {joint_mode}")

    p_local_rec = sum(v for k, v in p_counts.items() if k.startswith("L"))
    p_late_rec = sum(v for k, v in p_counts.items() if k.startswith("M"))
    return Decision(
        action,
        called,
        p1=p1,
        widths=(end + 1) if grid is not None else None,
        info={
            "conflicts": conflicts,
            "p2_rec": p_late_rec,
            "p3_rec": p_local_rec,
            "joint_rec": joint_rec,
            "closers": len(pools),
        },
    )


# ---------------------------------------------------------------------------
# Public router
# ---------------------------------------------------------------------------

def _validate_margin(x: Batch, sample_margin: np.ndarray | None) -> np.ndarray:
    if sample_margin is None:
        return np.zeros((x.N, x.M), dtype=np.float64)
    arr = np.asarray(sample_margin, dtype=np.float64)
    if arr.shape != (x.N, x.M):
        raise ValueError(f"sample_margin shape {arr.shape} != expected {(x.N, x.M)}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("sample_margin contains non-finite values")
    if np.any((arr < -1e-12) | (arr > 1.0 + 1e-12)):
        raise ValueError("sample_margin entries must lie in [0, 1]")
    return arr


class ClearPlusRouter:
    """Audit-independent cache & runner for unified CLEAR+ methods.

    Parameters
    ----------
    x : Batch
        Input batch. Unaudited labels in ``x.gold`` and ``x.loss[:, :, (0, 2)]``
        (plus ``x.loss[:, :, 1]`` on non-FIN tasks) are never read.
    method : str
        One of ``METHODS``.
    sample_margin : np.ndarray | None, optional
        A4 5-sample probability margin ``p_(1) - p_(2)`` of shape ``(N, M)`` in ``[0, 1]``.
        Defaults to all zeros when omitted (preserves exact LOO, label-blindness,
        and masked-replay honesty).
    """

    def __init__(
        self,
        x: Batch,
        method: str = "CLEAR-Pro",
        sample_margin: np.ndarray | None = None,
        *,
        spec: ClearPlusSpec | None = None,
    ):
        if spec is None:
            if method not in SPECS:
                raise ValueError(f"Unknown CLEAR+ method: {method!r}. Expected one of {METHODS}")
            self.spec = SPECS[method]
            self.method = method
        else:
            self.spec = spec
            self.method = spec.name
        self.x = x
        self.margin = _validate_margin(x, sample_margin)
        self.tie = tie_keys(x.N)

        self.need, self.best_need, self.valid_mask = compute_need(
            x,
            x.M,
            use_obsA_fin=self.spec.use_obsA_fin,
            use_obsAB_ag=self.spec.use_obsAB_ag,
            filter_invalid=self.spec.filter_invalid,
        )
        real_k, best_k = compute_rank_keys(x, self.spec, self.tie, self.margin)
        self.rank, self.best_rank = pair_ranks(real_k, best_k)

        self.grid: ConflictFreeLocalGrid | None = None
        self.joint_tables: np.ndarray | None = None
        self.maxima: np.ndarray | None = None
        if self.spec.kind == "clear":
            self.grid = ConflictFreeLocalGrid(
                x,
                require_local_agree=self.spec.require_local_agree,
                skew_guard_z=self.spec.skew_guard_z,
                tie=self.tie,
            )
            if (self.spec.tight or self.spec.joint_mode != "none") and x.task in JOINT_TASKS:
                self.joint_tables = self.grid.joint_tables()
                self.maxima = self.joint_tables.max(axis=0)

        self.gr_passes_cfg: list[dict[str, Any]] | None = None
        if self.spec.gr_passes:
            self.gr_passes_cfg = build_gr_passes(
                x,
                self.spec.gr_passes,
                self.rank,
                self.best_rank,
                self.need,
                self.best_need,
                self.valid_mask,
                self.tie,
                self.margin,
            )

        self._cap1_cache: dict[tuple[int, ...], tuple[ConflictFreeLocalGrid | None, np.ndarray, np.ndarray | None]] = {}

    def _get_grid_and_cap1(
        self, b: np.ndarray
    ) -> tuple[ConflictFreeLocalGrid | None, np.ndarray, np.ndarray | None]:
        b_arr = np.asarray(b, dtype=np.int64)
        key = tuple(int(v) for v in b_arr.tolist())
        if key not in self._cap1_cache:
            cap1 = compute_cap1(self.x, b_arr, self.spec, self.grid)
            if self.spec.prune_ghost and self.grid is not None:
                eff_max = self.maxima if (self.spec.tight and self.x.task in JOINT_TASKS) else None
                g_eff, cap_eff, keep = prune_nonclosing_policies(self.grid, cap1, self.x, eff_max)
                self._cap1_cache[key] = (g_eff, cap_eff, keep)
            else:
                self._cap1_cache[key] = (self.grid, cap1, None)
        return self._cap1_cache[key]

    def _get_cap1(self, b: np.ndarray) -> np.ndarray:
        _, cap_eff, _ = self._get_grid_and_cap1(b)
        return cap_eff

    def run(
        self,
        S: np.ndarray,
        b: np.ndarray | None = None,
        *,
        counts: np.ndarray | None = None,
    ) -> Decision:
        b_arr = budget(len(S), CAPS) if b is None else np.asarray(b, dtype=np.int64)
        if self.gr_passes_cfg is not None:
            if self.grid is not None:
                g_eff, cap1, keep = self._get_grid_and_cap1(b_arr)
                c_eff = counts[keep] if (counts is not None and keep is not None) else counts
            else:
                g_eff, cap1, c_eff = None, None, counts
            return _run_gated_relay(
                self.x,
                S,
                b_arr,
                self.gr_passes_cfg,
                grid=g_eff,
                cap1=cap1,
                tight=self.spec.tight,
                shared_res=self.spec.shared_res,
                maxima=self.maxima,
                joint_tables=self.joint_tables,
                joint_mode=self.spec.joint_mode,
                counts=c_eff,
            )
        return _run_order_scan(
            self.x,
            S,
            b_arr,
            self.rank,
            self.need,
            best_rank=self.best_rank,
            best_need=self.best_need,
            valid_mask=self.valid_mask,
        )
