"""Zero-fit formula registry covering baselines and Families A-F (M=2 and M=3)."""
from __future__ import annotations

from dataclasses import dataclass
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import gammaln
from scipy.stats import rankdata

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from data_utils import BatchContext  # noqa: E402
from engine import (  # noqa: E402
    TokenCostGrid,
    UniversalLocalGrid,
    _local_retry_setup,
    compute_need,
    log_wealth_stop_fn,
    pair_ranks,
    run_clear,
    run_order_scan,
    verify_loo,
)
from src.baselines import critical  # noqa: E402
from src.core import Batch, CAPS, Decision, Grid, budget  # noqa: E402
from src.recovery import Router, agreement  # noqa: E402
from src.scoring import FIN, JOINT_TASKS, TASKS, canonical  # noqa: E402

SAMPLES_K = 5


# ---------------------------------------------------------------------------
# Zero-fit probability smoothing and statistical helpers
# ---------------------------------------------------------------------------

def q_smoothed(s: np.ndarray, alpha: float) -> np.ndarray:
    """Beta(alpha, alpha) posterior mean for K=5 binomial self-consistency."""
    return (SAMPLES_K * s + alpha) / (SAMPLES_K + 2.0 * alpha)


def wilson_lower(s: np.ndarray, z: float, n: int = SAMPLES_K) -> np.ndarray:
    """One-sided/two-sided Wilson score lower bound for proportion p_hat=s."""
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (s + z2 / (2.0 * n)) / denom
    rad = (z / denom) * np.sqrt(np.maximum(0.0, s * (1.0 - s) / n + z2 / (4.0 * n * n)))
    return np.clip(center - rad, 1e-6, 1.0 - 1e-6)


def logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-9, 1.0 - 1e-9)
    return np.log(pc / (1.0 - pc))


def _binom_logpmf(k: np.ndarray, n: int, p: float) -> np.ndarray:
    pc = float(np.clip(p, 1e-6, 1.0 - 1e-6))
    return (
        gammaln(n + 1)
        - gammaln(k + 1)
        - gammaln(n - k + 1)
        + k * np.log(pc)
        + (n - k) * np.log(1.0 - pc)
    )


def _canon_matrix(x: Batch) -> np.ndarray:
    """Build per-item equivalence-class integers using canonical(task, pred) ONLY.

    If canonical returns None (unparseable FIN scalar), each (i, j) gets a unique
    negative ID so unparseable outputs never agree with anything else.
    """
    codes = np.zeros((x.N, x.M), dtype=np.int32)
    for i in range(x.N):
        seen: dict[object, int] = {}
        for j in range(x.M):
            ck = canonical(x.task, x.pred[i, j])
            if ck is None:
                codes[i, j] = -(j + 1)
            else:
                if ck not in seen:
                    seen[ck] = len(seen)
                codes[i, j] = seen[ck]
    return codes


def dawid_skene_post(x: Batch, max_iter: int = 50, tol: float = 1e-8) -> np.ndarray:
    """B5: Unsupervised permutation-invariant EM over unlabeled D = S U I.

    Uses ONLY (pred, k=round(5*s)). NO model names, NO labels, NO audit flags.
    Symmetric identical initialization across all M stages breaks symmetry purely
    through the self-consistency counts k_{i,j} and cross-stage consensus.
    """
    N, M = x.N, x.M
    codes = _canon_matrix(x)
    k = np.rint(SAMPLES_K * x.s).astype(np.float64)
    # Candidate states per item: 0..M-1 (mapped to distinct non-negative codes) + OTHER (slot M).
    # Build (N, M, M+1) indicator match[i, j, c]: does stage j predict class c?
    # For negative codes (unparseable), they cannot match any valid true class -> match only False.
    n_states = M + 1
    state_valid = np.zeros((N, n_states), dtype=bool)
    match = np.zeros((N, M, n_states), dtype=bool)
    for c in range(M):
        state_valid[:, c] = (codes == c).any(axis=1)
        match[:, :, c] = codes == c
    state_valid[:, M] = True  # OTHER (none of the proposed outputs is correct)
    L_i = np.maximum(1.0, state_valid[:, :M].sum(axis=1).astype(np.float64))

    # Symmetric deterministic init across all stages.
    r = np.full(M, 0.65, dtype=np.float64)
    t1 = np.full(M, 0.85, dtype=np.float64)
    t0 = np.full(M, 0.35, dtype=np.float64)
    pi_other = 0.20

    post = np.zeros((N, n_states), dtype=np.float64)
    for _ in range(max_iter):
        log_joint = np.full((N, n_states), -np.inf, dtype=np.float64)
        log_prior_valid = np.log(np.maximum(1e-9, (1.0 - pi_other) / L_i))
        log_prior_other = np.log(max(1e-9, pi_other))
        for c in range(M):
            log_joint[:, c] = np.where(state_valid[:, c], log_prior_valid, -np.inf)
        log_joint[:, M] = log_prior_other

        for j in range(M):
            ll_hit = np.log(r[j]) + _binom_logpmf(k[:, j], SAMPLES_K, t1[j])
            ll_miss = np.log((1.0 - r[j]) / M) + _binom_logpmf(k[:, j], SAMPLES_K, t0[j])
            log_joint += np.where(match[:, j, :], ll_hit[:, None], ll_miss[:, None])

        mx = np.max(log_joint, axis=1, keepdims=True)
        w = np.exp(np.where(np.isfinite(log_joint), log_joint - mx, -np.inf))
        post = w / np.sum(w, axis=1, keepdims=True)

        # M-step: stage accuracy and conditional binomial self-consistency rates.
        p_correct = np.einsum("ijc,ic->ij", match.astype(np.float64), post)  # (N, M)
        r_new = np.clip((p_correct.sum(axis=0) + 1.0) / (N + 2.0), 0.05, 0.95)
        k_sum = (k * p_correct).sum(axis=0)
        n_hit = p_correct.sum(axis=0) * SAMPLES_K
        k_miss = (k * (1.0 - p_correct)).sum(axis=0)
        n_miss = (1.0 - p_correct).sum(axis=0) * SAMPLES_K
        t1_new = np.clip((k_sum + 0.5) / (n_hit + 1.0), 0.05, 0.98)
        t0_new = np.clip((k_miss + 0.5) / (n_miss + 1.0), 0.02, 0.95)
        pi_new = float(np.clip((post[:, M].sum() + 0.5) / (N + 1.0), 0.02, 0.50))

        delta = max(
            float(np.max(np.abs(r_new - r))),
            float(np.max(np.abs(t1_new - t1))),
            float(np.max(np.abs(t0_new - t0))),
            abs(pi_new - pi_other),
        )
        r, t1, t0, pi_other = r_new, t1_new, t0_new, pi_new
        if delta < tol:
            break

    # Posterior probability that the late stage (M-1) matches the latent true class.
    p_late = np.einsum("ic,ic->i", match[:, M - 1, :].astype(np.float64), post)
    return logit(p_late)


def tri_consistency_score(x: Batch) -> np.ndarray:
    """B6: Closed-form spectral/triangle-consistency reliability weighting."""
    M = x.M
    q = q_smoothed(x.s, 0.5)
    if M == 3:
        e01 = agreement(x, 0, 1).astype(np.float64)
        e02 = agreement(x, 0, 2).astype(np.float64)
        e12 = agreement(x, 1, 2).astype(np.float64)
        a01 = float(np.clip(e01.mean(), 0.05, 0.95))
        a02 = float(np.clip(e02.mean(), 0.05, 0.95))
        a12 = float(np.clip(e12.mean(), 0.05, 0.95))
        c = np.clip(
            [
                np.sqrt(a01 * a02 / a12),
                np.sqrt(a01 * a12 / a02),
                np.sqrt(a02 * a12 / a01),
            ],
            0.05,
            0.95,
        )
        eq_to_late = [e02, e12, np.ones(x.N, dtype=np.float64)]
    else:
        # M=2 fallback: triangle formula needs 3 voters; use mean self-consistency.
        c = np.clip(q.mean(axis=0), 0.05, 0.95)
        e01 = agreement(x, 0, 1).astype(np.float64)
        eq_to_late = [e01, np.ones(x.N, dtype=np.float64)]
    score = np.zeros(x.N, dtype=np.float64)
    for j in range(M):
        p_marg = np.clip(c[j] * q[:, j] + (1.0 - c[j]) * (1.0 - q[:, j]), 1e-6, 1.0 - 1e-6)
        score += (2.0 * eq_to_late[j] - 1.0) * logit(p_marg)
    return score


def _pct_rank_higher_better(v: np.ndarray) -> np.ndarray:
    return (rankdata(v, method="average") - 0.5) / float(len(v))


def _rrf_higher_better(v: np.ndarray, k0: float = 60.0) -> np.ndarray:
    # rankdata gives N for largest value; convert to 1 for largest.
    r = float(len(v)) + 1.0 - rankdata(v, method="average")
    return 1.0 / (k0 + r)


def _agree_keys(x: Batch, obs_a: np.ndarray, tie: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
    top_neg = -np.ones(x.N, dtype=np.float64)
    zeros = np.zeros(x.N, dtype=np.float64)
    real = [obs_a, -x.s[:, -1]]
    best = [zeros, top_neg]
    if x.M == 3:
        e23 = agreement(x, 1, 2).astype(np.float64)
        e13 = agreement(x, 0, 2).astype(np.float64)
        real += [-e23, -x.s[:, 1], -e13, -x.s[:, 0], tie]
        best += [top_neg, -x.s[:, 1], top_neg, -x.s[:, 0], tie]
    else:
        e12 = agreement(x, 0, 1).astype(np.float64)
        real += [-e12, -x.s[:, 0], tie]
        best += [top_neg, -x.s[:, 0], tie]
    return real, best


# ---------------------------------------------------------------------------
# Formula specification and registry
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FormulaSpec:
    name: str
    family: str
    kind: str  # "scan", "clear", "recovery"
    requires_all_late: bool = False
    use_obsA_fin: bool = True
    use_obsAB_ag: bool = False
    filter_invalid: bool = False
    canon_ban_fin: bool = False
    grid_kind: str = "standard"  # "standard", "tok_cost", "local_consensus", "local_eff"
    cap1_mode: str = "half"      # "full", "reserve1", "sqrt", "half", "asym_sqrt", "asym_half", "hypergeom", "log_wealth"
    shared_res: bool = True
    tight: bool = True
    secondary_stage: str | None = None
    conflict_reuse: bool = False
    joint_stage2: bool = False
    order_kind: str = "agree"
    experimental: bool = False
    note: str = ""


BASELINE_SPECS = (
    FormulaSpec("Late(orig)", "Base", "scan", use_obsA_fin=False, order_kind="late_orig"),
    FormulaSpec("Late(obsA)", "Base", "scan", use_obsA_fin=True, order_kind="late_obsA"),
    FormulaSpec("Agree_scan", "Base", "scan", use_obsA_fin=True, order_kind="agree"),
    FormulaSpec(
        "CLEAR(orig)", "Base", "clear", use_obsA_fin=False,
        cap1_mode="full", tight=False, order_kind="clear_orig",
    ),
    FormulaSpec(
        "CLEAR+T+obsA(0.50b)", "Base", "clear", use_obsA_fin=True,
        cap1_mode="half", tight=True, order_kind="clear_obsA_bonus",
        note="obsA + round(s_M + 0.05*e_{1,M}, 12) bonus order (historical CLEAR+T+obsA)",
    ),
    FormulaSpec(
        "CLEAR+T+obsA+e23(0.50b)", "Base", "clear", use_obsA_fin=True,
        cap1_mode="half", tight=True, order_kind="agree",
    ),
    FormulaSpec("Rank-Balance", "Recovery", "recovery", note="3-stage only (src.recovery)"),
    FormulaSpec("Balance scan", "Recovery", "recovery", note="3-stage only (src.recovery)"),
)

FAMILY_A_SPECS = (
    FormulaSpec("A1_jeffreys", "A", "scan", order_kind="a1_jeffreys", note="monotone equiv to Late(obsA)"),
    FormulaSpec("A1_laplace", "A", "scan", order_kind="a1_laplace", note="monotone equiv to Late(obsA)"),
    FormulaSpec("A2_wilson_1.0", "A", "scan", order_kind="a2_wilson_1.0", note="monotone equiv to Late(obsA)"),
    FormulaSpec("A2_wilson_1.96", "A", "scan", order_kind="a2_wilson_1.96", note="monotone equiv to Late(obsA)"),
    FormulaSpec("A1_laplace_B2", "A", "scan", order_kind="b2_laplace", note="Laplace smoothing inside B2"),
    FormulaSpec("A2_wilson_1.0_B2", "A", "scan", order_kind="b2_wilson_1.0", note="Wilson z=1.0 inside B2"),
    FormulaSpec("A2_wilson_1.96_B2", "A", "scan", order_kind="b2_wilson_1.96", note="Wilson z=1.96 inside B2"),
    FormulaSpec("A3_valid_tail", "A", "scan", order_kind="a3_valid_tail"),
    FormulaSpec("A3_valid_ban", "A", "scan", filter_invalid=True, order_kind="late_obsA"),
    FormulaSpec("A3_canon_ban", "A", "scan", filter_invalid=True, canon_ban_fin=True, order_kind="late_obsA"),
    FormulaSpec("A4_entropy", "A", "scan", order_kind="a4_entropy"),
    FormulaSpec("A4_margin", "A", "scan", order_kind="a4_margin"),
)

FAMILY_B_SPECS = (
    FormulaSpec("B1_votes_primary", "B", "scan", order_kind="b1_votes_primary"),
    FormulaSpec("B1_votes_tie", "B", "scan", order_kind="b1_votes_tie"),
    FormulaSpec("B2_nb_logodds", "B", "scan", order_kind="b2_jeffreys"),
    FormulaSpec("B3_conf_agree", "B", "scan", order_kind="b3_conf_agree"),
    FormulaSpec("B3_geom_agree", "B", "scan", order_kind="b3_geom_agree"),
    FormulaSpec("B4_harmonic", "B", "scan", order_kind="b4_harmonic"),
    FormulaSpec("B5_dawid_skene", "B", "scan", requires_all_late=True, order_kind="b5_ds"),
    FormulaSpec("B6_tri_consistency", "B", "scan", requires_all_late=True, order_kind="b6_tri"),
    FormulaSpec("B7_outlier_penalty", "B", "scan", order_kind="b7_outlier"),
)

FAMILY_C_SPECS = (
    FormulaSpec("C1_inv_budget", "C", "scan", order_kind="c1_inv_budget"),
    FormulaSpec("C2_sparsity_shadow", "C", "scan", order_kind="c2_sparsity_shadow"),
    FormulaSpec("C3_tight_lex", "C", "scan", order_kind="c3_tight_lex"),
    FormulaSpec("C4_borda", "C", "scan", requires_all_late=True, order_kind="c4_borda"),
    FormulaSpec("C4_rrf", "C", "scan", requires_all_late=True, order_kind="c4_rrf"),
    FormulaSpec("C5_agnews_obsAB", "C", "scan", use_obsAB_ag=True, order_kind="late_obsA"),
    FormulaSpec("C5_agnews_obsAB_agree", "C", "scan", use_obsAB_ag=True, order_kind="agree"),
)

FAMILY_D_SPECS = (
    FormulaSpec("D1_reserve1", "D", "clear", cap1_mode="reserve1", tight=True, order_kind="agree"),
    FormulaSpec("D2_sqrt_reserve", "D", "clear", cap1_mode="sqrt", tight=True, order_kind="agree"),
    FormulaSpec("D3_exact_half", "D", "clear", cap1_mode="half", shared_res=True, tight=True, order_kind="agree"),
    FormulaSpec("D3_split_half", "D", "clear", cap1_mode="half", shared_res=False, tight=True, order_kind="agree"),
    FormulaSpec("D4_asym_sqrt", "D", "clear", cap1_mode="asym_sqrt", tight=True, order_kind="agree"),
    FormulaSpec("D4_asym_half", "D", "clear", cap1_mode="asym_half", tight=True, order_kind="agree"),
    FormulaSpec("D5a_hypergeom_sym", "D", "clear", cap1_mode="hypergeom", tight=True, order_kind="agree"),
    FormulaSpec("D5b_log_wealth", "D", "clear", cap1_mode="log_wealth", tight=True, order_kind="agree"),
)

FAMILY_E_SPECS = (
    FormulaSpec(
        "E1_tok_cost_grid", "E", "clear", requires_all_late=True,
        grid_kind="tok_cost", cap1_mode="half", tight=True, order_kind="agree",
    ),
    FormulaSpec(
        "E2_consensus_localgrid", "E", "clear",
        grid_kind="local_consensus", cap1_mode="half", tight=True, order_kind="agree",
    ),
    FormulaSpec(
        "E3_eff_local_order", "E", "clear",
        grid_kind="local_eff", cap1_mode="half", tight=True, order_kind="agree",
    ),
    FormulaSpec(
        "E4_stage2_joint", "E", "clear",
        grid_kind="standard", cap1_mode="half", tight=True, joint_stage2=True, order_kind="agree",
    ),
    FormulaSpec(
        "E4_fin_stage2_retry", "E", "clear",
        grid_kind="standard", cap1_mode="half", tight=True, secondary_stage="fin", order_kind="agree",
    ),
)

FAMILY_F_SPECS = (
    FormulaSpec(
        "F1a_conflict_reuse", "F", "clear", experimental=True,
        grid_kind="standard", cap1_mode="half", tight=True, conflict_reuse=True, order_kind="agree",
        note="Experimental; expected to fail LOO (dom > 0)",
    ),
    FormulaSpec(
        "F1b_alltask_stage2_reuse", "F", "clear", experimental=True,
        grid_kind="standard", cap1_mode="half", tight=True, secondary_stage="all", order_kind="agree",
        note="M=3 all-task stage-2 retry on rejected items",
    ),
)

ALL_SPECS: dict[str, FormulaSpec] = {
    s.name: s
    for s in (
        *BASELINE_SPECS,
        *FAMILY_A_SPECS,
        *FAMILY_B_SPECS,
        *FAMILY_C_SPECS,
        *FAMILY_D_SPECS,
        *FAMILY_E_SPECS,
        *FAMILY_F_SPECS,
    )
}


def compute_rank_keys(
    ctx: BatchContext, spec: FormulaSpec, b_ref: np.ndarray | None = None
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Compute (real_keys, best_keys) for lexsort; smaller key = higher priority."""
    x = ctx.x
    N, M = x.N, x.M
    tie = ctx.tie
    zeros = np.zeros(N, dtype=np.float64)
    obs_a = x.loss[:, M, 1].astype(np.float64) if (spec.use_obsA_fin and x.task in FIN) else zeros
    best_obs_a = zeros
    s_M = x.s[:, -1]
    top_neg = -np.ones(N, dtype=np.float64)
    ok_kind = spec.order_kind

    if ok_kind == "late_orig":
        return [-s_M, tie], [top_neg, tie]
    if ok_kind == "late_obsA":
        return [obs_a, -s_M, tie], [best_obs_a, top_neg, tie]
    if ok_kind == "agree":
        return _agree_keys(x, obs_a, tie)
    if ok_kind == "clear_orig":
        val = np.round(s_M + 0.05 * x.e, 12)
        return [-val, tie], [-(1.05 * np.ones(N)), tie]
    if ok_kind == "clear_obsA_bonus":
        val = np.round(s_M + 0.05 * x.e, 12)
        return [obs_a, -val, tie], [best_obs_a, -(1.05 * np.ones(N)), tie]
    if ok_kind == "a1_jeffreys":
        q = q_smoothed(s_M, 0.5)
        qm = float(q_smoothed(np.array([1.0]), 0.5)[0])
        return [obs_a, -q, tie], [best_obs_a, -np.full(N, qm), tie]
    if ok_kind == "a1_laplace":
        q = q_smoothed(s_M, 1.0)
        qm = float(q_smoothed(np.array([1.0]), 1.0)[0])
        return [obs_a, -q, tie], [best_obs_a, -np.full(N, qm), tie]
    if ok_kind in ("a2_wilson_1.0", "a2_wilson_1.96"):
        z = 1.0 if ok_kind.endswith("1.0") else 1.96
        w = wilson_lower(s_M, z)
        wm = float(wilson_lower(np.array([1.0]), z)[0])
        return [obs_a, -w, tie], [best_obs_a, -np.full(N, wm), tie]
    if ok_kind == "a3_valid_tail":
        inv = np.array([str(p).strip() == "" for p in x.pred[:, -1]], dtype=np.float64)
        return [obs_a, inv, -s_M, tie], [best_obs_a, zeros, top_neg, tie]
    if ok_kind == "a4_entropy":
        return [obs_a, -s_M, -ctx.norm_ent[:, -1], tie], [best_obs_a, top_neg, top_neg, tie]
    if ok_kind == "a4_margin":
        return [obs_a, -s_M, -ctx.margin[:, -1], tie], [best_obs_a, top_neg, top_neg, tie]

    if ok_kind in ("b1_votes_primary", "b1_votes_tie"):
        votes = np.ones(N, dtype=np.float64)
        for j in range(M - 1):
            votes += agreement(x, j, M - 1).astype(np.float64)
        best_v = -np.full(N, float(M), dtype=np.float64)
        if ok_kind == "b1_votes_primary":
            return [obs_a, -votes, -s_M, tie], [best_obs_a, best_v, top_neg, tie]
        return [obs_a, -s_M, -votes, tie], [best_obs_a, top_neg, best_v, tie]

    if ok_kind in ("b2_jeffreys", "b2_laplace", "b2_wilson_1.0", "b2_wilson_1.96"):
        if ok_kind == "b2_jeffreys":
            q = q_smoothed(x.s, 0.5)
            q_max = float(q_smoothed(np.array([1.0]), 0.5)[0])
        elif ok_kind == "b2_laplace":
            q = q_smoothed(x.s, 1.0)
            q_max = float(q_smoothed(np.array([1.0]), 1.0)[0])
        else:
            z = 1.0 if ok_kind.endswith("1.0") else 1.96
            q = wilson_lower(x.s, z)
            q_max = float(wilson_lower(np.array([1.0]), z)[0])
        score = logit(q[:, -1]).copy()
        best_score = np.full(N, float(logit(np.array([q_max]))[0]), dtype=np.float64)
        for j in range(M - 1):
            eq = agreement(x, j, M - 1).astype(np.float64)
            lj = logit(q[:, j])
            score += (2.0 * eq - 1.0) * lj
            # logit(q_j) can be negative for low s_j, so optimistic bound uses abs().
            best_score += np.abs(lj)
        return [obs_a, -score, tie], [best_obs_a, -best_score, tie]

    if ok_kind == "b3_conf_agree":
        q = q_smoothed(x.s, 0.5)
        q_max = float(q_smoothed(np.array([1.0]), 0.5)[0])
        acc = zeros.copy()
        b_acc = zeros.copy()
        for j in range(M - 1):
            eq = agreement(x, j, M - 1).astype(np.float64)
            acc += q[:, j] * (2.0 * eq - 1.0)
            b_acc += q[:, j]
        score = q[:, -1] + acc / float(M - 1)
        best_score = q_max + b_acc / float(M - 1)
        return [obs_a, -score, tie], [best_obs_a, -best_score, tie]

    if ok_kind == "b3_geom_agree":
        q = q_smoothed(x.s, 0.5)
        q_max = float(q_smoothed(np.array([1.0]), 0.5)[0])
        prod = q[:, -1].copy()
        b_prod = np.full(N, q_max, dtype=np.float64)
        for j in range(M - 1):
            eq = agreement(x, j, M - 1).astype(bool)
            prod *= np.where(eq, q[:, j], 1.0 - q[:, j])
            b_prod *= np.maximum(q[:, j], 1.0 - q[:, j])
        inv_m = 1.0 / float(M)
        return [obs_a, -(prod ** inv_m), tie], [best_obs_a, -(b_prod ** inv_m), tie]

    if ok_kind == "b4_harmonic":
        q = q_smoothed(x.s, 0.5)
        q_max = float(q_smoothed(np.array([1.0]), 0.5)[0])
        e_prev = agreement(x, M - 2, M - 1).astype(np.float64)
        q_prev = q[:, M - 2]
        score = (1.0 + e_prev) / (1.0 / q[:, -1] + e_prev / q_prev)
        best_e0 = np.full(N, q_max, dtype=np.float64)
        best_e1 = 2.0 / (1.0 / q_max + 1.0 / q_prev)
        best_score = np.maximum(best_e0, best_e1)
        return [obs_a, -score, tie], [best_obs_a, -best_score, tie]

    if ok_kind == "b5_ds":
        score = dawid_skene_post(x)
        return [obs_a, -score, tie], [obs_a, -score, tie]

    if ok_kind == "b6_tri":
        score = tri_consistency_score(x)
        return [obs_a, -score, tie], [obs_a, -score, tie]

    if ok_kind == "b7_outlier":
        q = q_smoothed(x.s, 0.5)
        q_max = float(q_smoothed(np.array([1.0]), 0.5)[0])
        if M == 3:
            e01 = agreement(x, 0, 1).astype(bool)
            e02 = agreement(x, 0, 2).astype(bool)
            pen = e01 & (~e02)
            score = np.where(pen, q[:, 2] * (1.0 - np.minimum(q[:, 0], q[:, 1])), q[:, 2])
        else:
            score = q[:, 1]
        return [obs_a, -score, tie], [best_obs_a, -np.full(N, q_max), tie]

    if ok_kind in ("c1_inv_budget", "c2_sparsity_shadow", "c3_tight_lex", "c4_borda", "c4_rrf"):
        p_hat = q_smoothed(s_M, 0.5)
        q_max = float(q_smoothed(np.array([1.0]), 0.5)[0])
        g_tilde = x.g.astype(np.float64)
        best_g = x.g.astype(np.float64)
        if x.task in FIN:
            g_tilde[:, 1] = obs_a
            best_g[:, 1] = 0.0
        b_vec = budget(TASKS[x.task][1]) if b_ref is None else np.asarray(b_ref, dtype=np.float64)

        if ok_kind == "c1_inv_budget":
            w = 1.0 / (b_vec + 1.0)
            c_r = g_tilde @ w
            bc_r = best_g @ w
            u = p_hat / (1e-9 + c_r * (1.0 - p_hat))
            bu = q_max / (1e-9 + bc_r * (1.0 - q_max))
            return [obs_a, -u, tie], [best_obs_a, -bu, tie]

        if ok_kind == "c2_sparsity_shadow":
            # Uses local masks x.g on unlabeled batch D -> zero late leakage!
            w = x.g.mean(axis=0) / np.asarray(CAPS, dtype=np.float64)
            c_r = g_tilde @ w
            bc_r = best_g @ w
            u = p_hat / (1e-9 + c_r * (1.0 - p_hat))
            bu = q_max / (1e-9 + bc_r * (1.0 - q_max))
            return [obs_a, -u, tie], [best_obs_a, -bu, tie]

        if ok_kind == "c3_tight_lex":
            tight_cols = np.asarray(CAPS) <= 0.05
            tc = g_tilde[:, tight_cols].sum(axis=1)
            btc = best_g[:, tight_cols].sum(axis=1)
            return [obs_a, tc, -p_hat, tie], [best_obs_a, btc, -np.full(N, q_max), tie]

        e_prev = agreement(x, M - 2, M - 1).astype(np.float64)
        c_r = g_tilde @ (1.0 / (b_vec + 1.0))
        if ok_kind == "c4_borda":
            score = (
                _pct_rank_higher_better(p_hat)
                + _pct_rank_higher_better(e_prev)
                + _pct_rank_higher_better(-c_r)
            ) / 3.0
        else:
            score = (
                _rrf_higher_better(p_hat)
                + _rrf_higher_better(e_prev)
                + _rrf_higher_better(-c_r)
            )
        return [obs_a, -score, tie], [obs_a, -score, tie]

    raise ValueError(f"Unknown order_kind: {ok_kind}")


def compute_cap1(x: Batch, b: np.ndarray, S: np.ndarray, mode: str) -> np.ndarray:
    """Compute zero-hyperparameter Pass-1 budget vector cap1."""
    b = np.asarray(b, dtype=np.int64)
    if mode == "full":
        return b.copy()
    if mode == "reserve1":
        return np.maximum(0, b - (b >= 2).astype(np.int64))
    if mode == "sqrt":
        return np.maximum(0, b - np.ceil(np.sqrt(b.astype(np.float64))).astype(np.int64))
    if mode == "half":
        return b // 2
    if mode in ("asym_sqrt", "asym_half"):
        base = compute_cap1(x, b, S, "sqrt" if mode == "asym_sqrt" else "half")
        relaxed = np.asarray(CAPS) > 0.05
        if x.task in FIN:
            relaxed[1] = True  # observable arithmetic trace A
        return np.where(relaxed, b, base)
    if mode == "hypergeom":
        n_v = len(S) + 1
        K = budget(x.N, CAPS, pad=0) + 1
        out = np.empty_like(b)
        for r in range(len(b)):
            out[r] = min(int(b[r]), max(0, critical(x.N, n_v, int(K[r]), 0.05)))
        return out
    if mode == "log_wealth":
        return b.copy()
    raise ValueError(f"Unknown cap1_mode: {mode}")


class PreparedRunner:
    """Caches audit-independent objects for fast multi-draw evaluation."""

    def __init__(self, ctx: BatchContext, spec: FormulaSpec, cache: dict[str, Any] | None = None):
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
            filter_invalid=spec.filter_invalid,
            canon_ban_fin=spec.canon_ban_fin,
        )
        rk_key = ("rank", spec.order_kind, spec.use_obsA_fin)
        if rk_key not in self.cache:
            real_k, best_k = compute_rank_keys(ctx, spec)
            self.cache[rk_key] = pair_ranks(real_k, best_k)
        self.rank, self.best_rank = self.cache[rk_key]

        self.grid: Grid | None = None
        self.joint_tables: np.ndarray | None = None
        self.maxima: np.ndarray | None = None
        self.local_rank: np.ndarray | None = None
        self.local_need: np.ndarray | None = None
        self.dynamic_stop_fn = log_wealth_stop_fn() if spec.cap1_mode == "log_wealth" else None

        if spec.kind == "clear":
            gk = ("grid", spec.grid_kind)
            if gk not in self.cache:
                if spec.grid_kind == "standard":
                    self.cache[gk] = Grid(self.x)
                elif spec.grid_kind == "tok_cost":
                    self.cache[gk] = TokenCostGrid(self.x)
                elif spec.grid_kind == "local_consensus":
                    self.cache[gk] = UniversalLocalGrid(self.x, "consensus", ctx.tie)
                elif spec.grid_kind == "local_eff":
                    self.cache[gk] = UniversalLocalGrid(self.x, "efficiency", ctx.tie)
                else:
                    raise ValueError(spec.grid_kind)
            self.grid = self.cache[gk]
            if (spec.tight or spec.joint_stage2) and self.x.task in JOINT_TASKS:
                jk = ("joint", spec.grid_kind)
                if jk not in self.cache:
                    jt = self.grid.joint_tables()
                    self.cache[jk] = (jt, jt.max(axis=0))
                self.joint_tables, self.maxima = self.cache[jk]
            if spec.secondary_stage is not None and self.x.M == 3:
                lk = ("local_retry",)
                if lk not in self.cache:
                    self.cache[lk] = _local_retry_setup(self.x, ctx.tie)
                self.local_rank, self.local_need = self.cache[lk]

    def run(self, S: np.ndarray, b: np.ndarray, counts: np.ndarray | None = None) -> Decision:
        if self.skip_reason is not None:
            raise RuntimeError(f"{self.spec.name} skipped: {self.skip_reason}")
        if self.spec.kind == "recovery":
            return self.router.run(S, b)
        if self.spec.kind == "scan":
            return run_order_scan(
                self.x,
                S,
                b,
                self.rank,
                self.need,
                best_rank=self.best_rank,
                best_need=self.best_need,
                requires_all_late=self.spec.requires_all_late,
                valid_mask=self.valid_mask,
            )
        cap1 = compute_cap1(self.x, b, S, self.spec.cap1_mode)
        return run_clear(
            self.x,
            S,
            b,
            self.grid,
            cap1,
            self.rank,
            self.need,
            best_rank=self.best_rank,
            best_need=self.best_need,
            requires_all_late=self.spec.requires_all_late,
            valid_mask=self.valid_mask,
            tight=self.spec.tight,
            shared_res=self.spec.shared_res,
            secondary_stage=self.spec.secondary_stage,
            conflict_reuse=self.spec.conflict_reuse,
            joint_stage2=self.spec.joint_stage2,
            dynamic_stop_fn=self.dynamic_stop_fn,
            maxima=self.maxima,
            joint_tables=self.joint_tables,
            local_rank=self.local_rank,
            local_need=self.local_need,
            counts=counts,
        )

    def verify(
        self,
        S: np.ndarray,
        b: np.ndarray,
        dec: Decision,
        counts: np.ndarray | None = None,
        draw_idx: int | None = None,
    ) -> dict:
        if self.spec.kind == "recovery":
            from replay_recovery import reference as rr_reference
            rr_reference(self.router, S, b, dec)
            return {"dom": 0, "total": int(self.x.N - len(S)), "budget_exceed": 0,
                    "p1_revised": 0, "first_example": None}
        cap1 = compute_cap1(self.x, b, S, self.spec.cap1_mode) if self.spec.kind == "clear" else None
        return verify_loo(
            self.x,
            S,
            b,
            dec,
            grid=self.grid,
            cap1=cap1,
            rank=self.rank,
            need=self.need,
            valid_mask=self.valid_mask,
            shared_res=self.spec.shared_res,
            secondary_stage=self.spec.secondary_stage,
            local_rank=self.local_rank,
            local_need=self.local_need,
            dynamic_stop_fn=self.dynamic_stop_fn,
            counts=counts,
            task_label=self.x.task,
            draw_idx=draw_idx,
        )
