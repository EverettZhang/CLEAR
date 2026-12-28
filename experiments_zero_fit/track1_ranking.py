"""Track 1: Adaptive Multi-Stage Ranking & Risk Utility Engine (Wave 1).

Evaluates:
- Baselines: Late(orig), Late(obsA), Agree_scan
- Family A (12): A1/A2 smoothing & Wilson, A3 validity, A4 5-sample entropy/margin
- Family B (9): B1 votes, B2 NB log-odds, B3 conf/geom agree, B4 harmonic, B5 DS-EM,
  B6 tri-consistency, B7 outlier penalty
- Family C (7): C1 inv-budget, C2 sparsity shadow, C3 tight lex, C4 borda/rrf,
  C5 AGNews observable A/B bounds
- S1_adapt_logodds: local self-consistency adaptive weighted consensus Log-Odds
- S2_risk_knapsack: 3D risk knapsack utility + C5 + A3 + A4
- S3_local_prior_band: prunable local high-confidence band ordering
- S4 creative zero/low-param prunable variants (PMI-calibrated Bayes factor,
  local unanimous/second-moment weighting, local-only outlier interaction, linear
  prob asymmetric consensus, Agree_scan+C5+A3+A4 control)

Strict constraints:
- Read-only reuse of existing project files.
- seed=2026 only (never touches seed=2027).
- ProcessPoolExecutor strictly capped at workers=4.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass, replace
import io
import json
import os
from pathlib import Path
import sys
import time
import traceback
from typing import Any

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import numpy as np
from scipy.special import expit

THIS_DIR = Path(__file__).resolve().parent
CODE_DIR = THIS_DIR.parent
for _p in (str(THIS_DIR), str(CODE_DIR), str(CODE_DIR / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from data_utils import (  # noqa: E402
    CLEAN_CACHE,
    EXTRACTED_DIR,
    SETTINGS,
    BatchContext,
    ensure_extracted,
    load_sample_stats,
    load_setting,
    make_context,
    tasks_for_setting,
)
from engine import (  # noqa: E402
    _local_valid,
    compute_need,
    pair_ranks,
    run_clear,
    run_order_scan,
    verify_loo,
)
from formulas import (  # noqa: E402
    ALL_SPECS,
    FormulaSpec,
    compute_cap1,
    compute_rank_keys as base_compute_rank_keys,
    dawid_skene_post,
    logit,
    q_smoothed,
    tri_consistency_score,
)
from src.core import Batch, CAPS, Decision, Grid, budget, membership  # noqa: E402
from src.recovery import agreement  # noqa: E402
from src.scoring import FIN, JOINT_TASKS, TASKS, canonical  # noqa: E402
from suites import audits  # noqa: E402

WORKERS = 4
OUT_DIR = CODE_DIR / "results" / "formula_search" / "track1"
CKPT_DIR = OUT_DIR / "ckpt"
MODES = ("Order-Scan", "CLEAR+T(0.50b)")


@dataclass(frozen=True)
class T1Spec:
    """Unified specification for Track 1 formulas (Baselines, A/B/C, S1-S4)."""

    name: str
    family: str
    order_kind: str
    requires_all_late: bool = False
    use_obsA_fin: bool = True
    use_obsAB_ag: bool = False
    filter_invalid: bool = False
    canon_ban_fin: bool = False
    # S1/S2/S3/S4 hyperparameters (global, shared across all tasks/settings)
    alpha: float = 0.5
    eta: float = 1.0
    lam_pos: float = 0.5
    lam_neg: float = 0.5
    clip_neg_logit: bool = False
    val_weight: bool = False
    w_mode: str = "mean_s"  # "mean_s", "mean_s2", "unanim", "inv_budget", "sparsity"
    p_mode: str = "q_jeff"  # "q_jeff", "s1_sym", "s1_asym"
    beta: float = 1.0
    obs_fin_lex: bool = True
    ag_obs_in_u: bool = True
    margin_tie: bool = False
    band_mode: str = "none"  # "none", "s1", "s1_val", "s1_e01"
    s4_mode: str = "none"
    k_eff_cap: float = 10.0
    tri_gam: float = 0.5
    base_spec_name: str | None = None
    note: str = ""

    def need_sig(self) -> tuple:
        return (self.use_obsA_fin, self.use_obsAB_ag, self.filter_invalid, self.canon_ban_fin)

    def rank_sig(self) -> tuple:
        return (
            self.order_kind,
            self.use_obsA_fin,
            self.use_obsAB_ag,
            self.alpha,
            self.eta,
            self.lam_pos,
            self.lam_neg,
            self.clip_neg_logit,
            self.val_weight,
            self.w_mode,
            self.p_mode,
            self.beta,
            self.obs_fin_lex,
            self.ag_obs_in_u,
            self.margin_tie,
            self.band_mode,
            self.s4_mode,
            self.k_eff_cap,
            self.tri_gam,
        )


def _build_specs() -> list[T1Spec]:
    specs: list[T1Spec] = []

    # 1. Baselines + Families A, B, C (exact parity with formulas.py)
    base_names = (
        # Baselines
        "Late(orig)",
        "Late(obsA)",
        "Agree_scan",
        # Family A
        "A1_jeffreys",
        "A1_laplace",
        "A2_wilson_1.0",
        "A2_wilson_1.96",
        "A1_laplace_B2",
        "A2_wilson_1.0_B2",
        "A2_wilson_1.96_B2",
        "A3_valid_tail",
        "A3_valid_ban",
        "A3_canon_ban",
        "A4_entropy",
        "A4_margin",
        # Family B
        "B1_votes_primary",
        "B1_votes_tie",
        "B2_nb_logodds",
        "B3_conf_agree",
        "B3_geom_agree",
        "B4_harmonic",
        "B5_dawid_skene",
        "B6_tri_consistency",
        "B7_outlier_penalty",
        # Family C
        "C1_inv_budget",
        "C2_sparsity_shadow",
        "C3_tight_lex",
        "C4_borda",
        "C4_rrf",
        "C5_agnews_obsAB",
        "C5_agnews_obsAB_agree",
    )
    for name in base_names:
        bs: FormulaSpec = ALL_SPECS[name]
        specs.append(
            T1Spec(
                name=bs.name,
                family=bs.family,
                order_kind=bs.order_kind,
                requires_all_late=bs.requires_all_late,
                use_obsA_fin=bs.use_obsA_fin,
                use_obsAB_ag=bs.use_obsAB_ag,
                filter_invalid=bs.filter_invalid,
                canon_ban_fin=bs.canon_ban_fin,
                base_spec_name=bs.name,
                note=bs.note,
            )
        )

    # 2. S1_adapt_logodds (unified M=2/3, 100% prunable)
    for alpha in (0.5, 1.0):
        for eta in (1.0, 2.0):
            for lam in (0.2, 0.4, 0.7):
                specs.append(
                    T1Spec(
                        name=f"S1_sym_a{alpha:g}_e{eta:g}_l{lam:g}",
                        family="S1",
                        order_kind="s1_logodds",
                        alpha=alpha,
                        eta=eta,
                        lam_pos=lam,
                        lam_neg=lam,
                        note="Symmetric adaptive weighted log-odds",
                    )
                )
            for lp, ln in ((0.5, 0.15), (0.8, 0.2), (0.5, 0.0)):
                specs.append(
                    T1Spec(
                        name=f"S1_asym_a{alpha:g}_e{eta:g}_p{lp:g}_n{ln:g}",
                        family="S1",
                        order_kind="s1_logodds",
                        alpha=alpha,
                        eta=eta,
                        lam_pos=lp,
                        lam_neg=ln,
                        note="Asymmetric positive-consensus adaptive weighted log-odds",
                    )
                )

    # Clipped max(0, logit(q_ij)) variants
    for lp, ln, tag in ((0.4, 0.4, "sym0.4"), (0.5, 0.15, "p0.5_n0.15"), (0.8, 0.2, "p0.8_n0.2"), (0.5, 0.0, "p0.5_n0")):
        specs.append(
            T1Spec(
                name=f"S1_clip_a0.5_e2_{tag}",
                family="S1",
                order_kind="s1_logodds",
                alpha=0.5,
                eta=2.0,
                lam_pos=lp,
                lam_neg=ln,
                clip_neg_logit=True,
                note="Clipped max(0, logit(q_j)) adaptive log-odds",
            )
        )

    # Valid-masked local weight variants
    for lp, ln, tag in ((0.4, 0.4, "sym0.4"), (0.5, 0.15, "p0.5_n0.15"), (0.8, 0.2, "p0.8_n0.2"), (0.5, 0.0, "p0.5_n0")):
        specs.append(
            T1Spec(
                name=f"S1_valw_a0.5_e2_{tag}",
                family="S1",
                order_kind="s1_logodds",
                alpha=0.5,
                eta=2.0,
                lam_pos=lp,
                lam_neg=ln,
                val_weight=True,
                note="valid-masked w_j^loc = mean(s_j * valid_j)^eta",
            )
        )

    # S1_obsAB = S1 + C5_agnews_obsAB + A3_valid_ban + A4_margin tiebreak
    obs_configs = (
        (0.5, 2.0, 0.4, 0.4, "sym0.4"),
        (0.5, 2.0, 0.5, 0.15, "p0.5_n0.15"),
        (0.5, 2.0, 0.8, 0.2, "p0.8_n0.2"),
        (0.5, 2.0, 0.5, 0.0, "p0.5_n0"),
        (1.0, 2.0, 0.5, 0.15, "p0.5_n0.15"),
    )
    for alpha, eta, lp, ln, tag in obs_configs:
        specs.append(
            T1Spec(
                name=f"S1_obsAB_a{alpha:g}_e{eta:g}_{tag}",
                family="S1",
                order_kind="s1_logodds",
                use_obsAB_ag=True,
                filter_invalid=True,
                alpha=alpha,
                eta=eta,
                lam_pos=lp,
                lam_neg=ln,
                margin_tie=True,
                note="S1 + C5 obsAB + A3 valid_ban + A4 margin tiebreak",
            )
        )

    # 3. S2_risk_knapsack (3D risk knapsack utility + C5 + A3 + A4)
    for p_mode in ("q_jeff", "s1_sym", "s1_asym"):
        for w_mode in ("inv_budget", "sparsity"):
            w_tag = "invB" if w_mode == "inv_budget" else "spar"
            for beta in (0.5, 1.0, 1.5):
                specs.append(
                    T1Spec(
                        name=f"S2_{p_mode}_{w_tag}_b{beta:g}_lex",
                        family="S2",
                        order_kind="s2_risk",
                        use_obsAB_ag=True,
                        filter_invalid=True,
                        alpha=0.5,
                        eta=2.0,
                        p_mode=p_mode,
                        w_mode=w_mode,
                        beta=beta,
                        obs_fin_lex=True,
                        ag_obs_in_u=True,
                        margin_tie=True,
                        note="3D risk knapsack + obsA_fin lex + C5 + A3 + A4",
                    )
                )
            # Pure U_i ordering (without obsA_fin lex prefix) at beta=1.0
            specs.append(
                T1Spec(
                    name=f"S2_{p_mode}_{w_tag}_b1_pure",
                    family="S2",
                    order_kind="s2_risk",
                    use_obsAB_ag=True,
                    filter_invalid=True,
                    alpha=0.5,
                    eta=2.0,
                    p_mode=p_mode,
                    w_mode=w_mode,
                    beta=1.0,
                    obs_fin_lex=False,
                    ag_obs_in_u=True,
                    margin_tie=True,
                    note="Pure U_i risk knapsack (no obsA_fin lex) + C5 + A3 + A4",
                )
            )
    # C5 ablation on S2 (no AGNews obsAB)
    for p_mode in ("q_jeff", "s1_asym"):
        specs.append(
            T1Spec(
                name=f"S2_{p_mode}_invB_b1_lex_noC5",
                family="S2",
                order_kind="s2_risk",
                use_obsAB_ag=False,
                filter_invalid=True,
                alpha=0.5,
                eta=2.0,
                p_mode=p_mode,
                w_mode="inv_budget",
                beta=1.0,
                obs_fin_lex=True,
                ag_obs_in_u=False,
                margin_tie=True,
                note="S2 ablation without C5 AGNews obsAB",
            )
        )

    # 4. S3_local_prior_band (prunable local high-confidence band ordering)
    band_bases = (
        ("agree", "agree_band", False, False, False, "agree", "q_jeff"),
        ("s1sym", "s1_logodds", True, True, True, "s1_sym", "q_jeff"),
        ("s1asym", "s1_logodds", True, True, True, "s1_asym", "q_jeff"),
        ("s2risk", "s2_risk", True, True, True, "s2", "s1_asym"),
    )
    for band_mode in ("s1", "s1_val", "s1_e01"):
        for btag, okind, use_ab, f_inv, mg_tie, sub_tag, p_mode in band_bases:
            lp, ln = (0.4, 0.4) if sub_tag == "s1_sym" else (0.5, 0.15)
            specs.append(
                T1Spec(
                    name=f"S3_{band_mode}_{btag}",
                    family="S3",
                    order_kind=okind,
                    use_obsAB_ag=use_ab,
                    filter_invalid=f_inv,
                    alpha=0.5,
                    eta=2.0,
                    lam_pos=lp,
                    lam_neg=ln,
                    p_mode=p_mode,
                    w_mode="inv_budget" if okind == "s2_risk" else "mean_s",
                    beta=1.0,
                    obs_fin_lex=True,
                    ag_obs_in_u=use_ab,
                    margin_tie=mg_tie,
                    band_mode=band_mode,
                    note=f"Local prior band ({band_mode}) + {btag}",
                )
            )

    # 5. S4 creative principled zero/low-param prunable variants
    specs.extend([
        T1Spec(
            name="S4_agree_obsAB_val_mg",
            family="S4",
            order_kind="agree_mg",
            use_obsAB_ag=True,
            filter_invalid=True,
            margin_tie=True,
            note="Control: Agree_scan + C5 obsAB + A3 valid_ban + A4 margin",
        ),
        T1Spec(
            name="S4_pmi_bf_cap4",
            family="S4",
            order_kind="s4_pmi_bf",
            alpha=0.5,
            k_eff_cap=4.0,
            s4_mode="raw",
            note="PMI collision-rate calibrated Bayes factor (K_eff<=4)",
        ),
        T1Spec(
            name="S4_pmi_bf_cap10_obsAB",
            family="S4",
            order_kind="s4_pmi_bf",
            use_obsAB_ag=True,
            filter_invalid=True,
            margin_tie=True,
            alpha=0.5,
            k_eff_cap=10.0,
            s4_mode="raw",
            note="PMI Bayes factor (K_eff<=10) + C5 + A3 + A4",
        ),
        T1Spec(
            name="S4_pmi_bf_cap50_obsAB",
            family="S4",
            order_kind="s4_pmi_bf",
            use_obsAB_ag=True,
            filter_invalid=True,
            margin_tie=True,
            alpha=0.5,
            k_eff_cap=50.0,
            s4_mode="raw",
            note="PMI Bayes factor (K_eff<=50) + C5 + A3 + A4",
        ),
        T1Spec(
            name="S4_pmi_bf_wloc_cap10",
            family="S4",
            order_kind="s4_pmi_bf",
            use_obsAB_ag=True,
            filter_invalid=True,
            margin_tie=True,
            alpha=0.5,
            eta=1.0,
            k_eff_cap=10.0,
            s4_mode="wloc",
            note="PMI Bayes factor with w_loc-discounted stage prob + C5 + A3 + A4",
        ),
        T1Spec(
            name="S4_pmi_bf_wloc_cap4_raw",
            family="S4",
            order_kind="s4_pmi_bf",
            alpha=0.5,
            eta=1.0,
            k_eff_cap=4.0,
            s4_mode="wloc",
            note="PMI Bayes factor with w_loc (K_eff<=4)",
        ),
        T1Spec(
            name="S4_unanim_sym0.4",
            family="S4",
            order_kind="s1_logodds",
            alpha=0.5,
            lam_pos=0.4,
            lam_neg=0.4,
            w_mode="unanim",
            note="Local unanimous rate w_j=mean(s_j==1) symmetric log-odds",
        ),
        T1Spec(
            name="S4_unanim_asym_obsAB",
            family="S4",
            order_kind="s1_logodds",
            use_obsAB_ag=True,
            filter_invalid=True,
            margin_tie=True,
            alpha=0.5,
            lam_pos=0.5,
            lam_neg=0.15,
            w_mode="unanim",
            note="Local unanimous rate w_j=mean(s_j==1) asymmetric + C5 + A3 + A4",
        ),
        T1Spec(
            name="S4_ms2_asym_obsAB",
            family="S4",
            order_kind="s1_logodds",
            use_obsAB_ag=True,
            filter_invalid=True,
            margin_tie=True,
            alpha=0.5,
            lam_pos=0.5,
            lam_neg=0.15,
            w_mode="mean_s2",
            note="Second-moment weight w_j=mean(s_j^2) asymmetric + C5 + A3 + A4",
        ),
        T1Spec(
            name="S4_tri_out_g0.5_obsAB",
            family="S4",
            order_kind="s4_tri_local",
            use_obsAB_ag=True,
            filter_invalid=True,
            margin_tie=True,
            alpha=0.5,
            eta=2.0,
            lam_pos=0.5,
            lam_neg=0.15,
            tri_gam=0.5,
            note="S1_asym + local-only e01 outlier penalty (gam=0.5) + C5 + A3 + A4",
        ),
        T1Spec(
            name="S4_tri_out_g1.0_obsAB",
            family="S4",
            order_kind="s4_tri_local",
            use_obsAB_ag=True,
            filter_invalid=True,
            margin_tie=True,
            alpha=0.5,
            eta=2.0,
            lam_pos=0.5,
            lam_neg=0.15,
            tri_gam=1.0,
            note="S1_asym + local-only e01 outlier penalty (gam=1.0) + C5 + A3 + A4",
        ),
        T1Spec(
            name="S4_linprob_asym_obsAB",
            family="S4",
            order_kind="s4_linprob",
            use_obsAB_ag=True,
            filter_invalid=True,
            margin_tie=True,
            alpha=0.5,
            eta=2.0,
            lam_pos=0.5,
            lam_neg=0.15,
            note="Linear-probability adaptive asymmetric consensus + C5 + A3 + A4",
        ),
        T1Spec(
            name="S4_s1_asym_p0.8_n0.15_noC5",
            family="S4",
            order_kind="s1_logodds",
            use_obsAB_ag=False,
            filter_invalid=True,
            margin_tie=True,
            alpha=0.5,
            eta=2.0,
            lam_pos=0.8,
            lam_neg=0.15,
            note="S1_asym ablation without C5 obsAB (keeps A3+A4)",
        ),
    ])

    # Ensure unique names
    names = [s.name for s in specs]
    if len(names) != len(set(names)):
        dups = [k for k, v in Counter(names).items() if v > 1]
        raise ValueError(f"Duplicate spec names: {dups}")
    return specs


def _build_s5_specs() -> list[T1Spec]:
    """Wave-1b diagnostic-driven S5 specs: exact sign-fix of Agree_scan + non-negative q_j consensus + S1_clip sweep."""
    specs: list[T1Spec] = [
        # Zero-parameter exact sign fix: (-e_j, -(2e_j-1)*s_j) === -(2e_j-1)*q_j(alpha=0.5)
        T1Spec(
            name="S5_signfix_zero",
            family="S5",
            order_kind="s5_signfix_lex",
            alpha=0.5,
            note="0-param sign fix of Agree_scan: -(2e-1)*q_j in stage order",
        ),
        T1Spec(
            name="S5_signfix_zero_obsAB",
            family="S5",
            order_kind="s5_signfix_lex",
            use_obsAB_ag=True,
            filter_invalid=True,
            margin_tie=True,
            alpha=0.5,
            note="0-param sign fix of Agree_scan + C5 + A3 + A4",
        ),
        T1Spec(
            name="S5_signfix_qsum_obsAB",
            family="S5",
            order_kind="s5_sM_qpos",
            use_obsAB_ag=True,
            filter_invalid=True,
            margin_tie=True,
            alpha=0.5,
            eta=0.0,
            lam_pos=1.0,
            lam_neg=1.0,
            note="0-param sM-first + sum((2e-1)*q_j) + C5 + A3 + A4",
        ),
        T1Spec(
            name="S5_signfix_band_s1",
            family="S5",
            order_kind="s5_signfix_lex",
            use_obsAB_ag=True,
            filter_invalid=True,
            margin_tie=True,
            alpha=0.5,
            band_mode="s1",
            note="Local s_{M-1}==1 band + signfix_zero + C5 + A3 + A4",
        ),
    ]

    # sM-first lex + local-weighted non-negative q_j signed consensus
    for eta in (0.5, 1.0, 2.0):
        for lp, ln, tag in ((1.0, 1.0, "sym"), (1.0, 0.3, "p1_n0.3")):
            specs.append(
                T1Spec(
                    name=f"S5_sM_qpos_e{eta:g}_{tag}",
                    family="S5",
                    order_kind="s5_sM_qpos",
                    use_obsAB_ag=True,
                    filter_invalid=True,
                    margin_tie=True,
                    alpha=0.5,
                    eta=eta,
                    lam_pos=lp,
                    lam_neg=ln,
                    note="sM-first + adaptive w_j*(lp*e - ln*(1-e))*q_j + C5 + A3 + A4",
                )
            )

    # Full cross-boundary logit(q_M) + adaptive non-negative q_j signed consensus (never flips sign!)
    for eta in (1.0, 2.0):
        for lp, ln in ((1.0, 0.5), (1.2, 0.4), (1.5, 0.5), (2.0, 0.5), (1.5, 1.5), (2.0, 0.25)):
            specs.append(
                T1Spec(
                    name=f"S5_qpos_e{eta:g}_p{lp:g}_n{ln:g}",
                    family="S5",
                    order_kind="s5_qpos_logodds",
                    use_obsAB_ag=True,
                    filter_invalid=True,
                    margin_tie=True,
                    alpha=0.5,
                    eta=eta,
                    lam_pos=lp,
                    lam_neg=ln,
                    note="logit(q_M) + w_j*(lp*e - ln*(1-e))*q_j + C5 + A3 + A4",
                )
            )
    # No-obsAB ablation on key qpos configs
    for eta, lp, ln in ((0.0, 1.2, 0.4), (2.0, 1.5, 0.5)):
        specs.append(
            T1Spec(
                name=f"S5_qpos_e{eta:g}_p{lp:g}_n{ln:g}_noC5",
                family="S5",
                order_kind="s5_qpos_logodds",
                use_obsAB_ag=False,
                filter_invalid=False,
                margin_tie=False,
                alpha=0.5,
                eta=eta,
                lam_pos=lp,
                lam_neg=ln,
                note="Pure logit(q_M) + w_j*(lp*e - ln*(1-e))*q_j (no C5/A3/A4)",
            )
        )

    # Focused S1_clip sweep (eta in {0, 1, 2}, stronger lambdas, +obsAB/A3/A4)
    for eta, lp, ln, obs_ab in (
        (0.0, 0.8, 0.2, True),
        (1.0, 0.8, 0.2, True),
        (1.0, 0.4, 0.4, True),
        (2.0, 0.4, 0.4, True),
        (2.0, 0.6, 0.2, True),
        (2.0, 0.8, 0.2, True),
        (2.0, 0.8, 0.4, True),
        (2.0, 1.0, 0.3, True),
        (2.0, 0.6, 0.6, False),
        (2.0, 1.0, 0.3, False),
    ):
        otag = "_obsAB" if obs_ab else ""
        specs.append(
            T1Spec(
                name=f"S5_clip_e{eta:g}_p{lp:g}_n{ln:g}{otag}",
                family="S5",
                order_kind="s1_logodds",
                use_obsAB_ag=obs_ab,
                filter_invalid=obs_ab,
                margin_tie=obs_ab,
                alpha=0.5,
                eta=eta,
                lam_pos=lp,
                lam_neg=ln,
                clip_neg_logit=True,
                note="Clipped max(0, logit(q_j)) focused sweep",
            )
        )

    # sM-first + clipped logit(q_j) local tiebreak
    for lp, ln, tag in ((0.4, 0.4, "sym"), (0.8, 0.2, "p0.8_n0.2")):
        specs.append(
            T1Spec(
                name=f"S5_sM_clip_e2_{tag}",
                family="S5",
                order_kind="s5_sM_clip",
                use_obsAB_ag=True,
                filter_invalid=True,
                margin_tie=True,
                alpha=0.5,
                eta=2.0,
                lam_pos=lp,
                lam_neg=ln,
                clip_neg_logit=True,
                note="sM-first + clipped local logodds + C5 + A3 + A4",
            )
        )

    return specs


S5_SPECS: list[T1Spec] = _build_s5_specs()
BASE_T1_NAMES: list[str] = [s.name for s in _build_specs()]
ALL_T1_SPECS: dict[str, T1Spec] = {s.name: s for s in (*_build_specs(), *S5_SPECS)}


# ---------------------------------------------------------------------------
# Unlabeled local weighting, PMI collision prior, and S1-S4 scoring
# ---------------------------------------------------------------------------

def _local_weights(x: Batch, eta: float, val_weight: bool, w_mode: str) -> np.ndarray:
    """Compute permutation-invariant local stage weights w_j for j < M-1 (no late data!)."""
    M = x.M
    w = np.zeros(M - 1, dtype=np.float64)
    for j in range(M - 1):
        sj = x.s[:, j].astype(np.float64)
        vm = _local_valid(x, j).astype(np.float64) if val_weight else np.ones(x.N, dtype=np.float64)
        if w_mode == "mean_s":
            raw = float(np.mean(sj * vm))
            w[j] = float(np.clip(raw ** eta, 0.0, 1.0))
        elif w_mode == "mean_s2":
            raw = float(np.mean((sj * sj) * vm))
            w[j] = float(np.clip(raw, 0.0, 1.0))
        elif w_mode == "unanim":
            raw = float(np.mean((sj == 1.0).astype(np.float64) * vm))
            w[j] = float(np.clip(raw, 0.0, 1.0))
        else:
            raise ValueError(f"Unsupported local w_mode: {w_mode}")
    return w


def _local_p_rand(x: Batch, j: int) -> float:
    """Permutation-invariant empirical collision probability sum_c p_j(c)^2 for local stage j < M-1."""
    counts: dict[object, int] = {}
    for i in range(x.N):
        ck = canonical(x.task, x.pred[i, j])
        if ck is None:
            key: object = ("__none__", i)
        else:
            key = ck
        counts[key] = counts.get(key, 0) + 1
    n = float(x.N)
    p_rand = sum((c / n) ** 2 for c in counts.values())
    return float(np.clip(p_rand, 1.0 / max(2.0, n), 0.95))


def _s1_logodds_score(
    x: Batch,
    *,
    alpha: float,
    eta: float,
    lam_pos: float,
    lam_neg: float,
    clip_neg_logit: bool = False,
    val_weight: bool = False,
    w_mode: str = "mean_s",
) -> tuple[np.ndarray, np.ndarray]:
    """Return (score, best_score) for S1 adaptive weighted consensus log-odds."""
    q = q_smoothed(x.s, alpha)
    q_max = float(q_smoothed(np.array([1.0]), alpha)[0])
    l_max = float(logit(np.array([q_max]))[0])
    w = _local_weights(x, eta, val_weight, w_mode)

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


def _s4_pmi_bf_score(
    x: Batch,
    *,
    alpha: float,
    eta: float,
    k_eff_cap: float,
    s4_mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Collision-rate calibrated Bayes factor consensus (100% prunable, permutation-invariant)."""
    q = q_smoothed(x.s, alpha)
    q_max = float(q_smoothed(np.array([1.0]), alpha)[0])
    l_max = float(logit(np.array([q_max]))[0])
    w = _local_weights(x, eta, False, "mean_s") if s4_mode == "wloc" else np.ones(x.M - 1, dtype=np.float64)

    score = logit(q[:, -1]).copy()
    best_score = np.full(x.N, l_max, dtype=np.float64)
    for j in range(x.M - 1):
        p_rand = _local_p_rand(x, j)
        k_eff = float(np.clip((1.0 - p_rand) / p_rand, 0.25, k_eff_cap))
        p_j = np.clip(w[j] * q[:, j], 1e-4, 1.0 - 1e-4)
        p_e1_wrong = np.clip((1.0 - p_j) / k_eff, 1e-4, 1.0 - 1e-4)
        log_bf_1 = np.log(p_j / p_e1_wrong)
        log_bf_0 = np.log((1.0 - p_j) / (1.0 - p_e1_wrong))
        eq = agreement(x, j, x.M - 1).astype(bool)
        score += np.where(eq, log_bf_1, log_bf_0)
        best_score += np.maximum(log_bf_1, log_bf_0)
    return score, best_score


def _local_band_key(x: Batch, band_mode: str) -> np.ndarray:
    """Zero-leakage local high-confidence indicator (smaller = higher priority)."""
    if band_mode == "none":
        return np.zeros(x.N, dtype=np.float64)
    j = x.M - 2  # 0-indexed local stage just before late stage M-1
    hi = x.s[:, j] == 1.0
    if band_mode == "s1_val":
        hi = hi & _local_valid(x, j)
        if x.task in FIN:
            hi = hi & (x.loss[:, j + 1, 1] == 0)
    elif band_mode == "s1_e01":
        if x.M == 3:
            hi = hi & agreement(x, 0, 1).astype(bool)
    elif band_mode != "s1":
        raise ValueError(f"Unknown band_mode: {band_mode}")
    return -hi.astype(np.float64)


def _agree_keys_local(x: Batch, obs_a: np.ndarray, tie: np.ndarray, margin_col: np.ndarray | None = None):
    top_neg = -np.ones(x.N, dtype=np.float64)
    zeros = np.zeros(x.N, dtype=np.float64)
    real: list[np.ndarray] = [obs_a, -x.s[:, -1]]
    best: list[np.ndarray] = [zeros, top_neg]
    if x.M == 3:
        e23 = agreement(x, 1, 2).astype(np.float64)
        e13 = agreement(x, 0, 2).astype(np.float64)
        real += [-e23, -x.s[:, 1], -e13, -x.s[:, 0]]
        best += [top_neg, -x.s[:, 1], top_neg, -x.s[:, 0]]
    else:
        e12 = agreement(x, 0, 1).astype(np.float64)
        real += [-e12, -x.s[:, 0]]
        best += [top_neg, -x.s[:, 0]]
    if margin_col is not None:
        real.append(-margin_col)
        best.append(top_neg)
    real.append(tie)
    best.append(tie)
    return real, best


def compute_t1_rank_keys(ctx: BatchContext, spec: T1Spec) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Compute exact (real_keys, best_keys) for any T1Spec."""
    if spec.base_spec_name is not None:
        return base_compute_rank_keys(ctx, ALL_SPECS[spec.base_spec_name])

    x = ctx.x
    N, M = x.N, x.M
    tie = ctx.tie
    zeros = np.zeros(N, dtype=np.float64)
    top_neg = -np.ones(N, dtype=np.float64)
    obs_a = x.loss[:, M, 1].astype(np.float64) if (spec.use_obsA_fin and x.task in FIN) else zeros
    band = _local_band_key(x, spec.band_mode)
    ok_kind = spec.order_kind

    if ok_kind in ("agree_band", "agree_mg"):
        mg = ctx.margin[:, -1] if spec.margin_tie else None
        real, best = _agree_keys_local(x, obs_a, tie, margin_col=mg)
        if spec.band_mode != "none":
            real = [band, *real]
            best = [band, *best]
        return real, best

    if ok_kind == "s1_logodds":
        sc, bsc = _s1_logodds_score(
            x,
            alpha=spec.alpha,
            eta=spec.eta,
            lam_pos=spec.lam_pos,
            lam_neg=spec.lam_neg,
            clip_neg_logit=spec.clip_neg_logit,
            val_weight=spec.val_weight,
            w_mode=spec.w_mode,
        )
        real = [obs_a, -sc]
        best = [zeros, -bsc]
        if spec.band_mode != "none":
            real = [band, *real]
            best = [band, *best]
        if spec.margin_tie:
            real.append(-ctx.margin[:, -1])
            best.append(top_neg)
        real.append(tie)
        best.append(tie)
        return real, best

    if ok_kind == "s4_pmi_bf":
        sc, bsc = _s4_pmi_bf_score(
            x,
            alpha=spec.alpha,
            eta=spec.eta,
            k_eff_cap=spec.k_eff_cap,
            s4_mode=spec.s4_mode,
        )
        real = [obs_a, -sc]
        best = [zeros, -bsc]
        if spec.margin_tie:
            real.append(-ctx.margin[:, -1])
            best.append(top_neg)
        real.append(tie)
        best.append(tie)
        return real, best

    if ok_kind == "s4_tri_local":
        sc, bsc = _s1_logodds_score(
            x,
            alpha=spec.alpha,
            eta=spec.eta,
            lam_pos=spec.lam_pos,
            lam_neg=spec.lam_neg,
            clip_neg_logit=False,
            val_weight=False,
            w_mode="mean_s",
        )
        if M == 3:
            w = _local_weights(x, spec.eta, False, "mean_s")
            q = q_smoothed(x.s, spec.alpha)
            e01 = agreement(x, 0, 1).astype(np.float64)
            e02 = agreement(x, 0, 2).astype(np.float64)
            e12 = agreement(x, 1, 2).astype(np.float64)
            outlier = e01 * (1.0 - e02) * (1.0 - e12)
            pen = spec.tri_gam * w[0] * w[1] * outlier * np.minimum(q[:, 0], q[:, 1])
            sc = sc - pen
            # pen >= 0 always, so best_score stays bsc
        real = [obs_a, -sc]
        best = [zeros, -bsc]
        if spec.margin_tie:
            real.append(-ctx.margin[:, -1])
            best.append(top_neg)
        real.append(tie)
        best.append(tie)
        return real, best

    if ok_kind == "s4_linprob":
        q = q_smoothed(x.s, spec.alpha)
        q_max = float(q_smoothed(np.array([1.0]), spec.alpha)[0])
        w = _local_weights(x, spec.eta, False, "mean_s")
        sc = q[:, -1].copy()
        bsc = np.full(N, q_max, dtype=np.float64)
        for j in range(M - 1):
            eq = agreement(x, j, M - 1).astype(np.float64)
            pos_t = w[j] * spec.lam_pos * q[:, j]
            neg_t = -w[j] * spec.lam_neg * q[:, j]
            sc += np.where(eq > 0.5, pos_t, neg_t)
            bsc += np.maximum(pos_t, neg_t)
        real = [obs_a, -sc]
        best = [zeros, -bsc]
        if spec.margin_tie:
            real.append(-ctx.margin[:, -1])
            best.append(top_neg)
        real.append(tie)
        best.append(tie)
        return real, best

    if ok_kind == "s5_signfix_lex":
        q = q_smoothed(x.s, spec.alpha)
        real = [obs_a, -x.s[:, -1]]
        best = [zeros, top_neg]
        if spec.band_mode != "none":
            real = [band, *real]
            best = [band, *best]
        for j in reversed(range(M - 1)):
            eq = agreement(x, j, M - 1).astype(np.float64)
            signed_q = (2.0 * eq - 1.0) * q[:, j]
            real.append(-signed_q)
            best.append(-q[:, j])
        if spec.margin_tie:
            real.append(-ctx.margin[:, -1])
            best.append(top_neg)
        real.append(tie)
        best.append(tie)
        return real, best

    if ok_kind in ("s5_sM_qpos", "s5_qpos_logodds"):
        q = q_smoothed(x.s, spec.alpha)
        w = _local_weights(x, spec.eta, False, "mean_s") if spec.eta > 0.0 else np.ones(M - 1, dtype=np.float64)
        if ok_kind == "s5_qpos_logodds":
            q_max = float(q_smoothed(np.array([1.0]), spec.alpha)[0])
            sc = logit(q[:, -1]).copy()
            bsc = np.full(N, float(logit(np.array([q_max]))[0]), dtype=np.float64)
        else:
            sc = zeros.copy()
            bsc = zeros.copy()
        for j in range(M - 1):
            eq = agreement(x, j, M - 1).astype(np.float64)
            pos_t = w[j] * spec.lam_pos * q[:, j]
            neg_t = -w[j] * spec.lam_neg * q[:, j]
            sc += np.where(eq > 0.5, pos_t, neg_t)
            bsc += np.maximum(pos_t, neg_t)
        real = [obs_a, -sc] if ok_kind == "s5_qpos_logodds" else [obs_a, -x.s[:, -1], -sc]
        best = [zeros, -bsc] if ok_kind == "s5_qpos_logodds" else [zeros, top_neg, -bsc]
        if spec.margin_tie:
            real.append(-ctx.margin[:, -1])
            best.append(top_neg)
        real.append(tie)
        best.append(tie)
        return real, best

    if ok_kind == "s5_sM_clip":
        q = q_smoothed(x.s, spec.alpha)
        w = _local_weights(x, spec.eta, False, "mean_s") if spec.eta > 0.0 else np.ones(M - 1, dtype=np.float64)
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
            real.append(-ctx.margin[:, -1])
            best.append(top_neg)
        real.append(tie)
        best.append(tie)
        return real, best

    if ok_kind == "s2_risk":
        # Calibrated probability p_hat_i (strictly monotone in underlying score)
        if spec.p_mode == "q_jeff":
            p_hat = q_smoothed(x.s[:, -1], 0.5)
            p_max = np.full(N, float(q_smoothed(np.array([1.0]), 0.5)[0]), dtype=np.float64)
        elif spec.p_mode == "s1_sym":
            sc, bsc = _s1_logodds_score(x, alpha=0.5, eta=spec.eta, lam_pos=0.4, lam_neg=0.4)
            p_hat = np.clip(expit(sc), 1e-7, 1.0 - 1e-7)
            p_max = np.clip(expit(bsc), 1e-7, 1.0 - 1e-7)
        elif spec.p_mode == "s1_asym":
            sc, bsc = _s1_logodds_score(x, alpha=0.5, eta=spec.eta, lam_pos=0.5, lam_neg=0.15)
            p_hat = np.clip(expit(sc), 1e-7, 1.0 - 1e-7)
            p_max = np.clip(expit(bsc), 1e-7, 1.0 - 1e-7)
        else:
            raise ValueError(f"Unknown p_mode: {spec.p_mode}")

        # Observable g_tilde(M) and exact lower bound best_g
        g_tilde = x.g.astype(np.float64)
        best_g = x.g.astype(np.float64)
        if spec.use_obsA_fin and x.task in FIN:
            g_tilde[:, 1] = obs_a
            best_g[:, 1] = 0.0
        if spec.ag_obs_in_u and x.task == "AGNews":
            pred_q = x.pred[:, M - 1]
            g_tilde[:, 1] = x.g[:, 1] * np.array([p == "Sports" for p in pred_q], dtype=np.float64)
            g_tilde[:, 2] = x.g[:, 2] * np.array([p == "Business" for p in pred_q], dtype=np.float64)
            best_g[:, 1] = 0.0
            best_g[:, 2] = 0.0

        # Shadow weights (zero label, zero late-stage leakage)
        if spec.w_mode == "inv_budget":
            b_vec = budget(TASKS[x.task][1]).astype(np.float64)
            w_r = 1.0 / (b_vec + 1.0)
        elif spec.w_mode == "sparsity":
            w_r = x.g.mean(axis=0) / np.asarray(CAPS, dtype=np.float64)
        else:
            raise ValueError(f"Unknown S2 w_mode: {spec.w_mode}")

        c_r = g_tilde @ w_r
        bc_r = best_g @ w_r
        u = p_hat / (1e-9 + ((1.0 - p_hat) ** spec.beta) * c_r)
        bu = p_max / (1e-9 + ((1.0 - p_max) ** spec.beta) * bc_r)

        real: list[np.ndarray] = []
        best: list[np.ndarray] = []
        if spec.band_mode != "none":
            real.append(band)
            best.append(band)
        if spec.obs_fin_lex:
            real.append(obs_a)
            best.append(zeros)
        real.append(-u)
        best.append(-bu)
        if spec.margin_tie:
            real.append(-ctx.margin[:, -1])
            best.append(top_neg)
        real.append(tie)
        best.append(tie)
        return real, best

    raise ValueError(f"Unknown order_kind: {ok_kind}")


class T1Runner:
    """Audit-independent cache & runner for (mode, T1Spec)."""

    def __init__(self, ctx: BatchContext, spec: T1Spec, mode: str, cache: dict[str, Any] | None = None):
        self.ctx = ctx
        self.x = ctx.x
        self.spec = spec
        self.mode = mode
        self.cache = {} if cache is None else cache

        nk = ("need", spec.need_sig())
        if nk not in self.cache:
            self.cache[nk] = compute_need(
                self.x,
                self.x.M,
                use_obsA_fin=spec.use_obsA_fin,
                use_obsAB_ag=spec.use_obsAB_ag,
                filter_invalid=spec.filter_invalid,
                canon_ban_fin=spec.canon_ban_fin,
            )
        self.need, self.best_need, self.valid_mask = self.cache[nk]

        rk = ("rank", spec.rank_sig())
        if rk not in self.cache:
            real_k, best_k = compute_t1_rank_keys(ctx, spec)
            self.cache[rk] = pair_ranks(real_k, best_k)
        self.rank, self.best_rank = self.cache[rk]

        self.grid: Grid | None = None
        self.maxima: np.ndarray | None = None
        self.joint_tables: np.ndarray | None = None
        if mode == "CLEAR+T(0.50b)":
            gk = ("grid", "standard")
            if gk not in self.cache:
                self.cache[gk] = Grid(self.x)
            self.grid = self.cache[gk]
            if self.x.task in JOINT_TASKS:
                jk = ("joint", "standard")
                if jk not in self.cache:
                    jt = self.grid.joint_tables()
                    self.cache[jk] = (jt, jt.max(axis=0))
                self.joint_tables, self.maxima = self.cache[jk]

    def run(self, S: np.ndarray, b: np.ndarray, counts: np.ndarray | None = None) -> Decision:
        if self.mode == "Order-Scan":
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
        if self.mode == "CLEAR+T(0.50b)":
            cap1 = compute_cap1(self.x, b, S, "half")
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
                tight=True,
                shared_res=True,
                maxima=self.maxima,
                joint_tables=self.joint_tables,
                counts=counts,
            )
        raise ValueError(f"Unknown mode: {self.mode}")

    def verify(
        self, S: np.ndarray, b: np.ndarray, dec: Decision, counts: np.ndarray | None = None, draw_idx: int | None = None
    ) -> dict:
        cap1 = compute_cap1(self.x, b, S, "half") if self.mode == "CLEAR+T(0.50b)" else None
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
            shared_res=True,
            counts=counts,
            task_label=self.x.task,
            draw_idx=draw_idx,
        )


# ---------------------------------------------------------------------------
# Safety helpers (aligned with test_safety.py, never modifying it)
# ---------------------------------------------------------------------------

def hide_context(ctx: BatchContext, audit: np.ndarray, visible: np.ndarray) -> BatchContext:
    """Hide gold, uncalled late responses, and uncalled late A4 sample stats."""
    x = ctx.x
    y = replace(
        x,
        gold=x.gold.copy(),
        s=x.s.copy(),
        pred=x.pred.copy(),
        e=x.e.copy(),
        loss=x.loss.copy(),
        tok=x.tok.copy(),
    )
    y.gold[~audit] = None
    y.loss[~audit] = 0
    if x.task in FIN:
        y.loss[:, :, 1] = x.loss[:, :, 1]
    y.loss[~visible, -1] = 0
    y.pred[~visible, -1] = x.pred[~visible, 0]
    y.s[~visible, -1] = 0
    y.tok[~visible, -1] = 0
    y.e[~visible] = 0

    ne = ctx.norm_ent.copy()
    mg = ctx.margin.copy()
    sf = ctx.sample_fail.copy()
    v5 = ctx.valid_5.copy()
    ne[~visible, -1] = 0.0
    mg[~visible, -1] = 0.0
    sf[~visible, -1] = 5
    v5[~visible, -1] = False

    return replace(ctx, x=y, norm_ent=ne, margin=mg, sample_fail=sf, valid_5=v5)


def flip_unaudited_labels(ctx: BatchContext, audit: np.ndarray) -> BatchContext:
    x = ctx.x
    I = ~audit
    gold = x.gold.copy()
    loss = x.loss.copy()
    gold[I] = None
    loss[I, :, 0] = 1 - loss[I, :, 0]
    loss[I, :, 2] = 1 - loss[I, :, 2]
    if x.task not in FIN:
        loss[I, :, 1] = 1 - loss[I, :, 1]
    return replace(ctx, x=replace(x, gold=gold, loss=loss))


def permute_context(ctx: BatchContext, perm: np.ndarray) -> BatchContext:
    x = ctx.x
    return replace(
        ctx,
        x=x.subset(perm),
        tie=ctx.tie[perm],
        norm_ent=ctx.norm_ent[perm],
        margin=ctx.margin[perm],
        sample_fail=ctx.sample_fail[perm],
        valid_5=ctx.valid_5[perm],
        usd_per_item=ctx.usd_per_item[perm] if ctx.usd_per_item is not None else None,
        main_tok=ctx.main_tok[perm] if ctx.main_tok is not None else None,
    )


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


def _load_ctx(pair: str, prompt: str, task: str) -> BatchContext:
    batches, _, costs = load_setting(CLEAN_CACHE, pair, prompt)
    x = batches[task]
    st = load_sample_stats(EXTRACTED_DIR, task, pair, prompt, ids=x.ids)
    return make_context(x, pair, prompt, st, costs[task])


# ---------------------------------------------------------------------------
# Parallel task evaluation worker
# ---------------------------------------------------------------------------

def _eval_task_job(args: tuple) -> dict:
    ckpt_str, pair, prompt, task, pairs_list, draws, loo_draws, masked_check = args
    ckpt_path = Path(ckpt_str)
    if ckpt_path.exists():
        data = json.loads(ckpt_path.read_text("utf-8"))
        if data.get("draws") == draws and data.get("loo_draws") == loo_draws and data.get("n_pairs") == len(pairs_list):
            data["from_ckpt"] = True
            return data

    t0 = time.perf_counter()
    ctx = _load_ctx(pair, prompt, task)
    x = ctx.x
    main_tok = ctx.main_tok
    usd_item = ctx.usd_per_item
    tok_total = float(main_tok.sum())
    n = TASKS[task][1]
    b = budget(n)
    caps = np.asarray(CAPS)

    shared_cache: dict[str, Any] = {}
    runners: list[tuple[str, str, T1Runner]] = []
    for mode, fname in pairs_list:
        spec = ALL_T1_SPECS[fname]
        runners.append((mode, fname, T1Runner(ctx, spec, mode, shared_cache)))

    std_grid = shared_cache.get(("grid", "standard"))
    needs_grid = any(m == "CLEAR+T(0.50b)" for m, _ in pairs_list)
    if std_grid is None and needs_grid:
        std_grid = Grid(x)

    n_p = len(runners)
    acc = [
        {
            "saved": np.empty(draws),
            "calls": np.empty(draws),
            "tok": np.empty(draws),
            "usd": np.empty(draws),
            "E": np.empty(draws),
            "A": np.empty(draws),
            "B": np.empty(draws),
            "over": np.empty(draws),
            "dom": 0,
            "loo_total": 0,
            "budget_exceed": 0,
            "p1_revised": 0,
            "masked_pass": 0,
            "masked_fail": 0,
            "ms": 0.0,
        }
        for _ in range(n_p)
    ]
    masked_errors: list[str] = []
    loo_errors: list[str] = []
    audit_list = list(audits(x.N, n, "C", draws))
    C_list = [std_grid.counts(S) for S in audit_list] if needs_grid else None

    for idx, (mode, fname, r) in enumerate(runners):
        st = acc[idx]
        use_grid = mode == "CLEAR+T(0.50b)"
        ts = time.perf_counter()
        for draw, S in enumerate(audit_list):
            use_C = C_list[draw] if use_grid else None
            dec = r.run(S, b, counts=use_C)
            a = dec.action
            risk = x.loss[np.arange(x.N), a].sum(axis=0) / float(x.N - n)
            st["saved"][draw] = 100.0 * (a > 0).mean()
            st["calls"][draw] = 100.0 * dec.called.mean()
            st["tok"][draw] = 100.0 * float(main_tok[~dec.called].sum()) / tok_total
            st["usd"][draw] = float(usd_item[dec.called].sum()) / float(x.N)
            st["E"][draw] = 100.0 * risk[0]
            st["A"][draw] = 100.0 * risk[1]
            st["B"][draw] = 100.0 * risk[2]
            st["over"][draw] = 100.0 * float((risk > caps + 1e-12).any())
            if draw < loo_draws:
                v = r.verify(S, b, dec, counts=use_C, draw_idx=draw)
                st["dom"] += v["dom"]
                st["loo_total"] += v["total"]
                st["budget_exceed"] += v["budget_exceed"]
                st["p1_revised"] += v["p1_revised"]
                if (v["dom"] or v["budget_exceed"] or v["p1_revised"]) and len(loo_errors) < 10:
                    loo_errors.append(f"{pair}/{prompt}/{task}/{mode}/{fname}/d{draw}: {v}")
        st["ms"] = 1000.0 * (time.perf_counter() - ts)

    if masked_check and audit_list:
        S0 = audit_list[0]
        C0 = C_list[0] if needs_grid else None
        audit0 = membership(x.N, S0)
        ctx_audit = hide_context(ctx, audit0, audit0)
        plan_cache: dict[str, Any] = {}
        for idx, (mode, fname, r_full) in enumerate(runners):
            if r_full.spec.requires_all_late:
                continue
            try:
                use_C = C0 if mode == "CLEAR+T(0.50b)" else None
                full = r_full.run(S0, b, counts=use_C)
                rp = T1Runner(ctx_audit, r_full.spec, mode, plan_cache)
                plan = rp.run(S0, b, counts=use_C).called
                ctx_blind = hide_context(ctx, audit0, plan)
                rb = T1Runner(ctx_blind, r_full.spec, mode)
                blind = rb.run(S0, b, counts=use_C)
                ok = (
                    np.array_equal(plan, full.called)
                    and np.array_equal(plan, blind.called)
                    and np.array_equal(blind.action, full.action)
                )
                if ok:
                    acc[idx]["masked_pass"] = 1
                else:
                    acc[idx]["masked_fail"] = 1
                    masked_errors.append(
                        f"MaskedFAIL {pair}/{prompt}/{task}/{mode}/{fname}: "
                        f"plan_diff={int((plan != full.called).sum())}, act_diff={int((blind.action != full.action).sum())}"
                    )
            except Exception as exc:
                acc[idx]["masked_fail"] = 1
                masked_errors.append(f"MaskedEXC {pair}/{prompt}/{task}/{mode}/{fname}: {exc}")

    rows = []
    for idx, (mode, fname, r) in enumerate(runners):
        st = acc[idx]
        sp = r.spec
        rows.append({
            "setting": f"{pair}/{prompt}",
            "task": task,
            "N": x.N,
            "n": n,
            "M": x.M,
            "mode": mode,
            "formula": fname,
            "family": sp.family,
            "requires_all_late": bool(sp.requires_all_late),
            "draws": draws,
            "saved": float(st["saved"].mean()),
            "calls": float(st["calls"].mean()),
            "tok": float(st["tok"].mean()),
            "usd_1k": float(st["usd"].mean()),
            "E": float(st["E"].mean()),
            "A": float(st["A"].mean()),
            "B": float(st["B"].mean()),
            "over": float(st["over"].mean()),
            "loo_draws": loo_draws,
            "loo_dom": int(st["dom"]),
            "loo_total": int(st["loo_total"]),
            "budget_exceed": int(st["budget_exceed"]),
            "p1_revised": int(st["p1_revised"]),
            "masked_pass": int(st["masked_pass"]),
            "masked_fail": int(st["masked_fail"]),
            "ms_per_draw": float(st["ms"] / draws),
        })

    out = {
        "label": f"{pair}/{prompt}/{task}",
        "draws": draws,
        "loo_draws": loo_draws,
        "n_pairs": len(pairs_list),
        "elapsed_s": time.perf_counter() - t0,
        "rows": rows,
        "masked_errors": masked_errors,
        "loo_errors": loo_errors,
        "from_ckpt": False,
    }
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_path.write_text(json.dumps(out), encoding="utf-8")
    return out


def _aggregate(by_task: list[dict], pairs_list: list[tuple[str, str]]) -> tuple[list[dict], list[dict]]:
    """Aggregate per-setting summary and 5-setting overview."""
    setting_rows: list[dict] = []
    idx_map: dict[tuple[str, str, str], list[dict]] = {}
    for r in by_task:
        idx_map.setdefault((r["setting"], r["mode"], r["formula"]), []).append(r)

    for pair, prompt in SETTINGS:
        setting = f"{pair}/{prompt}"
        for mode, fname in pairs_list:
            grp = idx_map.get((setting, mode, fname), [])
            if not grp:
                continue
            sp = ALL_T1_SPECS[fname]
            weights = np.array([r["N"] for r in grp], dtype=np.float64)
            saved = np.array([r["saved"] for r in grp], dtype=np.float64)
            setting_rows.append({
                "setting": setting,
                "mode": mode,
                "formula": fname,
                "family": sp.family,
                "requires_all_late": bool(sp.requires_all_late),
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
                "loo_dom": int(sum(r["loo_dom"] for r in grp)),
                "loo_total": int(sum(r["loo_total"] for r in grp)),
                "budget_exceed": int(sum(r["budget_exceed"] for r in grp)),
                "p1_revised": int(sum(r["p1_revised"] for r in grp)),
                "masked_pass": int(sum(r["masked_pass"] for r in grp)),
                "masked_fail": int(sum(r["masked_fail"] for r in grp)),
                "ms_per_batch": float(sum(r["ms_per_draw"] for r in grp)),
            })

    # Reference Agree_scan (Order-Scan) per setting
    agree_ref = {
        r["setting"]: r["macro_saved"]
        for r in setting_rows
        if r["mode"] == "Order-Scan" and r["formula"] == "Agree_scan"
    }
    smap = {(r["setting"], r["mode"], r["formula"]): r for r in setting_rows}
    overview: list[dict] = []
    for mode, fname in pairs_list:
        grp = [smap[(f"{p}/{pr}", mode, fname)] for p, pr in SETTINGS if (f"{p}/{pr}", mode, fname) in smap]
        if not grp:
            continue
        sp = ALL_T1_SPECS[fname]
        macros = {r["setting"]: r["macro_saved"] for r in grp}
        wins5 = sum(
            1 for r in grp if r["setting"] in agree_ref and r["macro_saved"] > agree_ref[r["setting"]] + 1e-9
        )
        ties5 = sum(
            1 for r in grp if r["setting"] in agree_ref and abs(r["macro_saved"] - agree_ref[r["setting"]]) <= 1e-9
        )
        p0 = smap.get(("Primary/P0", mode, fname), {})
        s1 = smap.get(("SwapS1/P0", mode, fname), {})
        s2 = smap.get(("SwapS2/P0", mode, fname), {})
        p1 = smap.get(("Primary/P1", mode, fname), {})
        p2 = smap.get(("Primary/P2", mode, fname), {})
        overview.append({
            "mode": mode,
            "formula": fname,
            "family": sp.family,
            "requires_all_late": bool(sp.requires_all_late),
            "mean5_macro": float(np.mean([r["macro_saved"] for r in grp])),
            "mean5_micro": float(np.mean([r["micro_saved"] for r in grp])),
            "mean5_tok": float(np.mean([r["tok_pct"] for r in grp])),
            "mean5_usd": float(np.mean([r["usd_1k"] for r in grp])),
            "mean5_over": float(np.mean([r["over_pct"] for r in grp])),
            "P0_macro": float(p0.get("macro_saved", np.nan)),
            "P0_micro": float(p0.get("micro_saved", np.nan)),
            "P0_tok": float(p0.get("tok_pct", np.nan)),
            "P0_usd": float(p0.get("usd_1k", np.nan)),
            "P0_over": float(p0.get("over_pct", np.nan)),
            "S1_macro": float(s1.get("macro_saved", np.nan)),
            "S2_macro": float(s2.get("macro_saved", np.nan)),
            "P1_macro": float(p1.get("macro_saved", np.nan)),
            "P2_macro": float(p2.get("macro_saved", np.nan)),
            "delta_vs_agree": float(
                np.mean([macros[s] - agree_ref[s] for s in macros if s in agree_ref])
            ) if agree_ref else np.nan,
            "wins_vs_agree": int(wins5),
            "ties_vs_agree": int(ties5),
            "min_delta_vs_agree": float(
                min([macros[s] - agree_ref[s] for s in macros if s in agree_ref])
            ) if agree_ref else np.nan,
            "loo_dom": int(sum(r["loo_dom"] for r in grp)),
            "budget_exceed": int(sum(r["budget_exceed"] for r in grp)),
            "p1_revised": int(sum(r["p1_revised"] for r in grp)),
            "masked_pass": int(sum(r["masked_pass"] for r in grp)),
            "masked_fail": int(sum(r["masked_fail"] for r in grp)),
        })
    return setting_rows, overview


def compute_loso(setting_rows: list[dict], pool_filter) -> list[dict]:
    """Leave-One-Setting-Out selection across candidate (mode, formula) pairs."""
    all_settings = [f"{p}/{pr}" for p, pr in SETTINGS]
    agree_ref = {
        r["setting"]: r["macro_saved"]
        for r in setting_rows
        if r["mode"] == "Order-Scan" and r["formula"] == "Agree_scan"
    }
    by_pair: dict[tuple[str, str], dict[str, float]] = {}
    for r in setting_rows:
        if pool_filter(r):
            by_pair.setdefault((r["mode"], r["formula"]), {})[r["setting"]] = r["macro_saved"]
    candidates = {k: v for k, v in by_pair.items() if len(v) == len(all_settings)}
    out = []
    for held in all_settings:
        others = [s for s in all_settings if s != held]
        ranked_train = sorted(
            candidates.items(),
            key=lambda kv: (-float(np.mean([kv[1][s] for s in others])), kv[0][0], kv[0][1]),
        )
        best_pair, best_map = ranked_train[0]
        train_mean = float(np.mean([best_map[s] for s in others]))
        blind_score = float(best_map[held])
        held_scores = sorted([v[held] for v in candidates.values()], reverse=True)
        rank_held = 1 + sum(1 for sc in held_scores if sc > blind_score + 1e-12)
        out.append({
            "held_out": held,
            "chosen_mode": best_pair[0],
            "chosen_formula": best_pair[1],
            "train4_mean": train_mean,
            "blind_macro": blind_score,
            "agree_macro": float(agree_ref.get(held, np.nan)),
            "delta_vs_agree": float(blind_score - agree_ref[held]) if held in agree_ref else np.nan,
            "rank_in_pool": int(rank_held),
            "pool_size": len(candidates),
        })
    return out


# ---------------------------------------------------------------------------
# Stage 1: Screen (draws=80 x 5 settings, all formulas x 2 modes)
# ---------------------------------------------------------------------------

def run_screen(force: bool = False) -> tuple[list[dict], list[dict], list[dict], float]:
    t0 = time.perf_counter()
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    if force:
        for f in CKPT_DIR.glob("screen_*.json"):
            f.unlink()

    all_names = list(BASE_T1_NAMES)
    pairs_list = [(m, f) for m in MODES for f in all_names]
    jobs = []
    for pair, prompt in SETTINGS:
        for task in tasks_for_setting(prompt):
            ckpt = CKPT_DIR / f"screen_{pair}_{prompt}_{task}.json"
            # Masked replay on all 5 tasks P0 + FinQA/AGNews on S2
            mchk = (pair == "Primary" and prompt == "P0") or (
                pair == "SwapS2" and prompt == "P0" and task in ("FinQA", "AGNews")
            )
            jobs.append((str(ckpt), pair, prompt, task, pairs_list, 80, 5, mchk))

    by_task: list[dict] = []
    masked_errs: list[str] = []
    loo_errs: list[str] = []
    done = 0
    fresh_times: list[float] = []
    print(f"[SCREEN] {len(all_names)} formulas x {len(MODES)} modes = {len(pairs_list)} pairs | "
          f"{len(jobs)} jobs | draws=80 | LOO=5 | workers={WORKERS}", flush=True)
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for res in pool.map(_eval_task_job, jobs):
            done += 1
            by_task.extend(res["rows"])
            masked_errs.extend(res["masked_errors"])
            loo_errs.extend(res["loo_errors"])
            tag = "CKPT" if res.get("from_ckpt") else "RUN "
            if not res.get("from_ckpt"):
                fresh_times.append(res["elapsed_s"])
            print(f"  [{tag} {done:2d}/{len(jobs)}] {res['label']:24s} {res['elapsed_s']:5.1f}s "
                  f"m_err={len(res['masked_errors'])} loo_err={len(res['loo_errors'])}", flush=True)

    elapsed = time.perf_counter() - t0
    setting_rows, overview = _aggregate(by_task, pairs_list)
    _csv_write(OUT_DIR / "summary.csv", overview)
    _csv_write(OUT_DIR / "by_task.csv", by_task)
    _csv_write(CKPT_DIR / "screen_by_setting.csv", setting_rows)

    print(f"[SCREEN] Done in {elapsed:.1f}s | LOO errors={len(loo_errs)} | Masked errors={len(masked_errs)}", flush=True)
    if loo_errs:
        print("  LOO errors (first 5):", loo_errs[:5], flush=True)
    if masked_errs:
        print("  Masked errors (first 5):", masked_errs[:5], flush=True)
    return by_task, setting_rows, overview, elapsed


def run_screen_s5(force: bool = False) -> tuple[list[dict], list[dict], list[dict], float]:
    """Run S5 diagnostic-driven wave-1b formulas (draws=80) and merge with screen checkpoints."""
    t0 = time.perf_counter()
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    if force:
        for f in CKPT_DIR.glob("screen_s5_*.json"):
            f.unlink()

    s5_names = [s.name for s in S5_SPECS]
    s5_pairs = [(m, f) for m in MODES for f in s5_names]
    jobs = []
    for pair, prompt in SETTINGS:
        for task in tasks_for_setting(prompt):
            ckpt = CKPT_DIR / f"screen_s5_{pair}_{prompt}_{task}.json"
            mchk = (pair == "Primary" and prompt == "P0") or (
                pair == "SwapS2" and prompt == "P0" and task in ("FinQA", "AGNews")
            )
            jobs.append((str(ckpt), pair, prompt, task, s5_pairs, 80, 5, mchk))

    s5_by_task: list[dict] = []
    masked_errs: list[str] = []
    loo_errs: list[str] = []
    print(f"[SCREEN-S5] {len(s5_names)} formulas x {len(MODES)} modes = {len(s5_pairs)} pairs | "
          f"{len(jobs)} jobs | draws=80 | LOO=5 | workers={WORKERS}", flush=True)
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for i, res in enumerate(pool.map(_eval_task_job, jobs), 1):
            s5_by_task.extend(res["rows"])
            masked_errs.extend(res["masked_errors"])
            loo_errs.extend(res["loo_errors"])
            tag = "CKPT" if res.get("from_ckpt") else "RUN "
            print(f"  [{tag} {i:2d}/{len(jobs)}] {res['label']:24s} {res['elapsed_s']:5.1f}s "
                  f"m_err={len(res['masked_errors'])} loo_err={len(res['loo_errors'])}", flush=True)

    # Merge base screen ckpts + S5 ckpts
    merged_by_task: list[dict] = []
    for pair, prompt in SETTINGS:
        for task in tasks_for_setting(prompt):
            base_ckpt = CKPT_DIR / f"screen_{pair}_{prompt}_{task}.json"
            if base_ckpt.exists():
                merged_by_task.extend(json.loads(base_ckpt.read_text("utf-8"))["rows"])
    merged_by_task.extend(s5_by_task)
    all_pairs = [(m, f) for m in MODES for f in list(ALL_T1_SPECS.keys())]
    setting_rows, overview = _aggregate(merged_by_task, all_pairs)
    _csv_write(OUT_DIR / "summary.csv", overview)
    _csv_write(OUT_DIR / "by_task.csv", merged_by_task)
    _csv_write(CKPT_DIR / "screen_by_setting.csv", setting_rows)

    elapsed = time.perf_counter() - t0
    print(f"[SCREEN-S5] Done in {elapsed:.1f}s | LOO errors={len(loo_errs)} | Masked errors={len(masked_errs)}", flush=True)
    if loo_errs:
        print("  LOO errors (first 5):", loo_errs[:5], flush=True)
    if masked_errs:
        print("  Masked errors (first 5):", masked_errs[:5], flush=True)
    return merged_by_task, setting_rows, overview, elapsed


# ---------------------------------------------------------------------------
# Stage 2: Promote Top 10 + 3 baselines (draws=200 x 5 settings + full audits)
# ---------------------------------------------------------------------------

def select_top10_pairs(overview: list[dict]) -> list[tuple[str, str]]:
    """Select Top 10 strong diverse formulas (prioritizing prunable, plus top overall even if all_late).

    Selection rule:
    - Exclude baselines (`Base`).
    - Require zero LOO/budget/p1/masked violations.
    - Deduplicate by formula name (pick each formula's best mode by mean5_macro),
      except if a formula ranks top in BOTH Order-Scan and CLEAR+T, include its best mode
      and keep at least 1 CLEAR+T representative in the Top 10 if within 0.6pp of #10.
    - Prioritize prunable (`requires_all_late=False`): pick up to 8-9 best distinct prunable formulas
      plus up to 2 best `requires_all_late=True` formulas if they beat the #9 prunable cutoff.
    """
    clean = [
        r for r in overview
        if r["family"] != "Base"
        and r["loo_dom"] == 0
        and r["budget_exceed"] == 0
        and r["p1_revised"] == 0
        and r["masked_fail"] == 0
    ]
    # Best mode per formula
    best_by_formula: dict[str, dict] = {}
    for r in clean:
        f = r["formula"]
        if f not in best_by_formula or r["mean5_macro"] > best_by_formula[f]["mean5_macro"]:
            best_by_formula[f] = r

    # Rank overall distinct formulas
    ranked_all = sorted(best_by_formula.values(), key=lambda r: -r["mean5_macro"])
    prunable = [r for r in ranked_all if not r["requires_all_late"]]
    all_late = [r for r in ranked_all if r["requires_all_late"]]

    chosen: list[dict] = []
    chosen_names: set[str] = set()

    def _pick(r: dict):
        if r["formula"] not in chosen_names and len(chosen) < 10:
            chosen.append(r)
            chosen_names.add(r["formula"])

    # First ensure diverse family representation among top prunable: take top 1 from each of
    # S1, S2, S4, S3 (if competitive), wait: strictly keep Top 10 quality-first!
    # Pick top 1 all_late if better than #9 prunable (or top 2 overall).
    top_all_late = [r for r in all_late[:2]]
    prun_cutoff = prunable[7]["mean5_macro"] if len(prunable) >= 8 else -1e9

    # Add top 6 prunable unconditionally (by mean5_macro)
    for r in prunable[:6]:
        _pick(r)
    # Add top 1 best from S2/S4/S3/B/C/A if missing among top 6 and competitive? Better: pick best
    # remaining overall (prioritizing prunable, allowing up to 2 all_late if beating cutoff).
    for r in top_all_late:
        if r["mean5_macro"] >= prun_cutoff:
            _pick(r)
    # Ensure best CLEAR+T prunable formula is checked if not already present (for mode comparison)
    # Actually let's pick remaining by mean5_macro from prunable!
    for r in prunable:
        if len(chosen) >= 10:
            break
        _pick(r)
    for r in all_late:
        if len(chosen) >= 10:
            break
        _pick(r)

    return [(r["mode"], r["formula"]) for r in chosen]


def run_safety_audits_promoted(pairs_list: list[tuple[str, str]]) -> dict:
    """Run Label-Blindness, Masked-Replay Honesty, and Permutation-Invariance audits."""
    t0 = time.perf_counter()
    # Load contexts: all 5 tasks on Primary/P0 and SwapS2/P0
    contexts: dict[tuple[str, str], BatchContext] = {}
    for pair in ("Primary", "SwapS2"):
        for task in tasks_for_setting("P0"):
            contexts[(f"{pair}/P0", task)] = _load_ctx(pair, "P0", task)

    lb_pass = lb_fail = 0
    lb_errs: list[str] = []
    for (setting, task), ctx in contexts.items():
        n = TASKS[task][1]
        S = np.random.default_rng(2026).permutation(ctx.x.N)[:n]
        b = budget(n)
        audit = membership(ctx.x.N, S)
        flipped = flip_unaudited_labels(ctx, audit)
        ca: dict[str, Any] = {}
        cb: dict[str, Any] = {}
        for mode, fname in pairs_list:
            spec = ALL_T1_SPECS[fname]
            try:
                ra = T1Runner(ctx, spec, mode, ca)
                rb = T1Runner(flipped, spec, mode, cb)
                da = ra.run(S, b)
                db = rb.run(S, b)
                ok = (
                    np.array_equal(da.action, db.action)
                    and np.array_equal(da.called, db.called)
                    and np.array_equal(ra.rank, rb.rank)
                )
                if ok:
                    lb_pass += 1
                else:
                    lb_fail += 1
                    lb_errs.append(f"LB FAIL {setting}/{task}/{mode}/{fname}")
            except Exception as exc:
                lb_fail += 1
                lb_errs.append(f"LB EXC {setting}/{task}/{mode}/{fname}: {exc}")

    # Permutation invariance for all promoted formulas using batch stats (or all promoted formulas!)
    rng = np.random.default_rng(12345)
    perm_keys = [("Primary/P0", "FinQA"), ("Primary/P0", "AGNews"), ("SwapS2/P0", "FinQA")]
    perm_formulas = sorted({
        fname for _, fname in pairs_list
        if ALL_T1_SPECS[fname].family in ("S1", "S2", "S3", "S4", "S5")
        or fname in ("B5_dawid_skene", "B6_tri_consistency", "C2_sparsity_shadow", "C4_borda", "C4_rrf")
    })
    pm_pass = pm_fail = 0
    pm_errs: list[str] = []
    for key in perm_keys:
        ctx = contexts[key]
        perm = rng.permutation(ctx.x.N)
        inv = np.argsort(perm)
        pctx = permute_context(ctx, perm)
        for fname in perm_formulas:
            spec = ALL_T1_SPECS[fname]
            try:
                ra = T1Runner(ctx, spec, "Order-Scan")
                rb = T1Runner(pctx, spec, "Order-Scan")
                # Check permutation invariance of rank order (modulo random tie_keys which are permuted with items)
                if np.array_equal(ra.rank, rb.rank[inv]) and np.array_equal(ra.best_rank, rb.best_rank[inv]):
                    pm_pass += 1
                else:
                    pm_fail += 1
                    diff_r = int((ra.rank != rb.rank[inv]).sum())
                    pm_errs.append(f"PERM FAIL {key}/{fname}: rank_diff={diff_r}")
            except Exception as exc:
                pm_fail += 1
                pm_errs.append(f"PERM EXC {key}/{fname}: {exc}")

    # Masked replay honesty (all 5 tasks Primary/P0 + FinQA/AGNews SwapS2/P0)
    mr_keys = [
        ("Primary/P0", "FinQA"),
        ("Primary/P0", "FinanceBench"),
        ("Primary/P0", "HotpotQA"),
        ("Primary/P0", "SST-2"),
        ("Primary/P0", "AGNews"),
        ("SwapS2/P0", "FinQA"),
        ("SwapS2/P0", "AGNews"),
    ]
    mr_pass = mr_fail = 0
    mr_errs: list[str] = []
    for key in mr_keys:
        ctx = contexts[key]
        n = TASKS[key[1]][1]
        S = np.random.default_rng(2026).permutation(ctx.x.N)[:n]
        b = budget(n)
        audit = membership(ctx.x.N, S)
        ctx_audit = hide_context(ctx, audit, audit)
        cf: dict[str, Any] = {}
        cp: dict[str, Any] = {}
        for mode, fname in pairs_list:
            spec = ALL_T1_SPECS[fname]
            if spec.requires_all_late:
                continue
            try:
                rf = T1Runner(ctx, spec, mode, cf)
                full = rf.run(S, b)
                rp = T1Runner(ctx_audit, spec, mode, cp)
                plan = rp.run(S, b).called
                ctx_blind = hide_context(ctx, audit, plan)
                rb = T1Runner(ctx_blind, spec, mode)
                blind = rb.run(S, b)
                ok = (
                    np.array_equal(plan, full.called)
                    and np.array_equal(plan, blind.called)
                    and np.array_equal(blind.action, full.action)
                )
                if ok:
                    mr_pass += 1
                else:
                    mr_fail += 1
                    mr_errs.append(
                        f"MR FAIL {key}/{mode}/{fname}: "
                        f"plan_diff={int((plan != full.called).sum())}, act_diff={int((blind.action != full.action).sum())}"
                    )
            except Exception as exc:
                mr_fail += 1
                mr_errs.append(f"MR EXC {key}/{mode}/{fname}: {exc}")

    return {
        "elapsed_s": time.perf_counter() - t0,
        "label_blind": {"pass": lb_pass, "fail": lb_fail, "errors": lb_errs},
        "perm_inv": {"pass": pm_pass, "fail": pm_fail, "errors": pm_errs},
        "masked_replay": {"pass": mr_pass, "fail": mr_fail, "errors": mr_errs},
    }


def run_promote(explicit_pairs: list[tuple[str, str]] | None = None, force: bool = False) -> dict:
    t0 = time.perf_counter()
    screen_summary_path = OUT_DIR / "summary.csv"
    screen_setting_path = CKPT_DIR / "screen_by_setting.csv"
    if not screen_summary_path.exists() or not screen_setting_path.exists():
        raise FileNotFoundError("Run --stage screen first.")

    with screen_summary_path.open("r", encoding="utf-8") as f:
        overview = list(csv.DictReader(f))
    for r in overview:
        for k in ("mean5_macro", "mean5_micro", "mean5_tok", "mean5_usd", "mean5_over", "P0_macro", "S1_macro", "S2_macro", "P1_macro", "P2_macro"):
            r[k] = float(r[k])
        for k in ("loo_dom", "budget_exceed", "p1_revised", "masked_pass", "masked_fail"):
            r[k] = int(r[k])
        r["requires_all_late"] = str(r["requires_all_late"]).lower() == "true"

    with screen_setting_path.open("r", encoding="utf-8") as f:
        screen_setting = list(csv.DictReader(f))
    for r in screen_setting:
        r["macro_saved"] = float(r["macro_saved"])
        r["requires_all_late"] = str(r["requires_all_late"]).lower() == "true"
        r["loo_dom"] = int(r["loo_dom"])
        r["budget_exceed"] = int(r["budget_exceed"])
        r["p1_revised"] = int(r["p1_revised"])
        r["masked_fail"] = int(r["masked_fail"])

    baselines = [
        ("Order-Scan", "Late(obsA)"),
        ("Order-Scan", "Agree_scan"),
        ("CLEAR+T(0.50b)", "Agree_scan"),  # exact CLEAR+T+obsA+e23(0.50b)
    ]
    top10 = explicit_pairs if explicit_pairs is not None else select_top10_pairs(overview)
    pairs_list = list(dict.fromkeys(baselines + top10))

    if force:
        for f in CKPT_DIR.glob("top200_*.json"):
            f.unlink()

    jobs = []
    for pair, prompt in SETTINGS:
        for task in tasks_for_setting(prompt):
            ckpt = CKPT_DIR / f"top200_{pair}_{prompt}_{task}.json"
            mchk = (pair == "Primary" and prompt == "P0") or (
                pair == "SwapS2" and prompt == "P0" and task in ("FinQA", "AGNews")
            )
            jobs.append((str(ckpt), pair, prompt, task, pairs_list, 200, 10, mchk))

    by_task: list[dict] = []
    loo_errs: list[str] = []
    mr_errs: list[str] = []
    print(f"[PROMOTE] {len(pairs_list)} pairs ({len(top10)} top + 3 baselines) | "
          f"{len(jobs)} jobs | draws=200 | LOO=10 | workers={WORKERS}", flush=True)
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for i, res in enumerate(pool.map(_eval_task_job, jobs), 1):
            by_task.extend(res["rows"])
            loo_errs.extend(res["loo_errors"])
            mr_errs.extend(res["masked_errors"])
            tag = "CKPT" if res.get("from_ckpt") else "RUN "
            print(f"  [{tag} {i:2d}/{len(jobs)}] {res['label']:24s} {res['elapsed_s']:5.1f}s", flush=True)

    setting_rows, top_overview = _aggregate(by_task, pairs_list)
    _csv_write(OUT_DIR / "top_200.csv", top_overview)
    _csv_write(CKPT_DIR / "top_200_by_setting.csv", setting_rows)
    _csv_write(CKPT_DIR / "top_200_by_task.csv", by_task)

    # Safety audits on all promoted pairs
    safety = run_safety_audits_promoted(pairs_list)
    print(
        f"[SAFETY] Label-Blind: {safety['label_blind']['pass']}/{safety['label_blind']['pass'] + safety['label_blind']['fail']} | "
        f"Perm-Inv: {safety['perm_inv']['pass']}/{safety['perm_inv']['pass'] + safety['perm_inv']['fail']} | "
        f"Masked-Replay: {safety['masked_replay']['pass']}/{safety['masked_replay']['pass'] + safety['masked_replay']['fail']} "
        f"({safety['elapsed_s']:.1f}s)",
        flush=True,
    )

    # LOSO validation across full draws=80 pool (both all non-base and prunable non-base)
    def _ok_pool(r):
        return r["loo_dom"] == 0 and r["budget_exceed"] == 0 and r["p1_revised"] == 0 and r["masked_fail"] == 0

    loso_all = compute_loso(screen_setting, lambda r: _ok_pool(r) and r["family"] != "Base")
    loso_prun = compute_loso(screen_setting, lambda r: _ok_pool(r) and r["family"] != "Base" and not ALL_T1_SPECS[r["formula"]].requires_all_late)
    loso_top200 = compute_loso(setting_rows, lambda r: r["formula"] != "Late(obsA)")

    meta = {
        "promote_elapsed_s": time.perf_counter() - t0,
        "top10": top10,
        "pairs_list": pairs_list,
        "loo_errors": loo_errs,
        "masked_errors_eval": mr_errs,
        "safety": safety,
        "loso_all_80": loso_all,
        "loso_prunable_80": loso_prun,
        "loso_promoted_200": loso_top200,
    }
    (CKPT_DIR / "promote_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("screen", "screen_s5", "promote", "all"), default="all")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--pairs", type=str, default="", help="Optional comma-separated mode::formula pairs for promote")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ensure_extracted()

    t_start = time.perf_counter()
    if args.stage in ("screen", "all"):
        run_screen(force=args.force)
    if args.stage == "screen_s5":
        run_screen_s5(force=args.force)
    if args.stage in ("promote", "all"):
        explicit = None
        if args.pairs:
            explicit = []
            for tok in args.pairs.split(","):
                m, f = tok.split("::", 1)
                explicit.append((m.strip(), f.strip()))
        run_promote(explicit_pairs=explicit, force=args.force)
    print(f"[DONE] Total elapsed: {time.perf_counter() - t_start:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
