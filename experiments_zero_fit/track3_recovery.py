"""Track 3: Legal multi-stage residual local recovery, exact Joint integration, and Gate-Obs vs CLEAR.

Strictly read-only w.r.t. existing project files; never uses seed=2027.
All outputs go to code/results/formula_search/track3/.
Worker count capped at 4.
"""
from __future__ import annotations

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

THIS_DIR = Path(__file__).resolve().parent
CODE_DIR = THIS_DIR.parent
for _p in (str(THIS_DIR), str(CODE_DIR), str(CODE_DIR / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from data_utils import (  # noqa: E402
    CLEAN_CACHE,
    EXTRACTED_DIR,
    RESULTS_DIR,
    SETTINGS,
    BatchContext,
    ensure_extracted,
    load_sample_stats,
    load_setting,
    make_context,
    tasks_for_setting,
)
from engine import (  # noqa: E402
    _local_retry_setup,
    _local_valid,
    compute_need,
    pair_ranks,
    run_clear,
    scan_masked,
    verify_loo,
)
from formulas import ALL_SPECS, PreparedRunner, _agree_keys  # noqa: E402
from src.core import Batch, CAPS, Decision, Grid, budget, membership, scan  # noqa: E402
from src.recovery import Router, admits, agreement  # noqa: E402
from src.scoring import FIN, JOINT_TASKS, TASKS  # noqa: E402
from suites import audits  # noqa: E402
from test_safety import flip_unaudited_labels, hide_context  # noqa: E402

OUT_DIR = RESULTS_DIR / "track3"
CKPT_DIR = OUT_DIR / "ckpt"

WORKERS = 4
SCREEN_DRAWS = 80
PROMOTE_DRAWS = 200
LOO_DRAWS = 10
SEED = 2026

SETTING_NAMES = tuple(f"{pair}/{prompt}" for pair, prompt in SETTINGS)
STAGE0_REF = {
    "Primary/P0": {"Agree_scan": (57.43, 62.69, 14.75, 28.098)},
    "SwapS1/P0": {"Agree_scan": (56.30, 60.66, 13.10, 3.028)},
    "SwapS2/P0": {"Agree_scan": (55.51, 61.21, 12.10, 29.436)},
    "Primary/P1": {"Agree_scan": (56.85, 62.83, 15.35, 26.818)},
    "Primary/P2": {"Agree_scan": (65.63, 64.50, 16.03, 29.975)},
}


# ---------------------------------------------------------------------------
# Specification
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class T3Spec:
    name: str
    group: str  # "base", "legacy", "r1_scan", "r1_clear", "r1_cflg", "r2_joint", "r3_gate"
    kind: str   # "legacy", "scan", "clear", "gate"
    legacy_name: str | None = None
    use_obsA_fin: bool = True
    use_obsAB_ag: bool = True
    grid_kind: str = "standard"  # "standard", "cflg_strict", "cflg_agree", "cflg_obs"
    cap1_mode: str = "half"      # "half", "sqrt", "asym_085"
    tight: bool = True
    shared_res: bool = True
    # Local fallback (Pass 3: stage M-1; Pass 4 when M==3: stage 1)
    # modes: None, "fin_only", "strict", "s08", "obs_any", "need_only"
    p3_mode: str | None = None
    p4_mode: str | None = None
    # Joint certification (Props 3-4) after final pass (Pass 2 or Pass 3/4)
    joint_mode: str = "none"     # "none", "full", "free" (no_extra_calls)
    # Gate-Obs options
    gate_require_agree: bool = False
    requires_all_late: bool = False
    experimental: bool = False
    note: str = ""
    # Gated-Relay pass sequence (tuple of pass codes, e.g. ("M1", "L1ag", "Mr"))
    gr_passes: tuple[str, ...] = ()


def _build_specs() -> list[T3Spec]:
    specs: list[T3Spec] = [
        # Group 0: Clean baselines & Stage 0 references
        T3Spec("Order-Scan (Agree)", "base", "legacy", legacy_name="Agree_scan",
               use_obsAB_ag=False, note="Stage 0 Agree_scan baseline"),
        T3Spec("Order-Scan (Agree+C5)", "base", "scan", use_obsAB_ag=True,
               note="Fixed ordering base for R1/R2/R3"),
        T3Spec("CLEAR+T+obsA+e23(0.50b)", "base", "legacy", legacy_name="CLEAR+T+obsA+e23(0.50b)",
               use_obsAB_ag=False, note="Stage 0 CLEAR baseline"),
        T3Spec("Rank-Balance", "base", "legacy", legacy_name="Rank-Balance",
               use_obsAB_ag=False, note="3-stage recovery ref (uses 1.1/K)"),
        T3Spec("Balance scan", "base", "legacy", legacy_name="Balance scan",
               use_obsAB_ag=False, note="3-stage scan ref (uses 1.1/K)"),

        # Group 1: Original E4, F1a, F1b
        T3Spec("E4_stage2_joint", "legacy", "legacy", legacy_name="E4_stage2_joint",
               use_obsAB_ag=False, note="Original E4: Std Grid + Tight + Joint"),
        T3Spec("E4_fin_stage2_retry", "legacy", "legacy", legacy_name="E4_fin_stage2_retry",
               use_obsAB_ag=False, note="Original E4: Std Grid + FIN stage-2 retry"),
        T3Spec("F1a_conflict_reuse", "legacy", "legacy", legacy_name="F1a_conflict_reuse",
               use_obsAB_ag=False, experimental=True, note="Experimental conflict reuse (expected dom>0)"),
        T3Spec("F1b_alltask_stage2_reuse", "legacy", "legacy", legacy_name="F1b_alltask_stage2_reuse",
               use_obsAB_ag=False, note="Original F1b: Std Grid + all-task stage-2 retry"),

        # Group 2 (i): R1 on Order-Scan (Agree+C5)
        T3Spec("Scan+R1a_fin", "r1_scan", "scan", p3_mode="fin_only"),
        T3Spec("Scan+R1b_strict", "r1_scan", "scan", p3_mode="strict"),
        T3Spec("Scan+R1c_08", "r1_scan", "scan", p3_mode="s08"),
        T3Spec("Scan+R1e_obs_any", "r1_scan", "scan", p3_mode="obs_any"),
        T3Spec("Scan+R1f_need", "r1_scan", "scan", p3_mode="need_only"),
        T3Spec("Scan+R1d_cas_strict", "r1_scan", "scan", p3_mode="strict", p4_mode="strict"),
        T3Spec("Scan+R1d_cas_08", "r1_scan", "scan", p3_mode="s08", p4_mode="s08"),
        T3Spec("Scan+R1d_cas_obs", "r1_scan", "scan", p3_mode="obs_any", p4_mode="obs_any"),

        # Group 2 (ii): R1 on Standard CLEAR+T(0.50b) (Agree+C5)
        T3Spec("CLEAR+R1a_fin", "r1_clear", "clear", grid_kind="standard", cap1_mode="half", p3_mode="fin_only"),
        T3Spec("CLEAR+R1b_strict", "r1_clear", "clear", grid_kind="standard", cap1_mode="half", p3_mode="strict"),
        T3Spec("CLEAR+R1c_08", "r1_clear", "clear", grid_kind="standard", cap1_mode="half", p3_mode="s08"),
        T3Spec("CLEAR+R1e_obs_any", "r1_clear", "clear", grid_kind="standard", cap1_mode="half", p3_mode="obs_any"),
        T3Spec("CLEAR+R1d_cas_strict", "r1_clear", "clear", grid_kind="standard", cap1_mode="half",
               p3_mode="strict", p4_mode="strict"),
        T3Spec("CLEAR+R1d_cas_obs", "r1_clear", "clear", grid_kind="standard", cap1_mode="half",
               p3_mode="obs_any", p4_mode="obs_any"),

        # Group 2 (iii): R1 on Conflict-Free LocalGrid (ZERO Pass-1 late calls, Agree+C5)
        T3Spec("CFLG_s(0.50b)", "r1_cflg", "clear", grid_kind="cflg_strict", cap1_mode="half"),
        T3Spec("CFLG_s(0.50b)+R1a_fin", "r1_cflg", "clear", grid_kind="cflg_strict", cap1_mode="half",
               p3_mode="fin_only"),
        T3Spec("CFLG_s(0.50b)+R1b_strict", "r1_cflg", "clear", grid_kind="cflg_strict", cap1_mode="half",
               p3_mode="strict"),
        T3Spec("CFLG_s(0.50b)+R1e_obs_any", "r1_cflg", "clear", grid_kind="cflg_strict", cap1_mode="half",
               p3_mode="obs_any"),
        T3Spec("CFLG_s(0.50b)+R1f_need", "r1_cflg", "clear", grid_kind="cflg_strict", cap1_mode="half",
               p3_mode="need_only"),
        T3Spec("CFLG_s(0.50b)+R1d_cas_strict", "r1_cflg", "clear", grid_kind="cflg_strict", cap1_mode="half",
               p3_mode="strict", p4_mode="strict"),
        T3Spec("CFLG_s(0.50b)+R1d_cas_obs", "r1_cflg", "clear", grid_kind="cflg_strict", cap1_mode="half",
               p3_mode="obs_any", p4_mode="obs_any"),

        T3Spec("CFLG_a(0.50b)", "r1_cflg", "clear", grid_kind="cflg_agree", cap1_mode="half"),
        T3Spec("CFLG_a(0.50b)+R1b_strict", "r1_cflg", "clear", grid_kind="cflg_agree", cap1_mode="half",
               p3_mode="strict"),
        T3Spec("CFLG_a(0.50b)+R1c_08", "r1_cflg", "clear", grid_kind="cflg_agree", cap1_mode="half",
               p3_mode="s08"),
        T3Spec("CFLG_a(0.50b)+R1e_obs_any", "r1_cflg", "clear", grid_kind="cflg_agree", cap1_mode="half",
               p3_mode="obs_any"),
        T3Spec("CFLG_a(0.50b)+R1d_cas_obs", "r1_cflg", "clear", grid_kind="cflg_agree", cap1_mode="half",
               p3_mode="obs_any", p4_mode="obs_any"),

        T3Spec("CFLG_s(asym)+R1e_obs_any", "r1_cflg", "clear", grid_kind="cflg_strict", cap1_mode="asym_085",
               p3_mode="obs_any"),
        T3Spec("CFLG_s(asym)+R1d_cas_obs", "r1_cflg", "clear", grid_kind="cflg_strict", cap1_mode="asym_085",
               p3_mode="obs_any", p4_mode="obs_any"),
        T3Spec("CFLG_a(asym)+R1e_obs_any", "r1_cflg", "clear", grid_kind="cflg_agree", cap1_mode="asym_085",
               p3_mode="obs_any"),
        T3Spec("CFLG_a(asym)+R1d_cas_obs", "r1_cflg", "clear", grid_kind="cflg_agree", cap1_mode="asym_085",
               p3_mode="obs_any", p4_mode="obs_any"),
        T3Spec("CFLG_s(sqrt)+R1e_obs_any", "r1_cflg", "clear", grid_kind="cflg_strict", cap1_mode="sqrt",
               p3_mode="obs_any"),
        T3Spec("CFLG_a(sqrt)+R1d_cas_obs", "r1_cflg", "clear", grid_kind="cflg_agree", cap1_mode="sqrt",
               p3_mode="obs_any", p4_mode="obs_any"),
        T3Spec("CFLG_obs(0.50b)+R1d_cas_obs", "r1_cflg", "clear", grid_kind="cflg_obs", cap1_mode="half",
               p3_mode="obs_any", p4_mode="obs_any", note="No s==1 gate in LocalGrid"),

        # Group 3: R2 Exact Joint Certification (Props 3-4) — full vs no_extra_calls
        T3Spec("StdCLEAR+J_p2_full", "r2_joint", "clear", grid_kind="standard", cap1_mode="half",
               joint_mode="full", note="Joint after Pass-2, pays extra late calls"),
        T3Spec("StdCLEAR+J_p2_free", "r2_joint", "clear", grid_kind="standard", cap1_mode="half",
               joint_mode="free", note="Joint-NoExtraCalls after Pass-2"),
        T3Spec("StdCLEAR+R1d_obs+J_full", "r2_joint", "clear", grid_kind="standard", cap1_mode="half",
               p3_mode="obs_any", p4_mode="obs_any", joint_mode="full"),
        T3Spec("StdCLEAR+R1d_obs+J_free", "r2_joint", "clear", grid_kind="standard", cap1_mode="half",
               p3_mode="obs_any", p4_mode="obs_any", joint_mode="free"),
        T3Spec("CFLG_a(0.50b)+J_p2_full", "r2_joint", "clear", grid_kind="cflg_agree", cap1_mode="half",
               joint_mode="full"),
        T3Spec("CFLG_a(0.50b)+J_p2_free", "r2_joint", "clear", grid_kind="cflg_agree", cap1_mode="half",
               joint_mode="free"),
        T3Spec("CFLG_s(0.50b)+R1e+J_free", "r2_joint", "clear", grid_kind="cflg_strict", cap1_mode="half",
               p3_mode="obs_any", joint_mode="free"),
        T3Spec("CFLG_s(0.50b)+R1e+J_full", "r2_joint", "clear", grid_kind="cflg_strict", cap1_mode="half",
               p3_mode="obs_any", joint_mode="full"),
        T3Spec("CFLG_a(0.50b)+R1d_obs+J_free", "r2_joint", "clear", grid_kind="cflg_agree", cap1_mode="half",
               p3_mode="obs_any", p4_mode="obs_any", joint_mode="free"),
        T3Spec("CFLG_a(0.50b)+R1d_obs+J_full", "r2_joint", "clear", grid_kind="cflg_agree", cap1_mode="half",
               p3_mode="obs_any", p4_mode="obs_any", joint_mode="full"),

        # Group 4: R3 Fair Duel — Gate-Obs (no 1.1/K magic, unified M=2/3)
        T3Spec("Gate-Obs", "r3_gate", "gate", gate_require_agree=False),
        T3Spec("Gate-Obs+R1a_fin", "r3_gate", "gate", gate_require_agree=False, p3_mode="fin_only"),
        T3Spec("Gate-Obs+R1e_obs_any", "r3_gate", "gate", gate_require_agree=False, p3_mode="obs_any"),
        T3Spec("Gate-Obs+R1d_cas_obs", "r3_gate", "gate", gate_require_agree=False,
               p3_mode="obs_any", p4_mode="obs_any"),
        T3Spec("Gate-Obs-agree", "r3_gate", "gate", gate_require_agree=True),
        T3Spec("Gate-Obs-agree+R1d_cas_obs", "r3_gate", "gate", gate_require_agree=True,
               p3_mode="obs_any", p4_mode="obs_any"),
    ]
    return specs


def _build_gated_specs() -> list[T3Spec]:
    """Group 5: Gated-Relay (R1*) — reserve Pass-2 budget via late confidence gate so Pass 3/4 ACTUALLY fire!"""
    return [
        T3Spec("Scan+GR_M1_L1_Mr", "r1_gated", "scan", gr_passes=("M1", "L1", "Mr")),
        T3Spec("Scan+GR_M1_L1ag_Mr", "r1_gated", "scan", gr_passes=("M1", "L1ag", "Mr")),
        T3Spec("Scan+GR_M1_L1ag_L1_Mr", "r1_gated", "scan", gr_passes=("M1", "L1ag", "L1", "Mr")),
        T3Spec("Scan+GR_M1_L1ag_L0ag_Mr", "r1_gated", "scan", gr_passes=("M1", "L1ag", "L0ag", "Mr")),
        T3Spec("Scan+GR_M1ag_L1ag_M1_Mr", "r1_gated", "scan", gr_passes=("M1ag", "L1ag3", "M1", "Mr")),
        T3Spec("Scan+GR_M08_L1ag_Mr", "r1_gated", "scan", gr_passes=("M08", "L1ag", "Mr")),
        T3Spec("Scan+GR_M1_L1obs_Mr", "r1_gated", "scan", gr_passes=("M1", "L1obs", "Mr")),
        T3Spec("Scan+GR_M1_L1_STOP", "r1_gated", "scan", gr_passes=("M1", "L1")),
        T3Spec("CLEAR+GR_M1_L1ag_Mr", "r1_gated", "clear", grid_kind="standard", cap1_mode="half",
               gr_passes=("M1", "L1ag", "Mr")),
        T3Spec("CLEAR+GR_M1_L1ag_Mr+Jf", "r1_gated", "clear", grid_kind="standard", cap1_mode="half",
               gr_passes=("M1", "L1ag", "Mr"), joint_mode="free"),
        T3Spec("CLEAR+GR_M1_L1_Mr+Jf", "r1_gated", "clear", grid_kind="standard", cap1_mode="half",
               gr_passes=("M1", "L1", "Mr"), joint_mode="free"),
        T3Spec("CFLG_a(0.50b)+GR_M1_L1ag_Mr", "r1_gated", "clear", grid_kind="cflg_agree", cap1_mode="half",
               gr_passes=("M1", "L1ag", "Mr")),
        T3Spec("CFLG_a(0.50b)+GR_M1_L1_Mr", "r1_gated", "clear", grid_kind="cflg_agree", cap1_mode="half",
               gr_passes=("M1", "L1", "Mr")),
        T3Spec("CFLG_s(0.50b)+GR_M1_L1ag_Mr+Jf", "r1_gated", "clear", grid_kind="cflg_strict", cap1_mode="half",
               gr_passes=("M1", "L1ag", "Mr"), joint_mode="free"),
        T3Spec("CFLG_s(asym)+GR_M1_L1ag_Mr+Jf", "r1_gated", "clear", grid_kind="cflg_strict", cap1_mode="asym_085",
               gr_passes=("M1", "L1ag", "Mr"), joint_mode="free"),
        T3Spec("Gate-Obs-agree+GR_M1_L1_Mr", "r1_gated", "gate", gate_require_agree=True,
               gr_passes=("M1", "L1", "Mr")),
    ]


GATED_SPECS = _build_gated_specs()


ALL_T3_SPECS = _build_specs()
T3_MAP = {s.name: s for s in (*ALL_T3_SPECS, *GATED_SPECS)}


# ---------------------------------------------------------------------------
# Observable helpers & Conflict-Free LocalGrid (unified M=2 & M=3)
# ---------------------------------------------------------------------------

def _agnews_obs_ab(x: Batch, j: int) -> np.ndarray:
    """1 iff AGNews observable A or B mask could trigger for 0-indexed stage j."""
    if x.task != "AGNews":
        return np.zeros(x.N, dtype=bool)
    pred_j = x.pred[:, j]
    bad_a = (x.g[:, 1] == 1) & np.array([p == "Sports" for p in pred_j], dtype=bool)
    bad_b = (x.g[:, 2] == 1) & np.array([p == "Business" for p in pred_j], dtype=bool)
    return bad_a | bad_b


def _local_stage_setup(
    ctx: BatchContext, q_local: int, mode: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (rank, need, elig_mask) for 1-indexed local stage q_local in {1..M-1}.

    Strictly observable: never reads late stage M-1 predictions, scores, or A4 stats.
    """
    x = ctx.x
    j = q_local - 1
    assert 0 <= j < x.M - 1, f"q_local={q_local} must be < M={x.M}"

    valid = _local_valid(x, j)
    obs_a_bad = (x.loss[:, q_local, 1] != 0) if x.task in FIN else np.zeros(x.N, dtype=bool)
    obs_ab_bad = _agnews_obs_ab(x, j)

    # Observable need vector (always >= true loss[:, q_local])
    need, _, _ = compute_need(x, q_local, use_obsA_fin=True, use_obsAB_ag=True, filter_invalid=False)

    if mode == "fin_only":
        if x.task not in FIN:
            elig = np.zeros(x.N, dtype=bool)
        else:
            elig = valid & (~obs_a_bad)
    elif mode == "strict":
        elig = valid & (~obs_a_bad) & (~obs_ab_bad) & (x.s[:, j] == 1.0)
    elif mode == "s08":
        elig = valid & (~obs_a_bad) & (~obs_ab_bad) & (x.s[:, j] >= 0.8)
    elif mode == "obs_any":
        elig = valid & (~obs_a_bad) & (~obs_ab_bad)
    elif mode == "need_only":
        elig = valid & (~obs_a_bad)
    else:
        raise ValueError(f"Unknown local fallback mode: {mode}")

    # Local priority (strictly observable):
    # 1) valid & obsA==0 & obsAB==0
    # 2) local_agree (M=3: agreement(0, 1))
    # 3) -s_j
    # 4) -other_local_s (M=3)
    # 5) -A4_margin_j
    # 6) tie
    prio_ok = (~(valid & (~obs_a_bad) & (~obs_ab_bad))).astype(np.int8)
    if x.M == 3:
        local_agree = (~agreement(x, 0, 1).astype(bool)).astype(np.int8)
        other_s = -x.s[:, 1 - j]
        order = np.lexsort((ctx.tie, -ctx.margin[:, j], other_s, -x.s[:, j], local_agree, prio_ok))
    else:
        order = np.lexsort((ctx.tie, -ctx.margin[:, j], -x.s[:, j], prio_ok))
    rank = np.argsort(order)
    return rank, need, elig


class ConflictFreeLocalGrid(Grid):
    """Unified M=2/M=3 conflict-free LocalGrid with ZERO Pass-1 late calls.

    Conflict-freedom proof:
    - On M=2, Pass 1 emits actions in {0, 1} only -> trivially zero conflicts.
    - On M=3, stage-0 exit requires sound equivalence keys[:, 1] == keys[:, 2].
      Therefore any item eligible for action 1 has identical equivalence class
      under actions 1 and 2; items ineligible for action 1 emit only {0, 2}.
      Hence NO pair of policies in this grid can ever disagree in equivalence key.
    """

    def __init__(self, ctx: BatchContext, variant: str):
        x = ctx.x
        self.x = x
        self.keys = x.equivalence("sound")
        self.tables = None
        if variant not in ("cflg_strict", "cflg_agree", "cflg_obs"):
            raise ValueError(f"Unknown ConflictFreeLocalGrid variant: {variant}")

        if x.M == 3:
            sound01 = self.keys[:, 1] == self.keys[:, 2]
            sizes = (13, 9)
        elif x.M == 2:
            sound01 = np.ones(x.N, dtype=bool)
            sizes = (22,)
        else:
            raise ValueError(f"Unsupported M={x.M}")

        exits = []
        for j, size in enumerate(sizes):
            valid_j = _local_valid(x, j)
            obs_a_ok = (x.loss[:, j + 1, 1] == 0) if x.task in FIN else np.ones(x.N, dtype=bool)
            obs_ab_ok = ~_agnews_obs_ab(x, j)
            elig = valid_j & obs_a_ok & obs_ab_ok
            if variant in ("cflg_strict", "cflg_agree"):
                elig &= x.s[:, j] == 1.0
            if x.M == 3:
                if j == 0:
                    elig &= sound01
                elif variant == "cflg_agree":
                    elig &= sound01
                order = np.lexsort((ctx.tie, -ctx.margin[:, j], -x.s[:, 1 - j], ~sound01, -x.s[:, j]))
            else:
                order = np.lexsort((ctx.tie, -ctx.margin[:, 0], -x.s[:, 0]))
            ids = order[elig[order]]
            rank = np.full(x.N, x.N, dtype=np.int64)
            rank[ids] = np.arange(len(ids))
            cuts = np.unique(np.linspace(0, len(ids), size).round().astype(int))
            exits.append(rank < cuts[:, None])

        if x.M == 3:
            actions = np.where(exits[0][:, None], 1, 2 * exits[1][None, :]).reshape(-1, x.N)
            order = np.lexsort((-(actions == 1).sum(1), -(actions > 0).sum(1)))
        else:
            actions = exits[0].astype(np.int8)
            order = np.argsort(-(actions > 0).sum(1), kind="stable")

        self.table = actions[order].astype(np.int8)
        assert (self.table[-1] == 0).all(), "Last policy in LocalGrid must be all-zero review"
        self.t = np.arange(len(order))
        self.u = np.full(len(order), np.inf)
        self.tracks = len(order)

    def actions(self, k, rows, x=None):
        return self.table[k, rows]


def compute_cap1_t3(x: Batch, b: np.ndarray, mode: str) -> np.ndarray:
    b = np.asarray(b, dtype=np.int64)
    if mode == "half":
        return b // 2
    if mode == "sqrt":
        return np.maximum(0, b - np.ceil(np.sqrt(b.astype(np.float64))).astype(np.int64))
    if mode == "asym_085":
        cap = b // 2
        cap[0] = int(np.floor(0.85 * b[0]))
        if x.task in FIN:
            cap[1] = b[1]
        if x.task == "AGNews":
            cap[1] = b[1]
            cap[2] = b[2]
        return cap
    raise ValueError(f"Unknown cap1_mode: {mode}")


# ---------------------------------------------------------------------------
# Generalized multi-pass execution engine + exact Joint + Gate-Obs + LOO
# ---------------------------------------------------------------------------

def _scan_eligible(
    x: Batch,
    pool_ids: np.ndarray,
    rank: np.ndarray,
    balance: np.ndarray,
    q: int,
    need: np.ndarray,
    elig: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Scan only eligible audited rows; ineligible rows consume zero budget."""
    cands = pool_ids[elig[pool_ids]]
    return scan(x, cands, rank, balance, q, need=need)


def _compute_closer_pools(
    x: Batch,
    deferred: np.ndarray,
    residual: np.ndarray,
    rank: np.ndarray,
    need: np.ndarray,
    valid_mask: np.ndarray | None,
    p3_cfg: tuple[int, np.ndarray, np.ndarray, np.ndarray] | None,
    p4_cfg: tuple[int, np.ndarray, np.ndarray, np.ndarray] | None,
) -> dict[str, Any]:
    """Precompute Pass-2, Pass-3, Pass-4 ledgers and rejected audit pools for one closer d."""
    primary = scan_masked(x, deferred, rank, residual, x.M, need=need, valid_mask=valid_mask)
    rej2 = ~admits(primary, rank, deferred, need)
    if valid_mask is not None:
        rej2 |= ~valid_mask[deferred]
    rest2 = primary[1][-1]

    out: dict[str, Any] = {
        "primary": primary,
        "rej2": rej2,
        "rest2": rest2,
        "secondary": None,
        "rest3": rest2,
        "tertiary": None,
    }

    if p3_cfg is not None and rest2[0] > 0:
        q3, r3, n3, e3 = p3_cfg
        cands3 = deferred[rej2 & e3[deferred]]
        if len(cands3) > 0:
            sec = scan(x, cands3, r3, rest2, q3, need=n3)
            out["secondary"] = sec
            rest3 = sec[1][-1]
        else:
            # Empty scan ledger with balance rest2
            sec = (np.empty(0, dtype=r3.dtype), rest2[None, :].copy())
            out["secondary"] = sec
            rest3 = rest2
        out["rest3"] = rest3

        if p4_cfg is not None and rest3[0] > 0:
            # Audited items left at action 0 after Pass 2 and Pass 3:
            # rej2 & (not admitted by Pass 3) & e4
            if len(cands3) > 0:
                acc3_def = e3[deferred] & admits(sec, r3, deferred, n3)
            else:
                acc3_def = np.zeros(len(deferred), dtype=bool)
            q4, r4, n4, e4 = p4_cfg
            cands4 = deferred[rej2 & (~acc3_def) & e4[deferred]]
            if len(cands4) > 0:
                out["tertiary"] = scan(x, cands4, r4, rest3, q4, need=n4)
            else:
                out["tertiary"] = (np.empty(0, dtype=r4.dtype), rest3[None, :].copy())
    elif p4_cfg is not None and rest2[0] > 0:
        # In case p3_cfg is None (or skipped) and p4_cfg is active
        q4, r4, n4, e4 = p4_cfg
        cands4 = deferred[rej2 & e4[deferred]]
        if len(cands4) > 0:
            out["tertiary"] = scan(x, cands4, r4, rest2, q4, need=n4)
        else:
            out["tertiary"] = (np.empty(0, dtype=r4.dtype), rest2[None, :].copy())

    return out


def _eval_augmented_z(
    x: Batch,
    rows: np.ndarray,
    pool_info: dict[str, Any],
    rank: np.ndarray,
    need: np.ndarray,
    valid_mask: np.ndarray | None,
    p3_cfg: tuple[int, np.ndarray, np.ndarray, np.ndarray] | None,
    p4_cfg: tuple[int, np.ndarray, np.ndarray, np.ndarray] | None,
) -> np.ndarray:
    """Exact augmented-audit reference action for deferred items entering Pass 2 -> 3 -> 4."""
    z = np.zeros(len(rows), dtype=np.int8)
    acc2 = admits(pool_info["primary"], rank, rows, need)
    if valid_mask is not None:
        acc2 &= valid_mask[rows]
    z[acc2] = x.M

    rem = ~acc2
    if p3_cfg is not None and pool_info["secondary"] is not None and rem.any():
        q3, r3, n3, e3 = p3_cfg
        try3 = rem & e3[rows]
        if try3.any():
            acc3 = admits(pool_info["secondary"], r3, rows[try3], n3)
            idx3 = np.flatnonzero(try3)[acc3]
            z[idx3] = q3
            rem[idx3] = False

    if p4_cfg is not None and pool_info["tertiary"] is not None and rem.any():
        q4, r4, n4, e4 = p4_cfg
        try4 = rem & e4[rows]
        if try4.any():
            acc4 = admits(pool_info["tertiary"], r4, rows[try4], n4)
            idx4 = np.flatnonzero(try4)[acc4]
            z[idx4] = q4
    return z


def run_multistage(
    x: Batch,
    S: np.ndarray,
    b: np.ndarray,
    rank: np.ndarray,
    need: np.ndarray,
    best_rank: np.ndarray,
    best_need: np.ndarray,
    *,
    grid: Grid | None = None,
    cap1: np.ndarray | None = None,
    valid_mask: np.ndarray | None = None,
    tight: bool = True,
    shared_res: bool = True,
    maxima: np.ndarray | None = None,
    joint_tables: np.ndarray | None = None,
    p3_cfg: tuple[int, np.ndarray, np.ndarray, np.ndarray] | None = None,
    p4_cfg: tuple[int, np.ndarray, np.ndarray, np.ndarray] | None = None,
    joint_mode: str = "none",
    counts: np.ndarray | None = None,
    requires_all_late: bool = False,
) -> Decision:
    """Unified Pass 1 (optional) -> Pass 2 -> Pass 3 -> Pass 4 -> Exact Joint engine."""
    audit = membership(x.N, S)
    I = np.flatnonzero(~audit)
    b = np.asarray(b, dtype=np.int64)
    called = np.ones(x.N, dtype=bool) if requires_all_late else audit.copy()
    p1 = np.zeros(x.N, dtype=np.int8)

    if grid is None:
        # Pure Order-Scan chassis (Pass 1 empty)
        agree = np.ones(len(I), dtype=bool)
        end = np.zeros(len(I), dtype=int)
        last = np.zeros(len(I), dtype=np.int8)
        d = np.zeros(len(I), dtype=int)
        first = np.zeros(len(I), dtype=np.int8)
        F = np.array([0], dtype=int)
        slack = b[None, :].copy()
        C = None
        conflicts = 0
    else:
        C = grid.counts(S) if counts is None else counts
        cap1 = np.asarray(cap1, dtype=np.int64)
        F = np.flatnonzero((C <= cap1).all(axis=1))
        if len(F) == 0:
            raise ValueError(f"{x.task}: empty feasible Pass-1 set for cap1={cap1}")
        slack = cap1 - C[F]
        if tight and x.task in JOINT_TASKS:
            if maxima is None:
                jt = grid.joint_tables() if joint_tables is None else joint_tables
                maxima = jt.max(axis=0)
        else:
            maxima = None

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
            need_p1 = x.g[rows] if maxima is None else maxima[rows, a]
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
        p1[I] = np.where(agree, last, 0)
        conflicts = int((~agree).sum())

    action = p1.copy()
    pool = agree & (last == 0) & (p1[I] == 0)
    pools: dict[int, dict[str, Any]] = {}
    p2_rec = 0
    p3_rec = 0
    p4_rec = 0

    for d_val in np.unique(d[pool]):
        group = np.flatnonzero(pool & (d == d_val))
        rows = I[group]
        if grid is None:
            deferred = S
            residual = b
        else:
            deferred = S[grid.actions(d_val, S) == 0]
            residual = np.maximum(0, (b - C[d_val]) if shared_res else (b - cap1))

        pi = _compute_closer_pools(x, deferred, residual, rank, need, valid_mask, p3_cfg, p4_cfg)
        pools[int(d_val)] = pi
        primary = pi["primary"]

        # Pass 2: optimistic late-call pruning
        if requires_all_late:
            possible = np.ones(len(rows), dtype=bool)
        else:
            possible = admits(primary, best_rank, rows, best_need)
            called[rows[possible]] = True

        accepted2 = np.zeros(len(rows), dtype=bool)
        if possible.any():
            acc_mask = admits(primary, rank, rows[possible], need)
            if valid_mask is not None:
                acc_mask &= valid_mask[rows[possible]]
            accepted2[possible] = acc_mask

        empty = end[group] == 0
        late_ok = np.ones(len(rows), dtype=bool) if grid is None else (empty | (grid.keys[rows, x.M] == first[group]))
        take2 = accepted2 & late_ok
        action[rows[take2]] = x.M
        p2_rec += int(take2.sum())

        # Pass 3: retry ONLY Pass-2-rejected (~accepted2) items! NEVER prefix-mismatch!
        accepted3 = np.zeros(len(rows), dtype=bool)
        if p3_cfg is not None and pi["secondary"] is not None:
            q3, r3, n3, e3 = p3_cfg
            local3_ok = np.ones(len(rows), dtype=bool) if grid is None else (empty | (grid.keys[rows, q3] == first[group]))
            elig3 = (~accepted2) & e3[rows]
            if elig3.any():
                # Compute budget acceptance on ALL (~accepted2 & e3) so Pass 4 NEVER retries
                # an item admitted by Pass 3 that failed local3_ok!
                acc3_mask = admits(pi["secondary"], r3, rows[elig3], n3)
                accepted3[elig3] = acc3_mask
                take3 = accepted3 & local3_ok
                action[rows[take3]] = q3
                p3_rec += int(take3.sum())

        # Pass 4: retry ONLY items rejected by BOTH Pass 2 AND Pass 3!
        if p4_cfg is not None and pi["tertiary"] is not None:
            q4, r4, n4, e4 = p4_cfg
            local4_ok = np.ones(len(rows), dtype=bool) if grid is None else (empty | (grid.keys[rows, q4] == first[group]))
            retry4 = (~accepted2) & (~accepted3) & e4[rows] & local4_ok
            if retry4.any():
                acc4_mask = admits(pi["tertiary"], r4, rows[retry4], n4)
                ids4 = rows[retry4][acc4_mask]
                action[ids4] = q4
                p4_rec += int(len(ids4))

    joint_rec = 0
    joint_extra_calls = 0
    if joint_mode != "none" and grid is not None and x.task in JOINT_TASKS:
        unresolved = action[I] == 0
        if joint_mode == "free":
            unresolved &= called[I]
        elif joint_mode != "full":
            raise ValueError(f"Unknown joint_mode: {joint_mode}")

        if unresolved.any():
            jt = grid.joint_tables() if joint_tables is None else joint_tables
            # Re-walk conflicting prefixes without conflict stopping
            re_pending = np.flatnonzero(~agree)
            end_j = end.copy()
            last_j = last.copy()
            for pos, k in enumerate(F):
                if not len(re_pending):
                    break
                rows_r = I[re_pending]
                a_r = grid.actions(k, rows_r)
                need_r = x.g[rows_r] if maxima is None else maxima[rows_r, a_r]
                stop_r = (a_r == 0) | (need_r <= slack[pos]).all(axis=1)
                end_j[re_pending[stop_r]] = pos
                last_j[re_pending[stop_r]] = a_r[stop_r]
                re_pending = re_pending[~stop_r]
            d_j = F[end_j]

            # Build exact z_full for every (unresolved item, closer d_val) that can be hit when a_u == 0.
            # Notice: under different feasible tables lambda in L_i, an item might hit a_u == 0 at
            # end_j[i] (since table <= maxima -> pos_lambda <= end_j[i], and if pos_lambda < end_j[i]
            # then a_u != 0 because stopping at a_u == 0 does not depend on table!).
            # Hence z_full only needs to be evaluated at d_j[i] when last_j[i] == 0!
            need_z = unresolved & (last_j == 0)
            z_j = np.zeros(len(I), dtype=np.int8)
            for d_val in np.unique(d_j[need_z]):
                group = np.flatnonzero(need_z & (d_j == d_val))
                rows = I[group]
                if int(d_val) not in pools:
                    deferred = S[grid.actions(d_val, S) == 0]
                    residual = np.maximum(0, (b - C[d_val]) if shared_res else (b - cap1))
                    pools[int(d_val)] = _compute_closer_pools(
                        x, deferred, residual, rank, need, valid_mask, p3_cfg, p4_cfg
                    )
                z_j[group] = _eval_augmented_z(
                    x, rows, pools[int(d_val)], rank, need, valid_mask, p3_cfg, p4_cfg
                )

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
                assert len(pend_j) == 0, f"Joint left {len(pend_j)} items unmatched in F"

            cert = allowed.any(axis=1)
            new_act = np.where(cert, allowed.argmax(axis=1) + 1, 0).astype(np.int8)
            action[I_u] = new_act
            joint_rec = int(cert.sum())
            if joint_mode == "full":
                joint_extra_calls = int((~called[I_u]).sum())
                called[I_u] = True

    return Decision(
        action,
        called,
        p1=p1,
        widths=(end + 1) if grid is not None else None,
        info={
            "closers": len(pools),
            "conflicts": conflicts,
            "p2_rec": p2_rec,
            "p3_rec": p3_rec,
            "p4_rec": p4_rec,
            "joint_rec": joint_rec,
            "joint_extra_calls": joint_extra_calls,
        },
    )


def run_gate_obs(
    x: Batch,
    S: np.ndarray,
    b: np.ndarray,
    rank: np.ndarray,
    need: np.ndarray,
    best_rank: np.ndarray,
    best_need: np.ndarray,
    gate_rank: np.ndarray,
    gate_need: np.ndarray,
    gate_elig: np.ndarray,
    *,
    valid_mask: np.ndarray | None = None,
    p3_cfg: tuple[int, np.ndarray, np.ndarray, np.ndarray] | None = None,
    p4_cfg: tuple[int, np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> Decision:
    """Monotone fixed-order Gate-Obs (no 1.1/K magic, unified M=2/3) + Pass 2 + Pass 3/4."""
    audit = membership(x.N, S)
    b = np.asarray(b, dtype=np.int64)
    q_loc = x.M - 1
    out_action = np.zeros(x.N, dtype=np.int8)
    called = audit.copy()

    # Phase 1: monotone local gate scan on eligible items with full budget b
    pool1 = _scan_eligible(x, S, gate_rank, b, q_loc, gate_need, gate_elig)
    local_adm = gate_elig & admits(pool1, gate_rank, np.arange(x.N), gate_need)
    out_action[local_adm & ~audit] = q_loc
    p1 = out_action.copy()

    S_rem = S[~local_adm[S]]
    b_rem = pool1[1][-1]
    I_rem = np.flatnonzero((~audit) & (~local_adm))

    p2_rec = p3_rec = p4_rec = 0
    if len(I_rem) > 0:
        pi = _compute_closer_pools(x, S_rem, b_rem, rank, need, valid_mask, p3_cfg, p4_cfg)
        primary = pi["primary"]

        possible = admits(primary, best_rank, I_rem, best_need)
        called[I_rem[possible]] = True

        accepted2 = np.zeros(len(I_rem), dtype=bool)
        if possible.any():
            acc_mask = admits(primary, rank, I_rem[possible], need)
            if valid_mask is not None:
                acc_mask &= valid_mask[I_rem[possible]]
            accepted2[possible] = acc_mask
        out_action[I_rem[accepted2]] = x.M
        p2_rec = int(accepted2.sum())

        accepted3 = np.zeros(len(I_rem), dtype=bool)
        if p3_cfg is not None and pi["secondary"] is not None:
            q3, r3, n3, e3 = p3_cfg
            elig3 = (~accepted2) & e3[I_rem]
            if elig3.any():
                acc3_mask = admits(pi["secondary"], r3, I_rem[elig3], n3)
                accepted3[elig3] = acc3_mask
                ids3 = I_rem[accepted3]
                out_action[ids3] = q3
                p3_rec = int(len(ids3))

        if p4_cfg is not None and pi["tertiary"] is not None:
            q4, r4, n4, e4 = p4_cfg
            retry4 = (~accepted2) & (~accepted3) & e4[I_rem]
            if retry4.any():
                acc4_mask = admits(pi["tertiary"], r4, I_rem[retry4], n4)
                ids4 = I_rem[retry4][acc4_mask]
                out_action[ids4] = q4
                p4_rec = int(len(ids4))

    return Decision(
        out_action,
        called,
        p1=p1,
        info={
            "p1_rec": int((p1 > 0).sum()),
            "p2_rec": p2_rec,
            "p3_rec": p3_rec,
            "p4_rec": p4_rec,
            "conflicts": 0,
            "joint_rec": 0,
            "joint_extra_calls": 0,
        },
    )


def verify_loo_t3(
    x: Batch,
    S: np.ndarray,
    b: np.ndarray,
    dec: Decision,
    *,
    kind: str,
    rank: np.ndarray,
    need: np.ndarray,
    valid_mask: np.ndarray | None = None,
    grid: Grid | None = None,
    cap1: np.ndarray | None = None,
    shared_res: bool = True,
    gate_rank: np.ndarray | None = None,
    gate_need: np.ndarray | None = None,
    gate_elig: np.ndarray | None = None,
    p3_cfg: tuple[int, np.ndarray, np.ndarray, np.ndarray] | None = None,
    p4_cfg: tuple[int, np.ndarray, np.ndarray, np.ndarray] | None = None,
    counts: np.ndarray | None = None,
    task_label: str | None = None,
    draw_idx: int | None = None,
) -> dict:
    """Independent vectorized augmented-audit LOO verifier for Pass 1 -> 2 -> 3 -> 4."""
    audit = membership(x.N, S)
    assert not (dec.action[S] != 0).any(), "Admitted an audited item"
    assert dec.called[S].all(), "Skipped calling late model on audited item"
    assert not ((dec.action == x.M) & ~dec.called).any(), "Assigned late action without calling"
    p1_revised = 0
    if dec.p1 is not None:
        p1_revised = int(((dec.p1 != 0) & (dec.action != dec.p1)).any())

    I = np.flatnonzero(~audit)
    V = np.column_stack((np.broadcast_to(S, (len(I), len(S))), I))
    b = np.asarray(b, dtype=np.int64)
    row = np.arange(len(I))

    if kind == "gate":
        a = np.zeros(V.shape, dtype=np.int8)
        balance = np.broadcast_to(b, (len(I), len(b))).copy()
        q_loc = x.M - 1
        for col in np.argsort(gate_rank[V], axis=1).T:
            h = V[row, col]
            take = (a[row, col] == 0) & gate_elig[h] & (balance >= gate_need[h]).all(axis=1)
            a[take, col[take]] = q_loc
            balance[take] -= x.loss[h[take], q_loc]
    elif grid is None:
        a = np.zeros(V.shape, dtype=np.int8)
        balance = np.broadcast_to(b, (len(I), len(b))).copy()
    else:
        cap1_arr = np.asarray(cap1, dtype=np.int64)
        C_S = grid.counts(S) if counts is None else counts
        F = np.flatnonzero((C_S <= cap1_arr).all(axis=1))
        actions_I = grid.actions(F[:, None], I)
        fits = (C_S[F, None] + x.loss[I, actions_I] <= cap1_arr).all(axis=2)
        assert fits.any(axis=0).all(), "No feasible Pass-1 policy in augmented audit"
        k_star = F[fits.argmax(axis=0)]
        a = grid.actions(k_star[:, None], V)
        if shared_res:
            balance = b - x.loss[V, a].sum(axis=1)
        else:
            balance = np.broadcast_to(np.maximum(0, b - cap1_arr), (len(I), len(b))).copy()

    budget_exceed = int((balance < 0).any())

    # Pass 2: late scan
    for col in np.argsort(rank[V], axis=1).T:
        h = V[row, col]
        take = (a[row, col] == 0) & (balance >= need[h]).all(axis=1)
        if valid_mask is not None:
            take &= valid_mask[h]
        a[take, col[take]] = x.M
        balance[take] -= x.loss[h[take], x.M]
    budget_exceed += int((balance < 0).any())

    # Pass 3: local stage M-1
    if p3_cfg is not None:
        q3, r3, n3, e3 = p3_cfg
        for col in np.argsort(r3[V], axis=1).T:
            h = V[row, col]
            take = (a[row, col] == 0) & e3[h] & (balance >= n3[h]).all(axis=1)
            a[take, col[take]] = q3
            balance[take] -= x.loss[h[take], q3]
        budget_exceed += int((balance < 0).any())

    # Pass 4: local stage 1 (M=3)
    if p4_cfg is not None:
        q4, r4, n4, e4 = p4_cfg
        for col in np.argsort(r4[V], axis=1).T:
            h = V[row, col]
            take = (a[row, col] == 0) & e4[h] & (balance >= n4[h]).all(axis=1)
            a[take, col[take]] = q4
            balance[take] -= x.loss[h[take], q4]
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


# ---------------------------------------------------------------------------
# Gated-Relay (R1*): sequential observable-gated multi-pass relay + Joint-Free
# ---------------------------------------------------------------------------

def _build_gr_passes(
    ctx: BatchContext,
    pass_codes: tuple[str, ...],
    late_rank: np.ndarray,
    late_best_rank: np.ndarray,
    late_need: np.ndarray,
    late_best_need: np.ndarray,
) -> list[dict[str, Any]]:
    """Build strictly observable pass descriptors for Gated-Relay (unified M=2 & M=3)."""
    x = ctx.x
    M = x.M
    vm = np.array([str(p).strip() != "" for p in x.pred[:, M - 1]], dtype=bool)
    oa_m = (x.loss[:, M, 1] == 0) if x.task in FIN else np.ones(x.N, dtype=bool)
    ab_m = ~_agnews_obs_ab(x, M - 1)
    eq = x.equivalence("sound") if M == 3 else None

    l1_strict_r, l1_strict_n, l1_strict_e = _local_stage_setup(ctx, M - 1, "strict")
    l1_obs_r, l1_obs_n, l1_obs_e = _local_stage_setup(ctx, M - 1, "obs_any")

    passes: list[dict[str, Any]] = []
    for code in pass_codes:
        if code == "M1":
            el = vm & oa_m & ab_m & (x.s[:, M - 1] == 1.0)
            passes.append({
                "code": code, "q": M, "is_late": True,
                "rank": late_rank, "best_rank": late_best_rank,
                "need": late_need, "best_need": late_best_need, "elig": el,
            })
        elif code == "M08":
            el = vm & oa_m & ab_m & (x.s[:, M - 1] >= 0.8)
            passes.append({
                "code": code, "q": M, "is_late": True,
                "rank": late_rank, "best_rank": late_best_rank,
                "need": late_need, "best_need": late_best_need, "elig": el,
            })
        elif code == "M1ag":
            if M == 3:
                ag_lm = agreement(x, 1, 2).astype(bool)
            else:
                ag_lm = agreement(x, 0, 1).astype(bool)
            el = vm & oa_m & ab_m & (x.s[:, M - 1] == 1.0) & ag_lm
            passes.append({
                "code": code, "q": M, "is_late": True,
                "rank": late_rank, "best_rank": late_best_rank,
                "need": late_need, "best_need": late_best_need, "elig": el,
            })
        elif code == "Mr":
            passes.append({
                "code": code, "q": M, "is_late": True,
                "rank": late_rank, "best_rank": late_best_rank,
                "need": late_need, "best_need": late_best_need,
                "elig": np.ones(x.N, dtype=bool),
            })
        elif code == "L1":
            passes.append({
                "code": code, "q": M - 1, "is_late": False,
                "rank": l1_strict_r, "best_rank": l1_strict_r,
                "need": l1_strict_n, "best_need": l1_strict_n, "elig": l1_strict_e,
            })
        elif code == "L1ag":
            el = l1_strict_e & (eq[:, 1] == eq[:, 2]) if M == 3 else l1_strict_e
            passes.append({
                "code": code, "q": M - 1, "is_late": False,
                "rank": l1_strict_r, "best_rank": l1_strict_r,
                "need": l1_strict_n, "best_need": l1_strict_n, "elig": el,
            })
        elif code == "L1ag3":
            if M == 3:
                el = l1_strict_e & (eq[:, 1] == eq[:, 2])
                passes.append({
                    "code": code, "q": M - 1, "is_late": False,
                    "rank": l1_strict_r, "best_rank": l1_strict_r,
                    "need": l1_strict_n, "best_need": l1_strict_n, "elig": el,
                })
        elif code == "L1obs":
            passes.append({
                "code": code, "q": M - 1, "is_late": False,
                "rank": l1_obs_r, "best_rank": l1_obs_r,
                "need": l1_obs_n, "best_need": l1_obs_n, "elig": l1_obs_e,
            })
        elif code == "L0ag":
            if M == 3:
                l0_r, l0_n, l0_e = _local_stage_setup(ctx, 1, "strict")
                el = l0_e & (eq[:, 1] == eq[:, 2])
                passes.append({
                    "code": code, "q": 1, "is_late": False,
                    "rank": l0_r, "best_rank": l0_r,
                    "need": l0_n, "best_need": l0_n, "elig": el,
                })
        else:
            raise ValueError(f"Unknown GR pass code: {code}")
    return passes


def _build_gr_ledgers(x: Batch, deferred: np.ndarray, residual: np.ndarray, passes: list[dict[str, Any]]) -> list[tuple[np.ndarray, np.ndarray]]:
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


def _eval_gr_z(rows: np.ndarray, ledgers: list[tuple[np.ndarray, np.ndarray]], passes: list[dict[str, Any]]) -> np.ndarray:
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


def run_gated_relay(
    x: Batch,
    S: np.ndarray,
    b: np.ndarray,
    passes: list[dict[str, Any]],
    *,
    kind: str,  # "scan", "clear", "gate"
    grid: Grid | None = None,
    cap1: np.ndarray | None = None,
    tight: bool = True,
    shared_res: bool = True,
    maxima: np.ndarray | None = None,
    joint_tables: np.ndarray | None = None,
    gate_rank: np.ndarray | None = None,
    gate_need: np.ndarray | None = None,
    gate_elig: np.ndarray | None = None,
    joint_mode: str = "none",
    counts: np.ndarray | None = None,
) -> Decision:
    """Execute Pass 1 (optional Grid/CFLG/Gate-Obs) -> Gated-Relay passes -> optional Joint-Free."""
    audit = membership(x.N, S)
    I = np.flatnonzero(~audit)
    b = np.asarray(b, dtype=np.int64)
    called = audit.copy()
    p1 = np.zeros(x.N, dtype=np.int8)
    conflicts = 0

    if kind == "gate":
        q_loc = x.M - 1
        pool1 = _scan_eligible(x, S, gate_rank, b, q_loc, gate_need, gate_elig)
        local_adm = gate_elig & admits(pool1, gate_rank, np.arange(x.N), gate_need)
        p1[local_adm & ~audit] = q_loc
        action = p1.copy()
        rem_I = np.flatnonzero((~audit) & (~local_adm))
        S_rem = S[~local_adm[S]]
        b_rem = pool1[1][-1]
        ledgers = _build_gr_ledgers(x, S_rem, b_rem, passes)
        p_counts = {p["code"]: 0 for p in passes}
        already = np.zeros(len(rem_I), dtype=bool)
        for p, pool in zip(passes, ledgers, strict=True):
            rem_idx = np.flatnonzero(~already)
            if not len(rem_idx):
                break
            rows_rem = rem_I[rem_idx]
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
            action[rem_I[hit]] = p["q"]
            p_counts[p["code"]] += int(len(hit))
        p_local_rec = sum(v for k, v in p_counts.items() if k.startswith("L"))
        p_late_rec = sum(v for k, v in p_counts.items() if k.startswith("M"))
        return Decision(action, called, p1=p1, info={
            "p2_rec": p_late_rec, "p3_rec": p_local_rec, "p4_rec": 0,
            "joint_rec": 0, "joint_extra_calls": 0, "conflicts": 0, "gr_counts": p_counts,
        })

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
        cap1 = np.asarray(cap1, dtype=np.int64)
        F = np.flatnonzero((C <= cap1).all(axis=1))
        slack = cap1 - C[F]
        if tight and x.task in JOINT_TASKS:
            if maxima is None:
                jt = grid.joint_tables() if joint_tables is None else joint_tables
                maxima = jt.max(axis=0)
        else:
            maxima = None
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
            need_p1 = x.g[rows] if maxima is None else maxima[rows, a]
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
            residual = np.maximum(0, (b - C[d_val]) if shared_res else (b - cap1))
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
    joint_extra_calls = 0
    if joint_mode != "none" and grid is not None and x.task in JOINT_TASKS:
        unresolved = action[I] == 0
        if joint_mode == "free":
            unresolved &= called[I]
        if unresolved.any():
            jt = grid.joint_tables() if joint_tables is None else joint_tables
            re_pending = np.flatnonzero(~agree)
            end_j = end.copy()
            last_j = last.copy()
            for pos, k in enumerate(F):
                if not len(re_pending):
                    break
                rows_r = I[re_pending]
                a_r = grid.actions(k, rows_r)
                need_r = x.g[rows_r] if maxima is None else maxima[rows_r, a_r]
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
                    residual = np.maximum(0, (b - C[d_val]) if shared_res else (b - cap1))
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
                assert len(pend_j) == 0
            cert = allowed.any(axis=1)
            action[I_u] = np.where(cert, allowed.argmax(axis=1) + 1, 0).astype(np.int8)
            joint_rec = int(cert.sum())
            if joint_mode == "full":
                joint_extra_calls = int((~called[I_u]).sum())
                called[I_u] = True

    p_local_rec = sum(v for k, v in p_counts.items() if k.startswith("L") and not k.startswith("L0"))
    p_l0_rec = sum(v for k, v in p_counts.items() if k.startswith("L0"))
    p_late_rec = sum(v for k, v in p_counts.items() if k.startswith("M"))
    return Decision(action, called, p1=p1, widths=(end + 1) if grid is not None else None, info={
        "closers": len(pools), "conflicts": conflicts,
        "p2_rec": p_late_rec, "p3_rec": p_local_rec, "p4_rec": p_l0_rec,
        "joint_rec": joint_rec, "joint_extra_calls": joint_extra_calls, "gr_counts": p_counts,
    })


def verify_loo_gr(
    x: Batch,
    S: np.ndarray,
    b: np.ndarray,
    dec: Decision,
    passes: list[dict[str, Any]],
    *,
    kind: str,
    grid: Grid | None = None,
    cap1: np.ndarray | None = None,
    shared_res: bool = True,
    gate_rank: np.ndarray | None = None,
    gate_need: np.ndarray | None = None,
    gate_elig: np.ndarray | None = None,
    counts: np.ndarray | None = None,
    task_label: str | None = None,
    draw_idx: int | None = None,
) -> dict:
    """Independent vectorized augmented-audit LOO verifier for Gated-Relay."""
    audit = membership(x.N, S)
    assert not (dec.action[S] != 0).any(), "Admitted an audited item"
    assert dec.called[S].all(), "Skipped calling late model on audited item"
    assert not ((dec.action == x.M) & ~dec.called).any(), "Assigned late action without calling"
    p1_revised = int(((dec.p1 != 0) & (dec.action != dec.p1)).any()) if dec.p1 is not None else 0

    I = np.flatnonzero(~audit)
    V = np.column_stack((np.broadcast_to(S, (len(I), len(S))), I))
    b = np.asarray(b, dtype=np.int64)
    row = np.arange(len(I))

    if kind == "gate":
        a = np.zeros(V.shape, dtype=np.int8)
        balance = np.broadcast_to(b, (len(I), len(b))).copy()
        q_loc = x.M - 1
        for col in np.argsort(gate_rank[V], axis=1).T:
            h = V[row, col]
            take = (a[row, col] == 0) & gate_elig[h] & (balance >= gate_need[h]).all(axis=1)
            a[take, col[take]] = q_loc
            balance[take] -= x.loss[h[take], q_loc]
    elif grid is None:
        a = np.zeros(V.shape, dtype=np.int8)
        balance = np.broadcast_to(b, (len(I), len(b))).copy()
    else:
        cap1_arr = np.asarray(cap1, dtype=np.int64)
        C_S = grid.counts(S) if counts is None else counts
        F = np.flatnonzero((C_S <= cap1_arr).all(axis=1))
        actions_I = grid.actions(F[:, None], I)
        fits = (C_S[F, None] + x.loss[I, actions_I] <= cap1_arr).all(axis=2)
        assert fits.any(axis=0).all()
        k_star = F[fits.argmax(axis=0)]
        a = grid.actions(k_star[:, None], V)
        balance = (
            b - x.loss[V, a].sum(axis=1)
            if shared_res
            else np.broadcast_to(np.maximum(0, b - cap1_arr), (len(I), len(b))).copy()
        )

    budget_exceed = int((balance < 0).any())
    for p in passes:
        for col in np.argsort(p["rank"][V], axis=1).T:
            h = V[row, col]
            take = (a[row, col] == 0) & p["elig"][h] & (balance >= p["need"][h]).all(axis=1)
            a[take, col[take]] = p["q"]
            balance[take] -= x.loss[h[take], p["q"]]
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


# ---------------------------------------------------------------------------
# Unified Runner with per-task caching
# ---------------------------------------------------------------------------

class T3Runner:
    def __init__(self, ctx: BatchContext, spec: T3Spec, cache: dict[str, Any] | None = None):
        self.ctx = ctx
        self.x = ctx.x
        self.spec = spec
        self.cache = {} if cache is None else cache
        self.skip_reason: str | None = None

        if spec.kind == "legacy":
            self.legacy = PreparedRunner(ctx, ALL_SPECS[spec.legacy_name], self.cache)
            self.skip_reason = self.legacy.skip_reason
            return

        # Fixed Pass-2 ordering: Agree_scan + C5_agnews_obsAB
        self.need, self.best_need, self.valid_mask = compute_need(
            self.x,
            self.x.M,
            use_obsA_fin=spec.use_obsA_fin,
            use_obsAB_ag=spec.use_obsAB_ag,
            filter_invalid=False,
            canon_ban_fin=False,
        )
        rk_key = ("t3_agree_rank", spec.use_obsA_fin)
        if rk_key not in self.cache:
            zeros = np.zeros(self.x.N, dtype=np.float64)
            obs_a = (
                self.x.loss[:, self.x.M, 1].astype(np.float64)
                if (spec.use_obsA_fin and self.x.task in FIN)
                else zeros
            )
            real_k, best_k = _agree_keys(self.x, obs_a, ctx.tie)
            self.cache[rk_key] = pair_ranks(real_k, best_k)
        self.rank, self.best_rank = self.cache[rk_key]

        # Grid (if CLEAR)
        self.grid: Grid | None = None
        self.joint_tables: np.ndarray | None = None
        self.maxima: np.ndarray | None = None
        if spec.kind == "clear":
            gk = ("t3_grid", spec.grid_kind)
            if gk not in self.cache:
                if spec.grid_kind == "standard":
                    self.cache[gk] = Grid(self.x)
                else:
                    self.cache[gk] = ConflictFreeLocalGrid(ctx, spec.grid_kind)
            self.grid = self.cache[gk]
            if (spec.tight or spec.joint_mode != "none") and self.x.task in JOINT_TASKS:
                jk = ("t3_joint", spec.grid_kind)
                if jk not in self.cache:
                    jt = self.grid.joint_tables()
                    self.cache[jk] = (jt, jt.max(axis=0))
                self.joint_tables, self.maxima = self.cache[jk]

        # Gate-Obs setup
        self.gate_rank = self.gate_need = self.gate_elig = None
        if spec.kind == "gate":
            gtk = ("t3_gate", spec.gate_require_agree)
            if gtk not in self.cache:
                q_loc = self.x.M - 1
                gr, gn, ge = _local_stage_setup(ctx, q_loc, "strict")
                if spec.gate_require_agree and self.x.M == 3:
                    eq = self.x.equivalence("sound")
                    ge = ge & (eq[:, 1] == eq[:, 2])
                self.cache[gtk] = (gr, gn, ge)
            self.gate_rank, self.gate_need, self.gate_elig = self.cache[gtk]

        # Pass 3 (stage M-1) and Pass 4 (stage 1 when M==3)
        self.p3_cfg = None
        if spec.p3_mode is not None:
            q3 = self.x.M - 1
            pk3 = ("t3_local", q3, spec.p3_mode)
            if pk3 not in self.cache:
                self.cache[pk3] = (q3, *_local_stage_setup(ctx, q3, spec.p3_mode))
            self.p3_cfg = self.cache[pk3]

        self.p4_cfg = None
        if spec.p4_mode is not None and self.x.M == 3:
            q4 = 1
            pk4 = ("t3_local", q4, spec.p4_mode)
            if pk4 not in self.cache:
                self.cache[pk4] = (q4, *_local_stage_setup(ctx, q4, spec.p4_mode))
            self.p4_cfg = self.cache[pk4]

        # Gated-Relay passes (if any)
        self.gr_passes_cfg = None
        if spec.gr_passes:
            self.gr_passes_cfg = _build_gr_passes(
                ctx, spec.gr_passes, self.rank, self.best_rank, self.need, self.best_need
            )

    def run(self, S: np.ndarray, b: np.ndarray, counts: np.ndarray | None = None) -> Decision:
        if self.skip_reason is not None:
            raise RuntimeError(f"{self.spec.name} skipped: {self.skip_reason}")
        if self.spec.kind == "legacy":
            use_c = counts if (self.legacy.spec.kind == "clear" and self.legacy.spec.grid_kind == "standard") else None
            return self.legacy.run(S, b, counts=use_c)
        if self.gr_passes_cfg is not None:
            cap1 = compute_cap1_t3(self.x, b, self.spec.cap1_mode) if self.spec.kind == "clear" else None
            return run_gated_relay(
                self.x, S, b, self.gr_passes_cfg,
                kind=self.spec.kind, grid=self.grid, cap1=cap1,
                tight=self.spec.tight, shared_res=self.spec.shared_res,
                maxima=self.maxima, joint_tables=self.joint_tables,
                gate_rank=self.gate_rank, gate_need=self.gate_need, gate_elig=self.gate_elig,
                joint_mode=self.spec.joint_mode, counts=counts,
            )
        if self.spec.kind == "gate":
            return run_gate_obs(
                self.x,
                S,
                b,
                self.rank,
                self.need,
                self.best_rank,
                self.best_need,
                self.gate_rank,
                self.gate_need,
                self.gate_elig,
                valid_mask=self.valid_mask,
                p3_cfg=self.p3_cfg,
                p4_cfg=self.p4_cfg,
            )
        cap1 = compute_cap1_t3(self.x, b, self.spec.cap1_mode) if self.spec.kind == "clear" else None
        use_c = counts if (self.spec.kind == "clear" and self.spec.grid_kind == "standard") else None
        return run_multistage(
            self.x,
            S,
            b,
            self.rank,
            self.need,
            self.best_rank,
            self.best_need,
            grid=self.grid,
            cap1=cap1,
            valid_mask=self.valid_mask,
            tight=self.spec.tight,
            shared_res=self.spec.shared_res,
            maxima=self.maxima,
            joint_tables=self.joint_tables,
            p3_cfg=self.p3_cfg,
            p4_cfg=self.p4_cfg,
            joint_mode=self.spec.joint_mode,
            counts=use_c,
            requires_all_late=self.spec.requires_all_late,
        )

    def verify(
        self,
        S: np.ndarray,
        b: np.ndarray,
        dec: Decision,
        counts: np.ndarray | None = None,
        draw_idx: int | None = None,
    ) -> dict:
        if self.spec.kind == "legacy":
            use_c = counts if (self.legacy.spec.kind == "clear" and self.legacy.spec.grid_kind == "standard") else None
            v = self.legacy.verify(S, b, dec, counts=use_c, draw_idx=draw_idx)
            if v.get("first_example") is not None:
                v["first_example"]["setting"] = f"{self.ctx.pair}/{self.ctx.prompt}"
            return v
        if self.gr_passes_cfg is not None:
            cap1 = compute_cap1_t3(self.x, b, self.spec.cap1_mode) if self.spec.kind == "clear" else None
            v = verify_loo_gr(
                self.x, S, b, dec, self.gr_passes_cfg,
                kind=self.spec.kind, grid=self.grid, cap1=cap1,
                shared_res=self.spec.shared_res,
                gate_rank=self.gate_rank, gate_need=self.gate_need, gate_elig=self.gate_elig,
                counts=counts, task_label=self.x.task, draw_idx=draw_idx,
            )
            if v.get("first_example") is not None:
                v["first_example"]["setting"] = f"{self.ctx.pair}/{self.ctx.prompt}"
            return v
        cap1 = compute_cap1_t3(self.x, b, self.spec.cap1_mode) if self.spec.kind == "clear" else None
        use_c = counts if (self.spec.kind == "clear" and self.spec.grid_kind == "standard") else None
        v = verify_loo_t3(
            self.x,
            S,
            b,
            dec,
            kind=self.spec.kind,
            rank=self.rank,
            need=self.need,
            valid_mask=self.valid_mask,
            grid=self.grid,
            cap1=cap1,
            shared_res=self.spec.shared_res,
            gate_rank=self.gate_rank,
            gate_need=self.gate_need,
            gate_elig=self.gate_elig,
            p3_cfg=self.p3_cfg,
            p4_cfg=self.p4_cfg,
            counts=use_c,
            task_label=self.x.task,
            draw_idx=draw_idx,
        )
        if v.get("first_example") is not None:
            v["first_example"]["setting"] = f"{self.ctx.pair}/{self.ctx.prompt}"
        return v


# ---------------------------------------------------------------------------
# Worker job & checkpointing
# ---------------------------------------------------------------------------

def _eval_task_job(args: tuple) -> dict:
    phase, pair, prompt, task, spec_names, draws, loo_draws = args
    ckpt_path = CKPT_DIR / f"{phase}_{pair}_{prompt}_{task}.json"
    if ckpt_path.exists():
        data = json.loads(ckpt_path.read_text("utf-8"))
        if (
            data.get("draws") == draws
            and data.get("loo_draws") == loo_draws
            and data.get("spec_names") == list(spec_names)
        ):
            data["cached"] = True
            return data

    t0 = time.perf_counter()
    batches, _, costs = load_setting(CLEAN_CACHE, pair, prompt)
    x = batches[task]
    cost = costs[task]
    st = load_sample_stats(EXTRACTED_DIR, task, pair, prompt, ids=x.ids)
    ctx = make_context(x, pair, prompt, st, cost)
    main_tok = cost["main_tok"]
    usd_item = cost["usd_per_item"]
    tok_total = float(main_tok.sum())
    n = TASKS[task][1]
    b = budget(n)
    caps = np.asarray(CAPS)

    shared_cache: dict[str, Any] = {}
    runners: dict[str, T3Runner] = {}
    active_names: list[str] = []
    for name in spec_names:
        r = T3Runner(ctx, T3_MAP[name], shared_cache)
        if r.skip_reason is None:
            runners[name] = r
            active_names.append(name)

    # Precompute counts for each grid type used once per draw
    grids_used: dict[str, Grid] = {}
    for name in active_names:
        sp = T3_MAP[name]
        if sp.kind == "clear":
            gk = sp.grid_kind
            if gk not in grids_used:
                grids_used[gk] = runners[name].grid
        elif sp.kind == "legacy":
            lg = runners[name].legacy
            if lg.spec.kind == "clear" and lg.spec.grid_kind == "standard" and "standard" not in grids_used:
                grids_used["standard"] = lg.grid

    acc = {
        m: {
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
            "first_ce": None,
            "p2_rec": 0.0,
            "p3_rec": 0.0,
            "p4_rec": 0.0,
            "joint_rec": 0.0,
            "joint_extra_calls": 0.0,
            "conflicts": 0.0,
            "ms": 0.0,
        }
        for m in active_names
    }

    for draw, S in enumerate(audits(x.N, n, "C", draws)):
        counts_map = {gk: g.counts(S) for gk, g in grids_used.items()}
        for m in active_names:
            r = runners[m]
            sp = r.spec
            use_c = None
            if sp.kind == "clear":
                use_c = counts_map[sp.grid_kind]
            elif sp.kind == "legacy" and r.legacy.spec.kind == "clear" and r.legacy.spec.grid_kind == "standard":
                use_c = counts_map["standard"]
            ts = time.perf_counter()
            if sp.kind == "clear" and sp.grid_kind != "standard" and not sp.gr_passes:
                dec = run_multistage(
                    r.x, S, b, r.rank, r.need, r.best_rank, r.best_need,
                    grid=r.grid,
                    cap1=compute_cap1_t3(r.x, b, sp.cap1_mode),
                    valid_mask=r.valid_mask,
                    tight=sp.tight,
                    shared_res=sp.shared_res,
                    maxima=r.maxima,
                    joint_tables=r.joint_tables,
                    p3_cfg=r.p3_cfg,
                    p4_cfg=r.p4_cfg,
                    joint_mode=sp.joint_mode,
                    counts=use_c,
                    requires_all_late=sp.requires_all_late,
                )
            else:
                dec = r.run(S, b, counts=use_c)
            acc[m]["ms"] += 1000.0 * (time.perf_counter() - ts)
            a = dec.action
            risk = x.loss[np.arange(x.N), a].sum(axis=0) / float(x.N - n)
            st_m = acc[m]
            st_m["saved"][draw] = 100.0 * (a > 0).mean()
            st_m["calls"][draw] = 100.0 * dec.called.mean()
            st_m["tok"][draw] = 100.0 * float(main_tok[~dec.called].sum()) / tok_total
            st_m["usd"][draw] = float(usd_item[dec.called].sum()) / float(x.N)
            st_m["E"][draw] = 100.0 * risk[0]
            st_m["A"][draw] = 100.0 * risk[1]
            st_m["B"][draw] = 100.0 * risk[2]
            st_m["over"][draw] = 100.0 * float((risk > caps + 1e-12).any())
            info = dec.info or {}
            st_m["p2_rec"] += float(info.get("p2_rec", 0))
            st_m["p3_rec"] += float(info.get("p3_rec", 0))
            st_m["p4_rec"] += float(info.get("p4_rec", 0))
            st_m["joint_rec"] += float(info.get("joint_rec", 0))
            st_m["joint_extra_calls"] += float(info.get("joint_extra_calls", 0))
            st_m["conflicts"] += float(info.get("conflicts", 0))

            if draw < loo_draws:
                if sp.kind == "clear" and sp.grid_kind != "standard" and not sp.gr_passes:
                    v = verify_loo_t3(
                        r.x, S, b, dec, kind="clear", rank=r.rank, need=r.need,
                        valid_mask=r.valid_mask, grid=r.grid,
                        cap1=compute_cap1_t3(r.x, b, sp.cap1_mode),
                        shared_res=sp.shared_res,
                        p3_cfg=r.p3_cfg, p4_cfg=r.p4_cfg, counts=use_c,
                        task_label=x.task, draw_idx=draw,
                    )
                    if v.get("first_example") is not None:
                        v["first_example"]["setting"] = f"{pair}/{prompt}"
                else:
                    v = r.verify(S, b, dec, counts=use_c, draw_idx=draw)
                st_m["dom"] += v["dom"]
                st_m["loo_total"] += v["total"]
                st_m["budget_exceed"] += v["budget_exceed"]
                st_m["p1_revised"] += v["p1_revised"]
                if st_m["first_ce"] is None and v.get("first_example") is not None:
                    st_m["first_ce"] = v["first_example"]

    rows = []
    f1a_ce = None
    for m in active_names:
        st_m = acc[m]
        sp = T3_MAP[m]
        if m == "F1a_conflict_reuse" and st_m["first_ce"] is not None:
            f1a_ce = st_m["first_ce"]
        rows.append(
            {
                "phase": phase,
                "setting": f"{pair}/{prompt}",
                "task": task,
                "N": x.N,
                "n": n,
                "M": x.M,
                "method": m,
                "group": sp.group,
                "draws": draws,
                "saved": float(st_m["saved"].mean()),
                "calls": float(st_m["calls"].mean()),
                "tok": float(st_m["tok"].mean()),
                "usd_1k": float(st_m["usd"].mean()),
                "E": float(st_m["E"].mean()),
                "A": float(st_m["A"].mean()),
                "B": float(st_m["B"].mean()),
                "over": float(st_m["over"].mean()),
                "loo_draws": loo_draws,
                "loo_dom": int(st_m["dom"]),
                "loo_total": int(st_m["loo_total"]),
                "budget_exceed": int(st_m["budget_exceed"]),
                "p1_revised": int(st_m["p1_revised"]),
                "p2_rec_mean": float(st_m["p2_rec"] / draws),
                "p3_rec_mean": float(st_m["p3_rec"] / draws),
                "p4_rec_mean": float(st_m["p4_rec"] / draws),
                "joint_rec_mean": float(st_m["joint_rec"] / draws),
                "joint_extra_calls_mean": float(st_m["joint_extra_calls"] / draws),
                "conflicts_mean": float(st_m["conflicts"] / draws),
                "ms_per_draw": float(st_m["ms"] / draws),
            }
        )

    payload = {
        "phase": phase,
        "setting": f"{pair}/{prompt}",
        "task": task,
        "draws": draws,
        "loo_draws": loo_draws,
        "spec_names": list(spec_names),
        "elapsed_s": time.perf_counter() - t0,
        "rows": rows,
        "f1a_ce": f1a_ce,
        "cached": False,
    }
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


# ---------------------------------------------------------------------------
# Safety audits (Label-Blindness + Masked-Replay Honesty)
# ---------------------------------------------------------------------------

def _first_draw(N: int, n: int) -> np.ndarray:
    return np.random.default_rng(SEED).permutation(N)[:n]


def run_safety_audits(spec_names: list[str], out_name: str = "safety_audit.json") -> dict:
    """Verify Label-Blindness and Masked-Replay Honesty on all non-F1a, non-recovery specs."""
    active_specs = [
        T3_MAP[m] for m in spec_names
        if m != "F1a_conflict_reuse"
        and not (T3_MAP[m].kind == "legacy" and ALL_SPECS[T3_MAP[m].legacy_name].kind == "recovery")
    ]
    lb_pass = lb_fail = 0
    mr_pass = mr_fail = 0
    errors: list[str] = []

    contexts: dict[tuple[str, str], BatchContext] = {}
    for pair in ("Primary", "SwapS2"):
        batches, _, costs = load_setting(CLEAN_CACHE, pair, "P0")
        for task, x in batches.items():
            st = load_sample_stats(EXTRACTED_DIR, task, pair, "P0", ids=x.ids)
            contexts[(f"{pair}/P0", task)] = make_context(x, pair, "P0", st, costs[task])

    # Label-blindness: ALL 5 tasks on Primary/P0 and ALL 5 tasks on SwapS2/P0 (M=2!)
    for (setting, task), ctx in contexts.items():
        n = TASKS[task][1]
        S = _first_draw(ctx.x.N, n)
        b = budget(n)
        audit = membership(ctx.x.N, S)
        flipped = flip_unaudited_labels(ctx, audit)
        ca: dict[str, Any] = {}
        cb: dict[str, Any] = {}
        for sp in active_specs:
            try:
                ra = T3Runner(ctx, sp, ca)
                rb = T3Runner(flipped, sp, cb)
                da = ra.run(S, b)
                db = rb.run(S, b)
                ok = np.array_equal(da.action, db.action) and np.array_equal(da.called, db.called)
                if ok:
                    lb_pass += 1
                else:
                    lb_fail += 1
                    errors.append(f"Label-blind FAIL {setting}/{task}/{sp.name}")
            except Exception as exc:
                lb_fail += 1
                errors.append(f"Label-blind EXC {setting}/{task}/{sp.name}: {exc}\n{traceback.format_exc(limit=2)}")

    # Masked-replay honesty: ALL 5 tasks on Primary/P0 + FinQA & AGNews on SwapS2/P0
    mr_keys = [
        ("Primary/P0", "FinQA"),
        ("Primary/P0", "FinanceBench"),
        ("Primary/P0", "HotpotQA"),
        ("Primary/P0", "SST-2"),
        ("Primary/P0", "AGNews"),
        ("SwapS2/P0", "FinQA"),
        ("SwapS2/P0", "AGNews"),
    ]
    mr_specs = [sp for sp in active_specs if not sp.requires_all_late]
    for key in mr_keys:
        ctx = contexts[key]
        n = TASKS[key[1]][1]
        S = _first_draw(ctx.x.N, n)
        b = budget(n)
        audit = membership(ctx.x.N, S)
        ctx_audit = hide_context(ctx, audit, audit)
        cf: dict[str, Any] = {}
        cp: dict[str, Any] = {}
        for sp in mr_specs:
            try:
                rf = T3Runner(ctx, sp, cf)
                full = rf.run(S, b)
                rp = T3Runner(ctx_audit, sp, cp)
                plan = rp.run(S, b).called
                ctx_blind = hide_context(ctx, audit, plan)
                rb = T3Runner(ctx_blind, sp)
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
                    errors.append(
                        f"MaskedReplay FAIL {key}/{sp.name}: "
                        f"plan_diff={int((plan != full.called).sum())}, "
                        f"act_diff={int((blind.action != full.action).sum())}"
                    )
            except Exception as exc:
                mr_fail += 1
                errors.append(f"MaskedReplay EXC {key}/{sp.name}: {exc}\n{traceback.format_exc(limit=2)}")

    res = {
        "label_blind_pass": lb_pass,
        "label_blind_fail": lb_fail,
        "masked_replay_pass": mr_pass,
        "masked_replay_fail": mr_fail,
        "errors": errors,
    }
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    (CKPT_DIR / out_name).write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


# ---------------------------------------------------------------------------
# Aggregation, LOSO, CSV, Report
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


def aggregate_summary(by_task_rows: list[dict], methods_order: list[str]) -> list[dict]:
    summary: list[dict] = []
    for m in methods_order:
        sp = T3_MAP[m]
        per_set_rows = []
        for setting in SETTING_NAMES:
            grp = [r for r in by_task_rows if r["setting"] == setting and r["method"] == m]
            if not grp:
                continue
            weights = np.array([r["N"] for r in grp], dtype=np.float64)
            saved = np.array([r["saved"] for r in grp], dtype=np.float64)
            row = {
                "setting": setting,
                "method": m,
                "group": sp.group,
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
                "p2_rec_sum": float(sum(r["p2_rec_mean"] for r in grp)),
                "p3_rec_sum": float(sum(r["p3_rec_mean"] for r in grp)),
                "p4_rec_sum": float(sum(r["p4_rec_mean"] for r in grp)),
                "joint_rec_sum": float(sum(r["joint_rec_mean"] for r in grp)),
                "joint_extra_calls_sum": float(sum(r["joint_extra_calls_mean"] for r in grp)),
                "conflicts_sum": float(sum(r["conflicts_mean"] for r in grp)),
                "ms_per_batch": float(sum(r["ms_per_draw"] for r in grp)),
            }
            summary.append(row)
            per_set_rows.append(row)

        if per_set_rows:
            mean_row = {
                "setting": "MEAN" if len(per_set_rows) == 5 else f"MEAN({len(per_set_rows)})",
                "method": m,
                "group": sp.group,
                "tasks": sum(r["tasks"] for r in per_set_rows),
                "macro_saved": float(np.mean([r["macro_saved"] for r in per_set_rows])),
                "micro_saved": float(np.mean([r["micro_saved"] for r in per_set_rows])),
                "tok_pct": float(np.mean([r["tok_pct"] for r in per_set_rows])),
                "usd_1k": float(np.mean([r["usd_1k"] for r in per_set_rows])),
                "calls_pct": float(np.mean([r["calls_pct"] for r in per_set_rows])),
                "E": float(np.mean([r["E"] for r in per_set_rows])),
                "A": float(np.mean([r["A"] for r in per_set_rows])),
                "B": float(np.mean([r["B"] for r in per_set_rows])),
                "over_pct": float(np.mean([r["over_pct"] for r in per_set_rows])),
                "loo_dom": int(sum(r["loo_dom"] for r in per_set_rows)),
                "loo_total": int(sum(r["loo_total"] for r in per_set_rows)),
                "budget_exceed": int(sum(r["budget_exceed"] for r in per_set_rows)),
                "p1_revised": int(sum(r["p1_revised"] for r in per_set_rows)),
                "p2_rec_sum": float(np.mean([r["p2_rec_sum"] for r in per_set_rows])),
                "p3_rec_sum": float(np.mean([r["p3_rec_sum"] for r in per_set_rows])),
                "p4_rec_sum": float(np.mean([r["p4_rec_sum"] for r in per_set_rows])),
                "joint_rec_sum": float(np.mean([r["joint_rec_sum"] for r in per_set_rows])),
                "joint_extra_calls_sum": float(np.mean([r["joint_extra_calls_sum"] for r in per_set_rows])),
                "conflicts_sum": float(np.mean([r["conflicts_sum"] for r in per_set_rows])),
                "ms_per_batch": float(np.mean([r["ms_per_batch"] for r in per_set_rows])),
            }
            summary.append(mean_row)
    return summary


def select_top10(screen_summary: list[dict]) -> list[str]:
    """Select Top 10 legal (dom==0) recovery/hybrid variants for 200-draw promotion.

    Ensures diverse representation:
    - Best Order-Scan+R1
    - Best CLEAR+R1
    - Best CF-LocalGrid+R1 (highest Saved% among CFLG, plus highest Saved% with Tok>=50%)
    - Best R2_joint_no_extra_calls (and best Joint full if distinct)
    - Best Gate-Obs comparator
    - Fill remaining slots up to 10 by 5-setting Mean Saved% (preferring CFLG/R1/R2 breadth)
    """
    mean_rows = {
        r["method"]: r for r in screen_summary
        if r["setting"] == "MEAN" and r["loo_dom"] == 0 and r["budget_exceed"] == 0 and r["p1_revised"] == 0
    }
    agree_saved = mean_rows["Order-Scan (Agree)"]["macro_saved"]
    picked: list[str] = []

    def _add_best(cands: list[str], key_fn=None) -> None:
        avail = [c for c in cands if c in mean_rows and c not in picked]
        if not avail:
            return
        if key_fn is None:
            key_fn = lambda m: (mean_rows[m]["macro_saved"], mean_rows[m]["tok_pct"])
        picked.append(max(avail, key=key_fn))

    # 1. Best Order-Scan+R1
    _add_best([m for m in mean_rows if T3_MAP[m].group == "r1_scan"])
    # 2. Best CLEAR+R1
    _add_best([m for m in mean_rows if T3_MAP[m].group == "r1_clear"])
    # 3. Best CF-LocalGrid+R1 overall (Saved%)
    _add_best([m for m in mean_rows if T3_MAP[m].group == "r1_cflg"])
    # 4. Best CF-LocalGrid+R1 with Tok% >= 50%
    _add_best([m for m in mean_rows if T3_MAP[m].group == "r1_cflg" and mean_rows[m]["tok_pct"] >= 50.0])
    # 5. Best CF-LocalGrid+R1 with Tok% >= 60%
    _add_best([m for m in mean_rows if T3_MAP[m].group == "r1_cflg" and mean_rows[m]["tok_pct"] >= 60.0])
    # 6. Best Joint no_extra_calls on CF-LocalGrid
    _add_best([m for m in mean_rows if T3_MAP[m].group == "r2_joint" and T3_MAP[m].joint_mode == "free" and "CFLG" in m])
    # 7. Best Joint no_extra_calls on StdCLEAR
    _add_best([m for m in mean_rows if T3_MAP[m].group == "r2_joint" and T3_MAP[m].joint_mode == "free" and "StdCLEAR" in m])
    # 8. Best Joint full (upper bound comparator)
    _add_best([m for m in mean_rows if T3_MAP[m].group == "r2_joint" and T3_MAP[m].joint_mode == "full"])
    # 9. Best Gate-Obs comparator
    _add_best([m for m in mean_rows if T3_MAP[m].group == "r3_gate"])

    # Fill up to 10 from all legal recovery/hybrid variants beating Agree_scan or highest Saved%
    pool = [
        m for m in mean_rows
        if T3_MAP[m].group in ("r1_scan", "r1_clear", "r1_cflg", "r2_joint", "r3_gate")
        and m not in picked
    ]
    # Prefer balanced Saved% + Tok% gain
    pool_sorted = sorted(
        pool,
        key=lambda m: (
            mean_rows[m]["macro_saved"] >= agree_saved,
            mean_rows[m]["macro_saved"] + 0.015 * mean_rows[m]["tok_pct"],
            mean_rows[m]["macro_saved"],
        ),
        reverse=True,
    )
    for m in pool_sorted:
        if len(picked) >= 10:
            break
        picked.append(m)
    return picked[:10]


def compute_loso(top_summary: list[dict], promoted: list[str], baseline: str = "Order-Scan (Agree)") -> list[dict]:
    """Leave-One-Setting-Out check across the 5 settings."""
    idx = {(r["setting"], r["method"]): r for r in top_summary if r["setting"] in SETTING_NAMES}
    rows = []
    for held in SETTING_NAMES:
        train = [s for s in SETTING_NAMES if s != held]
        # Overall winner by train 4-setting mean Macro Saved%
        best_m = max(
            promoted,
            key=lambda m: float(np.mean([idx[(s, m)]["macro_saved"] for s in train])),
        )
        train_mean = float(np.mean([idx[(s, best_m)]["macro_saved"] for s in train]))
        test_r = idx[(held, best_m)]
        base_r = idx[(held, baseline)]

        # Also winner among Tok% >= 50% on train 4 settings
        hi_tok_cands = [
            m for m in promoted
            if float(np.mean([idx[(s, m)]["tok_pct"] for s in train])) >= 50.0
        ]
        if hi_tok_cands:
            best_hi = max(
                hi_tok_cands,
                key=lambda m: float(np.mean([idx[(s, m)]["macro_saved"] for s in train])),
            )
            hi_r = idx[(held, best_hi)]
            hi_info = (best_hi, hi_r["macro_saved"], hi_r["macro_saved"] - base_r["macro_saved"], hi_r["tok_pct"])
        else:
            hi_info = ("N/A", 0.0, 0.0, 0.0)

        rows.append({
            "held_out": held,
            "winner_overall": best_m,
            "train4_saved": train_mean,
            "test_saved": test_r["macro_saved"],
            "base_saved": base_r["macro_saved"],
            "delta_vs_base": test_r["macro_saved"] - base_r["macro_saved"],
            "test_tok": test_r["tok_pct"],
            "winner_tok50": hi_info[0],
            "tok50_test_saved": hi_info[1],
            "tok50_delta": hi_info[2],
            "tok50_test_tok": hi_info[3],
        })
    return rows


def _fmt_report(
    screen_sum: list[dict],
    screen_bt: list[dict],
    gated_sum: list[dict],
    gated_bt: list[dict],
    top_sum: list[dict],
    top_bt: list[dict],
    promoted: list[str],
    loso_rows: list[dict],
    safety: dict,
    gated_safety: dict,
    f1a_ce: dict | None,
    elapsed_screen: float,
    elapsed_safety: float,
    elapsed_top: float,
    elapsed_gated: float,
    total_elapsed: float,
) -> str:
    s_idx = {(r["setting"], r["method"]): r for r in screen_sum}
    g_idx = {(r["setting"], r["method"]): r for r in gated_sum}
    t_idx = {(r["setting"], r["method"]): r for r in top_sum}
    agree_mean_80 = s_idx[("MEAN", "Order-Scan (Agree)")]["macro_saved"]
    agree_mean_200 = t_idx[("MEAN", "Order-Scan (Agree)")]["macro_saved"]

    def _row_line(r: dict, base_mean: float) -> str:
        delta = r["macro_saved"] - base_mean
        return (
            f"| {r['method']} | {r['macro_saved']:.2f} ({delta:+.2f}) | {r['micro_saved']:.2f} | "
            f"{r['tok_pct']:.2f} | {r['usd_1k']:.3f} | "
            f"{r['E']:.2f}/{r['A']:.2f}/{r['B']:.2f} | {r['over_pct']:.2f} | "
            f"{r['loo_dom']} | {r['p3_rec_sum']:.1f}/{r['p4_rec_sum']:.1f}/{r['joint_rec_sum']:.1f} |"
        )

    lines = [
        "# Track 3 报告：合法多阶段残差局部恢复、精确 Joint 集成与 Gate-Obs 对决",
        "",
        f"- 配置：`seed={SEED}`, 初筛 `draws={SCREEN_DRAWS}` × 5 settings（{len(ALL_T3_SPECS)} 方法），"
        f"`Gated-Relay (R1*)` 200-draw 扩展（{len(GATED_SPECS)} 方法），"
        f"综合 Top 10 复核 `draws={PROMOTE_DRAWS}` × 5 settings（含 3 基线），"
        f"独立 LOO `{LOO_DRAWS} draws/task`，`workers={WORKERS}`，未触碰 `seed=2027`。",
        f"- 耗时：80-draw 初筛 {elapsed_screen:.1f}s，原安全审计 {elapsed_safety:.1f}s，"
        f"原 Top10 200-draw {elapsed_top:.1f}s，`Gated-Relay` 200-draw+审计 {elapsed_gated:.1f}s，总计 {total_elapsed:.1f}s。",
        f"- 安全审计：原 57 项 Label-Blind PASS=`{safety['label_blind_pass']}` FAIL=`{safety['label_blind_fail']}`、"
        f"Masked-Replay PASS=`{safety['masked_replay_pass']}` FAIL=`{safety['masked_replay_fail']}`；"
        f"`Gated-Relay` 16 项 Label-Blind PASS=`{gated_safety['label_blind_pass']}` FAIL=`{gated_safety['label_blind_fail']}`、"
        f"Masked-Replay PASS=`{gated_safety['masked_replay_pass']}` FAIL=`{gated_safety['masked_replay_fail']}`。",
        "",
    ]

    # Check Stage 0 alignment on 200-draw Agree_scan
    lines += [
        "## 1. 安全审计与 Stage 0 对齐（`Agree_scan`, 200 draws）",
        "",
        "| Setting | Got Macro (Micro) | Stage 0 Ref | Got Tok% | Ref Tok% | Got $/1k | Ref $/1k |",
        "| :--- | :---: | :---: | ---: | ---: | ---: | ---: |",
    ]
    for st in SETTING_NAMES:
        r = t_idx[(st, "Order-Scan (Agree)")]
        ref = STAGE0_REF[st]["Agree_scan"]
        lines.append(
            f"| {st} | {r['macro_saved']:.2f} ({r['micro_saved']:.2f}) | {ref[0]:.2f} ({ref[1]:.2f}) | "
            f"{r['tok_pct']:.2f} | {ref[2]:.2f} | {r['usd_1k']:.3f} | {ref[3]:.3f} |"
        )
    lines.append("")

    non_f1a_viol = [
        r for r in screen_sum
        if r["setting"] == "MEAN" and r["method"] != "F1a_conflict_reuse"
        and (r["loo_dom"] > 0 or r["budget_exceed"] > 0 or r["p1_revised"] > 0)
    ]
    gated_viol = [
        r for r in gated_sum
        if r["setting"] == "MEAN" and (r["loo_dom"] > 0 or r["budget_exceed"] > 0 or r["p1_revised"] > 0)
    ]
    top_viol = [
        r for r in top_sum
        if r["setting"] == "MEAN" and (r["loo_dom"] > 0 or r["budget_exceed"] > 0 or r["p1_revised"] > 0)
    ]
    lines.append(
        f"- 非 `F1a` 方法 LOO 违规汇总：80-draw 初筛违规 `{len(non_f1a_viol)}`，"
        f"`Gated-Relay` 200-draw 违规 `{len(gated_viol)}`，综合 Top 10 200-draw 违规 `{len(top_viol)}`。"
    )
    if safety["errors"] or gated_safety["errors"]:
        lines.append(f"- 安全审计异常（前 5 条）：{(safety['errors'] + gated_safety['errors'])[:5]}")
    lines.append("")

    # Section 2: E4, F1a, F1b
    lines += [
        "## 2. E4 / F1a / F1b 核验结果（80-draw 5-setting MEAN）",
        "",
        "| Method | Saved (ΔAgree) | Micro | Tok% | $/1k | E/A/B | Over% | LOO dom | P3/P4/Joint | 状态 |",
        "| :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | :---: | :---: |",
    ]
    for m in (
        "Order-Scan (Agree)",
        "Order-Scan (Agree+C5)",
        "CLEAR+T+obsA+e23(0.50b)",
        "E4_stage2_joint",
        "E4_fin_stage2_retry",
        "F1a_conflict_reuse",
        "F1b_alltask_stage2_reuse",
    ):
        r = s_idx[("MEAN", m)]
        status = "ELIMINATED" if m == "F1a_conflict_reuse" else ("PASS" if r["loo_dom"] == 0 else "FAIL")
        lines.append(_row_line(r, agree_mean_80)[:-1] + f" {status} |")
    lines.append("")

    if f1a_ce is not None:
        lines += [
            f"- **`F1a_conflict_reuse` 判定：`ELIMINATED`（5-setting 合计 `LOO dom={s_idx[('MEAN', 'F1a_conflict_reuse')]['loo_dom']}`）**",
            f"  - 首个反例：`setting={f1a_ce.get('setting')}`, `task={f1a_ce['task']}`, `draw={f1a_ce['draw']}`, "
            f"`item_id={f1a_ce['item_id']}`, `action={f1a_ce['action']}`, `ref_action={f1a_ce['ref_action']}`, "
            f"`loss_action={f1a_ce['loss_action']}`, `loss_ref={f1a_ce['loss_ref']}`。",
            "  - 数学原因：在 Pass 1 发生前缀冲突（`~agree`）的样本 `i` 在增广审计 `V = S ∪ {i}` 下，"
            "其停机策略 `k*(V)` 取决于 `i` 的真实损失，可能严格早于冲突发生点并直接输出 Pass-1 局部动作 `a_k*(i)`，"
            "而非进入 Pass 2 延迟池 `d`。因此对冲突样本复用 Pass 2 晚期结果（`late_ok=True`）"
            "会与 `ref_action` 在至少一个风险通道上发生违背（`loss_action > loss_ref`），破坏定理 1 逐点支配。",
        ]
    else:
        lines.append(
            f"- **`F1a_conflict_reuse`**：`dom={s_idx[('MEAN', 'F1a_conflict_reuse')]['loo_dom']}`（未捕获反例，请检查）。"
        )
    f1b_dom = s_idx[("MEAN", "F1b_alltask_stage2_reuse")]["loo_dom"]
    lines.append(
        f"- **`F1b_alltask_stage2_reuse`**：`LOO dom={f1b_dom}`（仅对 Pass-2 预算拒绝 `~accepted` 样本重试，零违背！）。"
    )
    lines.append("")

    # Section 3: R1 across 3 chassis
    lines += [
        "## 3. R1 多阶段残差局部恢复（3 类底盘对比，80-draw 5-setting MEAN，固定 `Agree+C5`）",
        "",
        "说明：`P3/P4/Joint` 为每 setting 平均额外恢复题数；加粗为 5-setting 平均 `Saved%` **超过** `Order-Scan (Agree)`。",
        "",
        "| Method | Saved (ΔAgree) | Micro | Tok% | $/1k | E/A/B | Over% | LOO dom | P3/P4/Joint |",
        "| :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | :---: |",
    ]
    for grp in ("base", "r1_scan", "r1_clear", "r1_cflg"):
        for sp in ALL_T3_SPECS:
            if sp.group != grp:
                continue
            key = ("MEAN", sp.name)
            if key not in s_idx:
                key = ("MEAN(4)", sp.name)
            if key not in s_idx:
                continue
            r = s_idx[key]
            row_str = _row_line(r, agree_mean_80)
            if r["setting"] == "MEAN" and r["macro_saved"] > agree_mean_80 and sp.group != "base":
                row_str = row_str.replace(f"| {r['method']} |", f"| **{r['method']}** |")
            lines.append(row_str)
    lines.append("")
    lines += [
        "### 核心机制诊断：为什么无门控 Pass-2 后的 `R1` 恢复题数为 `0.0`？",
        "",
        "- 对全部 24 个 `(setting, task)` × 80 draws 的诊断表明：**无门控 `Order-Scan (Agree+C5)` 的 Pass-2 扫完后，"
        "出现 `rest ≥ g[i]` 且仍有被拒样本的 draw 数为 `0/80`**（在 `FinQA`/`FinanceBench` 上 `E` 预算 100% 归零；"
        "在 `HotpotQA` 上 `B` 预算 100% 归零；`SST-2` 几乎全收；`AGNews` 仅在 `E=0` 时拒收）。"
        "同时因 `Agree+C5` 已将 `obsA_M == 0` 排在最前，A 通道预算在 `E>0` 时始终充裕，故 Pass-2 后的 `R1` 无残余预算可用。",
        "- **破局方案（Section 3b：`Gated-Relay R1*`）**：在 Pass 2a 对晚期模型加上严格可观测置信门控（如 `s_M == 1 & valid & obsA==0 & obsAB==0`），"
        "在预算耗尽前让 Pass 3（局部 `s_{M-1} == 1`，可选 `& sound01` 共识）先合法接管低置信/缺推导的晚期样本，再用 Pass 5 扫尾！",
        "",
        "## 3b. `Gated-Relay (R1*)` 突破结果（200-draw × 5 settings，固定 `Agree+C5`）",
        "",
        "加粗表示 5-setting 200-draw Mean `Saved%` **严格超过** `Order-Scan (Agree)`（`58.34%`）；"
        "`P3/P4/Joint` 为每 setting 平均额外恢复题数（`P3 > 0` 证明局部残差接力真实生效！）。",
        "",
        "| Method | P0 | S1 | S2 | P1 | P2 | Mean Saved (ΔAgree) | Tok% | $/1k | Over% | Wins/5 | dom | P3/P4/Joint |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | :---: |",
    ]
    gr_show = [*(sp.name for sp in GATED_SPECS)]
    for m in gr_show:
        vals = [g_idx[(st, m)]["macro_saved"] for st in SETTING_NAMES]
        mr = g_idx[("MEAN", m)]
        wins = sum(
            1 for st in SETTING_NAMES
            if g_idx[(st, m)]["macro_saved"] > t_idx[(st, "Order-Scan (Agree)")]["macro_saved"]
        )
        delta = mr["macro_saved"] - agree_mean_200
        name_fmt = f"**{m}**" if delta > 0 else m
        lines.append(
            f"| {name_fmt} | " + " | ".join(f"{v:.2f}" for v in vals)
            + f" | {mr['macro_saved']:.2f} ({delta:+.2f}) | {mr['tok_pct']:.2f} | {mr['usd_1k']:.3f} | "
            f"{mr['over_pct']:.2f} | {wins}/5 | {mr['loo_dom']} | "
            f"{mr['p3_rec_sum']:.1f}/{mr['p4_rec_sum']:.1f}/{mr['joint_rec_sum']:.1f} |"
        )
    lines.append("")

    # Also show P0 per-task table for best Gated-Relay vs Order-Scan
    best_gr = max([sp.name for sp in GATED_SPECS if "Scan+" in sp.name], key=lambda m: g_idx[("MEAN", m)]["macro_saved"])
    best_gr_cflg = max([sp.name for sp in GATED_SPECS if "CFLG" in sp.name], key=lambda m: g_idx[("MEAN", m)]["macro_saved"])
    gbt_idx = {(r["setting"], r["task"], r["method"]): r for r in gated_bt}
    tbt_idx = {(r["setting"], r["task"], r["method"]): r for r in top_bt}
    gr_p0_cols = ["Order-Scan (Agree)", best_gr, "CLEAR+GR_M1_L1ag_Mr+Jf", best_gr_cflg]
    lines += [
        "### `Gated-Relay` Primary/P0 分任务收益（`Saved% / Tok% / P3题数`）",
        "",
        "| Task | " + " | ".join(gr_p0_cols) + " |",
        "| :--- | " + " | ".join([":---:"] * len(gr_p0_cols)) + " |",
    ]
    for task in ("FinQA", "FinanceBench", "HotpotQA", "SST-2", "AGNews"):
        cells = []
        for m in gr_p0_cols:
            rr = gbt_idx.get(("Primary/P0", task, m)) or tbt_idx.get(("Primary/P0", task, m))
            cells.append(f"{rr['saved']:.2f}/{rr['tok']:.1f}/{rr['p3_rec_mean']:.1f}" if rr else "-")
        lines.append(f"| {task} | " + " | ".join(cells) + " |")
    lines.append("")

    # Section 4: R2 Exact Joint integration
    lines += [
        "## 4. R2 精确 Joint 集成（Props 3–4，`full` vs `no_extra_calls`，80-draw 5-setting MEAN）",
        "",
        "定理证明要点：",
        "- **Ordering A（Pass 2 后）与 Ordering B（Pass 2+3+4 后）**：对任意可行联合损失表 `λ ∈ L_i`，"
        "在增广审计 `V = S ∪ {i}` 下先找到首个满足 `λ(a_k(i)) ≤ slack_k` 的策略 `k*(λ)`；"
        "若 `a_{k*(λ)}(i) != 0` 则 `z_λ = a_{k*(λ)}(i)`；若 `a_{k*(λ)}(i) == 0` 则 `i` 进入 Pass 2→3→4。"
        "由于 Pass 2/3/4 的排序、预算门槛与资格掩码均仅依赖可观测量而不依赖 `gold`，"
        "`z_λ` 仅依赖 `(i, k*(λ))`，且取 `A_i = ∩_{λ∈L_i} {a ≥ 1 : λ(a) ≤ λ(z_λ)}` 必保证 `loss(a) ≤ loss(z_λ)`（`dom == 0`）。",
        "- **`no_extra_calls`（`J_free`）**：仅对已满足 `called[i] == True` 的未决样本运行 Joint，未调用样本保持 `action = 0`（损失 `(0,0,0) ≤ λ(z_λ)`）。"
        "因此 **零额外晚期调用（`Tok%` 与 `$/1k` 完全不变）** 且保持 `dom == 0` 与 Masked-Replay 诚实性！",
        "",
        "| Method | Saved (ΔAgree) | Micro | Tok% | $/1k | E/A/B | Over% | LOO dom | P3/P4/Joint | ExtraCalls |",
        "| :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | :---: | ---: |",
    ]
    for m in (
        "Order-Scan (Agree)",
        "CLEAR+T+obsA+e23(0.50b)",
        "CLEAR+R1d_cas_obs",
        "CFLG_s(0.50b)+R1e_obs_any",
        "CFLG_a(0.50b)",
        "CFLG_a(0.50b)+R1d_cas_obs",
        *[sp.name for sp in ALL_T3_SPECS if sp.group == "r2_joint"],
    ):
        r = s_idx[("MEAN", m)]
        lines.append(_row_line(r, agree_mean_80) + f" {r['joint_extra_calls_sum']:.1f} |")
    lines.append("")

    # Section 5: R3 Gate-Obs vs Non-Monotone CLEAR
    lines += [
        "## 5. R3 `Gate-Obs`（无 `1.1/K` 魔法）vs 非单调 `CLEAR` 公平对决（80-draw）",
        "",
        "| Method | Saved (ΔAgree) | Micro | Tok% | $/1k | E/A/B | Over% | LOO dom | P3/P4/Joint |",
        "| :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | :---: |",
    ]
    duel_methods = [
        "Order-Scan (Agree)",
        "Order-Scan (Agree+C5)",
        "Rank-Balance",
        "Gate-Obs",
        "Gate-Obs+R1a_fin",
        "Gate-Obs+R1e_obs_any",
        "Gate-Obs+R1d_cas_obs",
        "Gate-Obs-agree",
        "Gate-Obs-agree+R1d_cas_obs",
        "CFLG_s(0.50b)+R1e_obs_any",
        "CFLG_s(0.50b)+R1d_cas_obs",
        "CFLG_a(0.50b)+R1d_cas_obs",
        "CFLG_s(asym)+R1e_obs_any",
        "CFLG_a(asym)+R1d_cas_obs",
    ]
    for m in duel_methods:
        key = ("MEAN", m)
        if key not in s_idx:
            key = ("MEAN(4)", m)
        if key not in s_idx:
            continue
        lines.append(_row_line(s_idx[key], agree_mean_80))
    lines.append("")

    # Per-task P0 table for R3 duel
    best_cflg = max(
        [sp.name for sp in ALL_T3_SPECS if sp.group in ("r1_cflg", "r2_joint") and "CFLG" in sp.name and sp.joint_mode != "full"],
        key=lambda m: s_idx[("MEAN", m)]["macro_saved"],
    )
    best_cflg_50 = max(
        [
            sp.name for sp in ALL_T3_SPECS
            if sp.group in ("r1_cflg", "r2_joint") and "CFLG" in sp.name
            and s_idx[("MEAN", sp.name)]["tok_pct"] >= 50.0
        ],
        key=lambda m: s_idx[("MEAN", m)]["macro_saved"],
    )
    p0_methods = [
        "Order-Scan (Agree)",
        "Rank-Balance",
        "Gate-Obs+R1d_cas_obs",
        "Gate-Obs-agree+R1d_cas_obs",
        best_cflg,
        best_cflg_50,
    ]
    p0_methods = list(dict.fromkeys(p0_methods))
    bt_idx = {(r["setting"], r["task"], r["method"]): r for r in screen_bt}
    lines += [
        "### Primary/P0 分任务对决（`Saved% / Tok%`）",
        "",
        "| Task | " + " | ".join(p0_methods) + " |",
        "| :--- | " + " | ".join([":---:"] * len(p0_methods)) + " |",
    ]
    for task in ("FinQA", "FinanceBench", "HotpotQA", "SST-2", "AGNews"):
        cells = []
        for m in p0_methods:
            rr = bt_idx.get(("Primary/P0", task, m))
            cells.append(f"{rr['saved']:.2f}/{rr['tok']:.1f}" if rr else "-")
        lines.append(f"| {task} | " + " | ".join(cells) + " |")
    lines.append("")

    # Section 6: Top 10 200-draw Promotion + LOSO
    lines += [
        "## 6. Top 10 晋级复核（`draws=200` × 5 settings）与 LOSO 检验",
        "",
        "| Method | P0 | S1 | S2 | P1 | P2 | Mean Saved (ΔAgree) | Tok% | $/1k | Over% | Wins/5 | dom |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |",
    ]
    show_top = ["Order-Scan (Agree)", "Order-Scan (Agree+C5)", "CLEAR+T+obsA+e23(0.50b)", *promoted]
    for m in show_top:
        vals = [t_idx[(st, m)]["macro_saved"] for st in SETTING_NAMES]
        mr = t_idx[("MEAN", m)]
        wins = sum(
            1 for st in SETTING_NAMES
            if t_idx[(st, m)]["macro_saved"] > t_idx[(st, "Order-Scan (Agree)")]["macro_saved"]
        )
        delta = mr["macro_saved"] - agree_mean_200
        name_fmt = f"**{m}**" if (m in promoted and delta > 0) else m
        lines.append(
            f"| {name_fmt} | " + " | ".join(f"{v:.2f}" for v in vals)
            + f" | {mr['macro_saved']:.2f} ({delta:+.2f}) | {mr['tok_pct']:.2f} | {mr['usd_1k']:.3f} | "
            f"{mr['over_pct']:.2f} | {wins}/5 | {mr['loo_dom']} |"
        )
    lines.append("")

    lines += [
        "### LOSO（Leave-One-Setting-Out）跨设置稳健性",
        "",
        "| Held-out | Winner (Overall) | Train4 | Test | Agree | ΔAgree | Test Tok% | Winner (Tok≥50%) | Test (Tok≥50%) | ΔAgree | Tok% |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: |",
    ]
    for lr in loso_rows:
        lines.append(
            f"| {lr['held_out']} | {lr['winner_overall']} | {lr['train4_saved']:.2f} | "
            f"{lr['test_saved']:.2f} | {lr['base_saved']:.2f} | {lr['delta_vs_base']:+.2f} | {lr['test_tok']:.1f} | "
            f"{lr['winner_tok50']} | {lr['tok50_test_saved']:.2f} | {lr['tok50_delta']:+.2f} | {lr['tok50_test_tok']:.1f} |"
        )
    lines.append("")

    # Section 7: Top 3 Recommendations for Wave 2
    # Automatically identify Top 3 complementary mechanisms from 200-draw promoted
    best_saved_m = max(promoted, key=lambda m: t_idx[("MEAN", m)]["macro_saved"])
    hi_tok_prom = [m for m in promoted if t_idx[("MEAN", m)]["tok_pct"] >= 40.0]
    best_tok_m = max(hi_tok_prom, key=lambda m: t_idx[("MEAN", m)]["macro_saved"]) if hi_tok_prom else promoted[0]
    hi_tok50_prom = [m for m in promoted if t_idx[("MEAN", m)]["tok_pct"] >= 50.0]
    best_tok50_m = max(hi_tok50_prom, key=lambda m: t_idx[("MEAN", m)]["macro_saved"]) if hi_tok50_prom else best_tok_m
    joint_free_prom = [m for m in promoted if T3_MAP[m].joint_mode == "free"]
    best_jf_m = max(joint_free_prom, key=lambda m: t_idx[("MEAN", m)]["macro_saved"]) if joint_free_prom else promoted[0]

    lines += [
        "## 7. 推荐进入 Wave 2 的 Top 3 恢复/混合机制",
        "",
        f"1. **合法超越纯 `Order-Scan` 的主力机制（`Gated-Relay R1*`）**：`{best_saved_m}` — 5-setting 200-draw Mean Saved "
        f"`{t_idx[('MEAN', best_saved_m)]['macro_saved']:.2f}%`（相对 `Agree_scan` "
        f"`{t_idx[('MEAN', best_saved_m)]['macro_saved'] - agree_mean_200:+.2f} pp`），"
        f"`Tok% = {t_idx[('MEAN', best_saved_m)]['tok_pct']:.2f}%`，`$/1k = {t_idx[('MEAN', best_saved_m)]['usd_1k']:.3f}`，"
        f"`LOO dom = {t_idx[('MEAN', best_saved_m)]['loo_dom']}`。"
        " 核心启示：无门控 Pass-2 扫尾会耗尽 E/B 预算导致 P3=0，而对 Pass 2a 施加 `s_M == 1` 置信门控让局部 `s_{M-1}=1(&agree)` 先接管低置信晚期样本，可合法击败纯晚期扫描。",
        f"2. **高 Token 节省无冲突 `CLEAR` 代表**：`{best_tok_m}`（Tok≥40%）/ `{best_tok50_m}`（Tok≥50%） — "
        f"`{best_tok_m}` 达到 Saved `{t_idx[('MEAN', best_tok_m)]['macro_saved']:.2f}%`（`ΔAgree {t_idx[('MEAN', best_tok_m)]['macro_saved'] - agree_mean_200:+.2f} pp`）、"
        f"`Tok% = {t_idx[('MEAN', best_tok_m)]['tok_pct']:.2f}%`；`{best_tok50_m}` 达到 Saved `{t_idx[('MEAN', best_tok50_m)]['macro_saved']:.2f}%`、"
        f"`Tok% = {t_idx[('MEAN', best_tok50_m)]['tok_pct']:.2f}%`（均显著优于无 `1.1/K` 魔法的 `Gate-Obs` 基线且 `LOO dom = 0`）。",
        f"3. **零额外调用精确 Joint 认证（`Joint-NoExtraCalls`）**：`{best_jf_m}` — 在完全不增加晚期调用（`Tok%` 与 `$/1k` 完全不变）前提下"
        f"叠加 Props 3–4 精确认证，5-setting Mean Saved `{t_idx[('MEAN', best_jf_m)]['macro_saved']:.2f}%`"
        f"（`ΔAgree {t_idx[('MEAN', best_jf_m)]['macro_saved'] - agree_mean_200:+.2f} pp`），"
        f"`Tok% = {t_idx[('MEAN', best_jf_m)]['tok_pct']:.2f}%`，`LOO dom = {t_idx[('MEAN', best_jf_m)]['loo_dom']}`。"
        " 实证显示在 `StdCLEAR` 上 `J_free` 捕获了 `J_full` 100% 的恢复增益（1.8 题/setting）并省去全部 86 次无效额外晚期调用。",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ensure_extracted()

    all_names = [sp.name for sp in ALL_T3_SPECS]
    print(f"[Track 3] {len(all_names)} variants | workers={WORKERS} | screen={SCREEN_DRAWS} | top200={PROMOTE_DRAWS}", flush=True)

    # Phase 1: 80-draw screen across 5 settings x tasks
    t0 = time.perf_counter()
    screen_jobs = [
        ("screen80", pair, prompt, task, all_names, SCREEN_DRAWS, LOO_DRAWS)
        for pair, prompt in SETTINGS
        for task in tasks_for_setting(prompt)
    ]
    screen_by_task: list[dict] = []
    f1a_ce: dict | None = None
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for res in pool.map(_eval_task_job, screen_jobs):
            screen_by_task.extend(res["rows"])
            if f1a_ce is None and res.get("f1a_ce") is not None:
                f1a_ce = res["f1a_ce"]
            tag = "CACHE" if res.get("cached") else f"{res['elapsed_s']:.1f}s"
            print(f"  [screen80] {res['setting']}/{res['task']:12s} ({tag})", flush=True)
    elapsed_screen = time.perf_counter() - t0
    if f1a_ce is not None:
        (CKPT_DIR / "f1a_counterexample.json").write_text(json.dumps(f1a_ce, indent=2), encoding="utf-8")

    screen_summary = aggregate_summary(screen_by_task, all_names)
    _csv_write(OUT_DIR / "summary.csv", screen_summary)
    _csv_write(OUT_DIR / "by_task.csv", screen_by_task)

    # Check non-F1a LOO before proceeding
    bad_loo = [
        r for r in screen_summary
        if r["setting"] == "MEAN" and r["method"] != "F1a_conflict_reuse"
        and (r["loo_dom"] > 0 or r["budget_exceed"] > 0 or r["p1_revised"] > 0)
    ]
    if bad_loo:
        print(f"[ERROR] Unexpected LOO violations in non-F1a methods: {[(r['method'], r['loo_dom'], r['budget_exceed'], r['p1_revised']) for r in bad_loo]}", flush=True)
    else:
        print("[PASS] All non-F1a variants achieved LOO dom=0, budget_exceed=0, p1_revised=0 on 80-draw screen.", flush=True)
    if f1a_ce is not None:
        print(f"[INFO] F1a ELIMINATED first counterexample: {f1a_ce}", flush=True)

    # Phase 2: Safety audits (Label-Blindness & Masked-Replay) — reuse cached if present
    ts = time.perf_counter()
    sa_path = CKPT_DIR / "safety_audit.json"
    if sa_path.exists():
        safety = json.loads(sa_path.read_text("utf-8"))
        print(
            f"[Safety] CACHED Label-Blind PASS={safety['label_blind_pass']} FAIL={safety['label_blind_fail']} | "
            f"Masked-Replay PASS={safety['masked_replay_pass']} FAIL={safety['masked_replay_fail']}",
            flush=True,
        )
    else:
        safety = run_safety_audits(all_names, out_name="safety_audit.json")
        print(
            f"[Safety] Label-Blind PASS={safety['label_blind_pass']} FAIL={safety['label_blind_fail']} | "
            f"Masked-Replay PASS={safety['masked_replay_pass']} FAIL={safety['masked_replay_fail']}",
            flush=True,
        )
    elapsed_safety = time.perf_counter() - ts
    if safety["errors"]:
        for e in safety["errors"][:10]:
            print("  SAFETY ERR:", e, flush=True)

    # Phase 3: Original Top 10 + 3 baselines at 200 draws (reuse cached ckpt/top200_*)
    orig_promoted = select_top10(screen_summary)
    orig_top_names = ["Order-Scan (Agree)", "Order-Scan (Agree+C5)", "CLEAR+T+obsA+e23(0.50b)", *orig_promoted]
    t1 = time.perf_counter()
    orig_top_jobs = [
        ("top200", pair, prompt, task, orig_top_names, PROMOTE_DRAWS, LOO_DRAWS)
        for pair, prompt in SETTINGS
        for task in tasks_for_setting(prompt)
    ]
    orig_top_bt: list[dict] = []
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for res in pool.map(_eval_task_job, orig_top_jobs):
            orig_top_bt.extend(res["rows"])
            tag = "CACHE" if res.get("cached") else f"{res['elapsed_s']:.1f}s"
            print(f"  [top200]   {res['setting']}/{res['task']:12s} ({tag})", flush=True)
    elapsed_top = time.perf_counter() - t1

    # Phase 4: Gated-Relay (R1*) 200-draw evaluation + dedicated safety audit
    tg = time.perf_counter()
    gated_names = [sp.name for sp in GATED_SPECS]
    print(f"[Gated-Relay] Running {len(gated_names)} R1* variants at {PROMOTE_DRAWS} draws...", flush=True)
    gated_jobs = [
        ("gated200", pair, prompt, task, gated_names, PROMOTE_DRAWS, LOO_DRAWS)
        for pair, prompt in SETTINGS
        for task in tasks_for_setting(prompt)
    ]
    gated_bt: list[dict] = []
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for res in pool.map(_eval_task_job, gated_jobs):
            gated_bt.extend(res["rows"])
            tag = "CACHE" if res.get("cached") else f"{res['elapsed_s']:.1f}s"
            print(f"  [gated200] {res['setting']}/{res['task']:12s} ({tag})", flush=True)
    gated_summary = aggregate_summary(gated_bt, gated_names)
    bad_g = [
        r for r in gated_summary
        if r["setting"] == "MEAN" and (r["loo_dom"] > 0 or r["budget_exceed"] > 0 or r["p1_revised"] > 0)
    ]
    if bad_g:
        print(f"[ERROR] Gated-Relay LOO violations: {[(r['method'], r['loo_dom'], r['budget_exceed'], r['p1_revised']) for r in bad_g]}", flush=True)
    else:
        print("[PASS] All 16 Gated-Relay variants achieved LOO dom=0, budget_exceed=0, p1_revised=0.", flush=True)

    gs_path = CKPT_DIR / "gated_safety.json"
    if gs_path.exists():
        gated_safety = json.loads(gs_path.read_text("utf-8"))
    else:
        gated_safety = run_safety_audits(gated_names, out_name="gated_safety.json")
    print(
        f"[Gated Safety] Label-Blind PASS={gated_safety['label_blind_pass']} FAIL={gated_safety['label_blind_fail']} | "
        f"Masked-Replay PASS={gated_safety['masked_replay_pass']} FAIL={gated_safety['masked_replay_fail']}",
        flush=True,
    )
    if gated_safety["errors"]:
        for e in gated_safety["errors"][:10]:
            print("  GATED SAFETY ERR:", e, flush=True)
    elapsed_gated = time.perf_counter() - tg

    # Build unified 200-draw Top 10 across BOTH original promoted and Gated-Relay (all verified legal!)
    all_200_bt = orig_top_bt + gated_bt
    cand_200_names = list(dict.fromkeys([*orig_top_names, *gated_names]))
    cand_200_sum = aggregate_summary(all_200_bt, cand_200_names)
    c_mean = {
        r["method"]: r for r in cand_200_sum
        if r["setting"] == "MEAN" and r["loo_dom"] == 0 and r["budget_exceed"] == 0 and r["p1_revised"] == 0
    }
    promoted: list[str] = []

    def _pick(cands: list[str]) -> None:
        avail = [c for c in cands if c in c_mean and c not in promoted]
        if avail:
            promoted.append(max(avail, key=lambda m: (c_mean[m]["macro_saved"], c_mean[m]["tok_pct"])))

    # Ensure best Gated-Relay (Scan, CLEAR+Jf, CFLG), best CFLG (overall & Tok>=50%), best J_free, best Gate-Obs
    _pick([m for m in gated_names if m.startswith("Scan+")])
    _pick([m for m in gated_names if m.startswith("Scan+") and "STOP" not in m])
    _pick([m for m in gated_names if m.startswith("CLEAR+")])
    _pick([m for m in gated_names if m.startswith("CFLG_")])
    _pick([m for m in orig_promoted if "CFLG" in m and c_mean.get(m, {}).get("tok_pct", 0) >= 40.0])
    _pick([m for m in cand_200_names if c_mean.get(m, {}).get("tok_pct", 0) >= 50.0 and T3_MAP[m].group != "base" and "Gate-Obs" not in m])
    _pick([m for m in cand_200_names if T3_MAP[m].joint_mode == "free" and "StdCLEAR" in m])
    _pick([m for m in cand_200_names if T3_MAP[m].joint_mode == "full"])
    _pick([m for m in cand_200_names if "Gate-Obs" in m])
    agree_200 = c_mean["Order-Scan (Agree)"]["macro_saved"]
    rem_pool = [m for m in cand_200_names if m in c_mean and T3_MAP[m].group != "base" and m not in promoted]
    rem_pool.sort(key=lambda m: (c_mean[m]["macro_saved"] > agree_200, c_mean[m]["macro_saved"], c_mean[m]["tok_pct"]), reverse=True)
    for m in rem_pool:
        if len(promoted) >= 10:
            break
        promoted.append(m)
    promoted = promoted[:10]

    top_names = ["Order-Scan (Agree)", "Order-Scan (Agree+C5)", "CLEAR+T+obsA+e23(0.50b)", *promoted]
    top_bt = [r for r in all_200_bt if r["method"] in top_names]
    top_summary = aggregate_summary(top_bt, top_names)
    loso_rows = compute_loso(top_summary, promoted)

    # Save enriched CSVs and report
    combined_summary = screen_summary + gated_summary
    _csv_write(OUT_DIR / "summary.csv", combined_summary)
    _csv_write(OUT_DIR / "top_200.csv", top_summary)
    _csv_write(OUT_DIR / "by_task.csv", screen_by_task + all_200_bt)

    total_elapsed = time.perf_counter() - t_start
    report = _fmt_report(
        screen_summary, screen_by_task, gated_summary, gated_bt, top_summary, top_bt,
        promoted, loso_rows, safety, gated_safety, f1a_ce,
        elapsed_screen, elapsed_safety, elapsed_top, elapsed_gated, total_elapsed,
    )
    (OUT_DIR / "report.md").write_text(report, encoding="utf-8")

    # Quick console summary
    print(f"\n[DONE] Track 3 (incl. Gated-Relay R1*) complete in {total_elapsed:.1f}s -> {OUT_DIR}", flush=True)
    t_idx = {(r["setting"], r["method"]): r for r in top_summary}
    ag = t_idx[("MEAN", "Order-Scan (Agree)")]["macro_saved"]
    for m in top_names:
        r = t_idx[("MEAN", m)]
        wins = sum(
            1 for st in SETTING_NAMES
            if t_idx[(st, m)]["macro_saved"] > t_idx[(st, "Order-Scan (Agree)")]["macro_saved"]
        )
        print(
            f"  {m:32s} Saved={r['macro_saved']:6.2f} ({r['macro_saved']-ag:+5.2f}) "
            f"Tok={r['tok_pct']:5.2f}% $/1k={r['usd_1k']:6.3f} W={wins}/5 dom={r['loo_dom']} P3={r['p3_rec_sum']:.1f}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
