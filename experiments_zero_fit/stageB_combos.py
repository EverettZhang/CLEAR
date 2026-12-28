"""Stage B (Wave 2a): Orthogonal Combinations, W4_prop_slack, SymSkewGuard, LOSO/LOTO & Full Safety/LOO Audits.

Strict constraints:
- Creates/writes ONLY stageB_combos.py and code/results/formula_search/stageB/*.
- Never touches seed=2027 (Stage C blind seed).
- Never modifies any existing project source/data/script file.
- Uses workers=10 on 16-core / 13.8 GB host.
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
    _local_valid,
    compute_need,
    pair_ranks,
    run_clear,
    run_order_scan,
    scan_masked,
    verify_loo,
)
from formulas import ALL_SPECS, _agree_keys, logit, q_smoothed  # noqa: E402
from src.core import Batch, CAPS, Decision, Grid, budget, membership, scan  # noqa: E402
from src.recovery import Router, admits, agreement  # noqa: E402
from src.scoring import CLASSES, FIN, JOINT_TASKS, TASKS  # noqa: E402
from suites import audits  # noqa: E402
from test_safety import flip_unaudited_labels, hide_context, permute_context  # noqa: E402

OUT_DIR = RESULTS_DIR / "stageB"
CKPT_DIR = OUT_DIR / "ckpt"

SEED = 2026
DRAWS = 200
LOO_DRAWS = 10
WORKERS = 10
SETTING_NAMES = tuple(f"{p}/{pr}" for p, pr in SETTINGS)
SET3_NAMES = ("Primary/P0", "SwapS1/P0", "Primary/P1", "Primary/P2")


# ---------------------------------------------------------------------------
# Specification
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SBSpec:
    name: str
    group: str            # G0_Base, G1_ScanGR, G2_Zero, G3_Pro, G4_Eco
    kind: str             # "recovery", "scan", "clear"
    # Need / observability
    use_obsA_fin: bool = True
    use_obsAB_ag: bool = True
    filter_invalid: bool = True
    # Ranking
    order_kind: str = "agree"  # late_orig, late_obsA, agree, clear_orig, s5_signfix_lex, s1_logodds, s5_sM_clip
    alpha: float = 0.5
    eta: float = 1.0
    lam_pos: float = 0.8
    lam_neg: float = 0.2
    clip_neg_logit: bool = True
    margin_tie: bool = True
    band_mode: str = "none"    # "none", "s1"
    # Pass-1 Grid / Window
    grid_kind: str = "none"    # "none", "standard", "W1f", "W1h"
    tight: bool = True
    skew_guard_z: float | None = None  # None or 2.0
    # Cap1 / W4_prop_slack
    cap_global_mode: str = "0.50b"  # "0.50b", "0.75b", "b", "h075_b_050", "e085_t1"
    gamma_E: float | None = None    # None -> 1D cap_global; float -> W4_prop_slack
    c_slack: float = 0.0
    tP1: bool = False
    shared_res: bool = True
    # Recovery
    gr_passes: tuple[str, ...] = ()
    joint_mode: str = "none"        # "none", "free"
    requires_all_late: bool = False
    note: str = ""

    @property
    def uses_skew_guard(self) -> bool:
        return self.skew_guard_z is not None

    def need_sig(self) -> tuple:
        return (self.use_obsA_fin, self.use_obsAB_ag, self.filter_invalid)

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
            self.margin_tie,
            self.band_mode,
        )

    def grid_sig(self) -> tuple:
        return (self.grid_kind, self.skew_guard_z)

    def cap_sig(self) -> tuple:
        return (self.grid_sig(), self.cap_global_mode, self.gamma_E, self.c_slack, self.tP1)


def _build_specs() -> list[SBSpec]:
    gr_l1 = ("M1", "L1", "Mr")
    gr_ag_l1 = ("M1", "L1ag", "L1", "Mr")

    specs = [
        # --- Group 0: Baselines (7 configs) ---
        SBSpec(
            "Late(orig)", "G0_Base", "scan",
            use_obsA_fin=False, use_obsAB_ag=False, filter_invalid=False,
            order_kind="late_orig", margin_tie=False, clip_neg_logit=False,
        ),
        SBSpec(
            "Late(obsA)", "G0_Base", "scan",
            use_obsA_fin=True, use_obsAB_ag=False, filter_invalid=False,
            order_kind="late_obsA", margin_tie=False, clip_neg_logit=False,
        ),
        SBSpec(
            "Agree_scan", "G0_Base", "scan",
            use_obsA_fin=True, use_obsAB_ag=False, filter_invalid=False,
            order_kind="agree", margin_tie=False, clip_neg_logit=False,
        ),
        SBSpec(
            "CLEAR(orig)", "G0_Base", "clear",
            use_obsA_fin=False, use_obsAB_ag=False, filter_invalid=False,
            order_kind="clear_orig", margin_tie=False, clip_neg_logit=False,
            grid_kind="standard", tight=False, cap_global_mode="b",
        ),
        SBSpec(
            "CLEAR+T+obsA+e23(0.50b)", "G0_Base", "clear",
            use_obsA_fin=True, use_obsAB_ag=False, filter_invalid=False,
            order_kind="agree", margin_tie=False, clip_neg_logit=False,
            grid_kind="standard", tight=True, cap_global_mode="0.50b",
        ),
        SBSpec(
            "Rank-Balance", "G0_Base", "recovery",
            note="3-stage 4-set ref (uses 1.1/K)",
        ),
        SBSpec(
            "Balance scan", "G0_Base", "recovery",
            note="3-stage 4-set ref (uses 1.1/K)",
        ),

        # --- Group 1: Strong Pure Order-Scan & Gated-Relay Controls (5 configs) ---
        SBSpec(
            "Scan_S5zero", "G1_ScanGR", "scan",
            order_kind="s5_signfix_lex", clip_neg_logit=False,
        ),
        SBSpec(
            "Scan_S5clip", "G1_ScanGR", "scan",
            order_kind="s1_logodds", eta=1.0, lam_pos=0.8, lam_neg=0.2, clip_neg_logit=True,
        ),
        SBSpec(
            "Scan_S5zero_GR", "G1_ScanGR", "scan",
            order_kind="s5_signfix_lex", clip_neg_logit=False, gr_passes=gr_l1,
        ),
        SBSpec(
            "Scan_S5clip_GR", "G1_ScanGR", "scan",
            order_kind="s1_logodds", eta=1.0, lam_pos=0.8, lam_neg=0.2, clip_neg_logit=True,
            gr_passes=gr_l1,
        ),
        SBSpec(
            "Scan_S5clip_GRag", "G1_ScanGR", "scan",
            order_kind="s1_logodds", eta=1.0, lam_pos=0.8, lam_neg=0.2, clip_neg_logit=True,
            gr_passes=gr_ag_l1,
        ),

        # --- Group 2: Zero-Param Theoretical Flagship CLEAR-Zero (4 configs) ---
        SBSpec(
            "CLEAR_Zero_Std", "G2_Zero", "clear",
            order_kind="s5_signfix_lex", clip_neg_logit=False,
            grid_kind="standard", tight=True, cap_global_mode="0.50b",
            gr_passes=gr_l1, joint_mode="free",
        ),
        SBSpec(
            "CLEAR_Zero_W4g1", "G2_Zero", "clear",
            order_kind="s5_signfix_lex", clip_neg_logit=False,
            grid_kind="W1f", tight=True, cap_global_mode="0.50b",
            gamma_E=1.0, c_slack=0.0, tP1=False,
            gr_passes=gr_l1, joint_mode="free",
        ),
        SBSpec(
            "CLEAR_Zero_W4g1_tP1", "G2_Zero", "clear",
            order_kind="s5_signfix_lex", clip_neg_logit=False,
            grid_kind="W1f", tight=True, cap_global_mode="0.50b",
            gamma_E=1.0, c_slack=0.0, tP1=True,
            gr_passes=gr_l1, joint_mode="free",
        ),
        SBSpec(
            "CLEAR_Zero_W4g1_s1", "G2_Zero", "clear",
            order_kind="s5_signfix_lex", clip_neg_logit=False,
            grid_kind="W1f", tight=True, cap_global_mode="b",
            gamma_E=1.0, c_slack=1.0, tP1=False,
            gr_passes=gr_l1, joint_mode="free",
        ),

        # --- Group 3: High-Accuracy Flagship CLEAR-Pro (12 configs) ---
        SBSpec(
            "Pro_Std_0.5b", "G3_Pro", "clear",
            order_kind="s1_logodds", eta=1.0, lam_pos=0.8, lam_neg=0.2, clip_neg_logit=True,
            grid_kind="standard", tight=True, cap_global_mode="0.50b",
            gr_passes=gr_l1, joint_mode="free",
        ),
        SBSpec(
            "Pro_W1f_g0.5_s0", "G3_Pro", "clear",
            order_kind="s1_logodds", eta=1.0, lam_pos=0.8, lam_neg=0.2, clip_neg_logit=True,
            grid_kind="W1f", tight=True, cap_global_mode="0.50b",
            gamma_E=0.5, c_slack=0.0, tP1=False,
            gr_passes=gr_l1, joint_mode="free",
        ),
        SBSpec(
            "Pro_W1f_g0.75_s0", "G3_Pro", "clear",
            order_kind="s1_logodds", eta=1.0, lam_pos=0.8, lam_neg=0.2, clip_neg_logit=True,
            grid_kind="W1f", tight=True, cap_global_mode="0.50b",
            gamma_E=0.75, c_slack=0.0, tP1=True,
            gr_passes=gr_l1, joint_mode="free",
        ),
        SBSpec(
            "Pro_W1f_g1.0_s0", "G3_Pro", "clear",
            order_kind="s1_logodds", eta=1.0, lam_pos=0.8, lam_neg=0.2, clip_neg_logit=True,
            grid_kind="W1f", tight=True, cap_global_mode="0.50b",
            gamma_E=1.0, c_slack=0.0, tP1=True,
            gr_passes=gr_l1, joint_mode="free",
        ),
        SBSpec(
            "Pro_W1f_g1.0_s0.5_b", "G3_Pro", "clear",
            order_kind="s1_logodds", eta=1.0, lam_pos=0.8, lam_neg=0.2, clip_neg_logit=True,
            grid_kind="W1f", tight=True, cap_global_mode="b",
            gamma_E=1.0, c_slack=0.5, tP1=False,
            gr_passes=gr_l1, joint_mode="free",
        ),
        SBSpec(
            "Pro_W1f_g1.0_s1.0_b", "G3_Pro", "clear",
            order_kind="s1_logodds", eta=1.0, lam_pos=0.8, lam_neg=0.2, clip_neg_logit=True,
            grid_kind="W1f", tight=True, cap_global_mode="b",
            gamma_E=1.0, c_slack=1.0, tP1=False,
            gr_passes=gr_l1, joint_mode="free",
        ),
        SBSpec(
            "Pro_W1f_g0.75_s0.5_b", "G3_Pro", "clear",
            order_kind="s1_logodds", eta=1.0, lam_pos=0.8, lam_neg=0.2, clip_neg_logit=True,
            grid_kind="W1f", tight=True, cap_global_mode="b",
            gamma_E=0.75, c_slack=0.5, tP1=False,
            gr_passes=gr_l1, joint_mode="free",
        ),
        SBSpec(
            "Pro_W1h_g1.0_s0_b", "G3_Pro", "clear",
            order_kind="s1_logodds", eta=1.0, lam_pos=0.8, lam_neg=0.2, clip_neg_logit=True,
            grid_kind="W1h", tight=True, cap_global_mode="b",
            gamma_E=1.0, c_slack=0.0, tP1=False,
            gr_passes=gr_l1, joint_mode="free",
        ),
        SBSpec(
            "Pro_W1h_g1.0_s0.5_b", "G3_Pro", "clear",
            order_kind="s1_logodds", eta=1.0, lam_pos=0.8, lam_neg=0.2, clip_neg_logit=True,
            grid_kind="W1h", tight=True, cap_global_mode="b",
            gamma_E=1.0, c_slack=0.5, tP1=False,
            gr_passes=gr_l1, joint_mode="free",
        ),
        SBSpec(
            "Pro_W1h_g1.0_s1.0_b", "G3_Pro", "clear",
            order_kind="s1_logodds", eta=1.0, lam_pos=0.8, lam_neg=0.2, clip_neg_logit=True,
            grid_kind="W1h", tight=True, cap_global_mode="b",
            gamma_E=1.0, c_slack=1.0, tP1=False,
            gr_passes=gr_l1, joint_mode="free",
        ),
        SBSpec(
            "Pro_sM_W1f_g0.5_s0", "G3_Pro", "clear",
            order_kind="s5_sM_clip", eta=2.0, lam_pos=0.8, lam_neg=0.2, clip_neg_logit=True,
            grid_kind="W1f", tight=True, cap_global_mode="0.50b",
            gamma_E=0.5, c_slack=0.0, tP1=False,
            gr_passes=gr_l1, joint_mode="free",
        ),
        SBSpec(
            "Pro_sM_W1h_g1.0_s1.0_b", "G3_Pro", "clear",
            order_kind="s5_sM_clip", eta=2.0, lam_pos=0.8, lam_neg=0.2, clip_neg_logit=True,
            grid_kind="W1h", tight=True, cap_global_mode="b",
            gamma_E=1.0, c_slack=1.0, tP1=False,
            gr_passes=gr_l1, joint_mode="free",
        ),

        # --- Group 4: High-Savings Pareto Flagship CLEAR-Eco (8 configs) ---
        SBSpec(
            "Eco_W1h_fullb", "G4_Eco", "clear",
            order_kind="s1_logodds", eta=1.0, lam_pos=0.8, lam_neg=0.2, clip_neg_logit=True,
            grid_kind="W1h", tight=True, cap_global_mode="b",
            gr_passes=gr_l1, joint_mode="free",
        ),
        SBSpec(
            "Eco_W1h_0.75b", "G4_Eco", "clear",
            order_kind="s1_logodds", eta=1.0, lam_pos=0.8, lam_neg=0.2, clip_neg_logit=True,
            grid_kind="W1h", tight=True, cap_global_mode="h075_b_050",
            gr_passes=gr_l1, joint_mode="free",
        ),
        SBSpec(
            "Eco_W1f_e0.85_t1", "G4_Eco", "clear",
            order_kind="s1_logodds", eta=1.0, lam_pos=0.8, lam_neg=0.2, clip_neg_logit=True,
            grid_kind="W1f", tight=True, cap_global_mode="e085_t1",
            gr_passes=gr_l1, joint_mode="free",
        ),
        SBSpec(
            "Eco_W1f_skew_W4g1s1", "G4_Eco", "clear",
            order_kind="s1_logodds", eta=1.0, lam_pos=0.8, lam_neg=0.2, clip_neg_logit=True,
            grid_kind="W1f", tight=True, skew_guard_z=2.0, cap_global_mode="b",
            gamma_E=1.0, c_slack=1.0, tP1=False,
            gr_passes=gr_l1, joint_mode="free",
        ),
        SBSpec(
            "Eco_W1f_skew_fullb", "G4_Eco", "clear",
            order_kind="s1_logodds", eta=1.0, lam_pos=0.8, lam_neg=0.2, clip_neg_logit=True,
            grid_kind="W1f", tight=True, skew_guard_z=2.0, cap_global_mode="b",
            gr_passes=gr_l1, joint_mode="free",
        ),
        SBSpec(
            "Eco_W1h_skew_fullb", "G4_Eco", "clear",
            order_kind="s1_logodds", eta=1.0, lam_pos=0.8, lam_neg=0.2, clip_neg_logit=True,
            grid_kind="W1h", tight=True, skew_guard_z=2.0, cap_global_mode="b",
            gr_passes=gr_l1, joint_mode="free",
        ),
        SBSpec(
            "Eco_W1f_skew_0.75b", "G4_Eco", "clear",
            order_kind="s1_logodds", eta=1.0, lam_pos=0.8, lam_neg=0.2, clip_neg_logit=True,
            grid_kind="W1f", tight=True, skew_guard_z=2.0, cap_global_mode="0.75b",
            gamma_E=1.0, c_slack=1.0, tP1=False,
            gr_passes=gr_l1, joint_mode="free",
        ),
        SBSpec(
            "Eco_W1f_skew_band_fullb", "G4_Eco", "clear",
            order_kind="s1_logodds", eta=1.0, lam_pos=0.8, lam_neg=0.2, clip_neg_logit=True,
            band_mode="s1",
            grid_kind="W1f", tight=True, skew_guard_z=2.0, cap_global_mode="b",
            gr_passes=gr_l1, joint_mode="free",
        ),
    ]
    assert len(specs) == 36, f"Expected 36 specs, got {len(specs)}"
    assert len({s.name for s in specs}) == 36, "Duplicate spec names"
    return specs


ALL_SB_SPECS: list[SBSpec] = _build_specs()
SB_MAP: dict[str, SBSpec] = {s.name: s for s in ALL_SB_SPECS}


# ---------------------------------------------------------------------------
# Observable helpers: SymSkewGuard, AGNews obsAB, W1f / W1h grids, W4_prop_slack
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


def _agnews_obs_ab_bool(x: Batch, j: int) -> np.ndarray:
    oa, ob = _obs_ab_ag(x, j)
    return (oa > 0) | (ob > 0)


def sym_skew_guard(x: Batch, z: float = 2.0) -> tuple[np.ndarray, list[str]]:
    """Unlabeled permutation-symmetric binomial skew guard (zero labels, zero 1.1/K magic).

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
    if not hasattr(grid, "table"):
        return -1
    tbl = grid.table
    keys = grid.keys
    bad = 0
    for i in range(tbl.shape[1]):
        nz = np.unique(tbl[:, i])
        nz = nz[nz > 0]
        if len(nz) > 1 and len(np.unique(keys[i, nz])) > 1:
            bad += 1
    return bad


class StageBLocalGrid(Grid):
    """Exact parity with track2_window.ConflictFreeLocalGrid for W1f, plus W1h_pure_agree and SymSkewGuard."""

    def __init__(self, ctx: BatchContext, grid_kind: str, skew_guard_z: float | None = None):
        x = self.x = ctx.x
        self.keys = x.equivalence("sound")
        self.tables = None
        tie = ctx.tie
        self.grid_kind = grid_kind
        self.skew_guard_z = skew_guard_z
        if grid_kind not in ("W1f", "W1h"):
            raise ValueError(f"Unknown local grid_kind: {grid_kind}")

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
            elig1 = _base_elig(1)
            if grid_kind == "W1h":
                elig1 &= local_agree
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
            tok_saved = (actions > 0).astype(np.float64) @ tok_in0
            order = np.lexsort((-tok_saved, -(actions == 1).sum(1), -(actions > 0).sum(1)))
        else:
            actions = exits[0].astype(np.int8)
            order = np.argsort(-(actions > 0).sum(1), kind="stable")

        self.table = actions[order].astype(np.int8)
        assert (self.table[-1] == 0).all(), f"{grid_kind}/{x.task}: last policy must be all-zero review"
        self.t = np.arange(len(order))
        self.u = np.full(len(order), np.inf)
        self.tracks = len(order)
        self.structural_conflicts = _structural_conflict_count(self)
        assert self.structural_conflicts == 0, f"{grid_kind}/{x.task}: conflict={self.structural_conflicts}"

    def actions(self, k, rows, x=None):
        return self.table[k, rows]


def _cap_global_vec(b: np.ndarray, mode: str) -> np.ndarray:
    b = np.asarray(b, dtype=np.int64)
    if mode == "0.50b":
        return b // 2
    if mode == "0.75b":
        return np.floor(0.75 * b.astype(np.float64) + 1e-12).astype(np.int64)
    if mode == "b":
        return b.copy()
    if mode == "h075_b_050":
        return np.array(
            [int(math.floor(0.75 * float(b[0]) + 1e-12)), int(b[1]), int(b[2] // 2)],
            dtype=np.int64,
        )
    if mode == "e085_t1":
        return np.array(
            [int(math.floor(0.85 * float(b[0]) + 1e-12)), int(b[1]), int(b[2])],
            dtype=np.int64,
        )
    raise ValueError(f"Unknown cap_global_mode: {mode}")


def compute_cap1_sb(x: Batch, b: np.ndarray, spec: SBSpec, grid: Grid | None) -> np.ndarray:
    """Compute 1D cap_global or 2D W4_prop_slack cap1_mat (K, R), strictly audit- and label-independent."""
    cap_g = _cap_global_vec(b, spec.cap_global_mode)
    if spec.gamma_E is None:
        return cap_g
    if grid is None or not hasattr(grid, "table"):
        raise ValueError(f"{spec.name}: W4_prop_slack requires local Grid with .table")
    b_f = np.asarray(b, dtype=np.float64)
    p_k = (grid.table > 0).mean(axis=1)  # unlabeled batch coverage fraction in [0, 1]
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
# Ranking keys (exact parity with track1_ranking.py + formulas.py)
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


def compute_sb_rank_keys(ctx: BatchContext, spec: SBSpec) -> tuple[list[np.ndarray], list[np.ndarray]]:
    x = ctx.x
    N, M = x.N, x.M
    tie = ctx.tie
    zeros = np.zeros(N, dtype=np.float64)
    top_neg = -np.ones(N, dtype=np.float64)
    obs_a = x.loss[:, M, 1].astype(np.float64) if (spec.use_obsA_fin and x.task in FIN) else zeros
    ok = spec.order_kind

    if ok == "late_orig":
        return [-x.s[:, -1], tie], [top_neg, tie]
    if ok == "late_obsA":
        return [obs_a, -x.s[:, -1], tie], [zeros, top_neg, tie]
    if ok == "agree":
        return _agree_keys(x, obs_a, tie)
    if ok == "clear_orig":
        val = np.round(x.s[:, -1] + 0.05 * x.e, 12)
        return [-val, tie], [-(1.05 * np.ones(N)), tie]

    band = -(x.s[:, M - 2] == 1.0).astype(np.float64) if spec.band_mode == "s1" else None

    if ok == "s5_signfix_lex":
        q = q_smoothed(x.s, spec.alpha)
        real = [obs_a, -x.s[:, -1]]
        best = [zeros, top_neg]
        if band is not None:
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
        if band is not None:
            real = [band, *real]
            best = [band, *best]
        if spec.margin_tie:
            real.append(-ctx.margin[:, -1])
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
        if band is not None:
            real = [band, *real]
            best = [band, *best]
        if spec.margin_tie:
            real.append(-ctx.margin[:, -1])
            best.append(top_neg)
        real.append(tie)
        best.append(tie)
        return real, best

    raise ValueError(f"Unknown order_kind: {ok}")


# ---------------------------------------------------------------------------
# Gated-Relay local stage setup & engine (supports 1D cap1 AND 2D W4_prop_slack cap1_mat + J_free)
# ---------------------------------------------------------------------------

def _local_stage_setup_strict(ctx: BatchContext, q_local: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = ctx.x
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
        order = np.lexsort((ctx.tie, -ctx.margin[:, j], -x.s[:, 1 - j], -x.s[:, j], local_agree, prio_ok))
    else:
        order = np.lexsort((ctx.tie, -ctx.margin[:, j], -x.s[:, j], prio_ok))
    rank = np.argsort(order)
    return rank, need, elig


def _build_gr_passes_sb(
    ctx: BatchContext,
    pass_codes: tuple[str, ...],
    late_rank: np.ndarray,
    late_best_rank: np.ndarray,
    late_need: np.ndarray,
    late_best_need: np.ndarray,
    late_valid_mask: np.ndarray,
    local_cache: dict[str, Any],
) -> list[dict[str, Any]]:
    x = ctx.x
    M = x.M
    vm = np.array([str(p).strip() != "" for p in x.pred[:, M - 1]], dtype=bool)
    oa_m = (x.loss[:, M, 1] == 0) if x.task in FIN else np.ones(x.N, dtype=bool)
    ab_m = ~_agnews_obs_ab_bool(x, M - 1)
    if "l1_strict" not in local_cache:
        local_cache["l1_strict"] = _local_stage_setup_strict(ctx, M - 1)
    l1_r, l1_n, l1_e = local_cache["l1_strict"]
    eq = x.equivalence("sound") if M == 3 else None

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
        elif code == "L1ag":
            el = l1_e & (eq[:, 1] == eq[:, 2]) if M == 3 else l1_e
            passes.append({
                "code": code, "q": M - 1, "is_late": False,
                "rank": l1_r, "best_rank": l1_r,
                "need": l1_n, "best_need": l1_n, "elig": el,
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


def run_gated_relay_sb(
    x: Batch,
    S: np.ndarray,
    b: np.ndarray,
    passes: list[dict[str, Any]],
    *,
    grid: Grid | None = None,
    cap1: np.ndarray | None = None,
    tight: bool = True,
    shared_res: bool = True,
    maxima: np.ndarray | None = None,
    joint_tables: np.ndarray | None = None,
    joint_mode: str = "none",
    counts: np.ndarray | None = None,
) -> Decision:
    """Exact Gated-Relay + optional J_free supporting both 1D cap1 and 2D W4_prop_slack cap1_mat."""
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
        if is_2d:
            F = np.flatnonzero((C <= cap1_arr).all(axis=1))
            if len(F) == 0:
                raise ValueError(f"{x.task}: empty feasible Pass-1 set (2D cap1_mat)")
            slack = cap1_arr[F] - C[F]
        else:
            F = np.flatnonzero((C <= cap1_arr).all(axis=1))
            if len(F) == 0:
                raise ValueError(f"{x.task}: empty feasible Pass-1 set (1D cap1)")
            slack = cap1_arr - C[F]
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
    elif joint_mode != "none" and joint_mode != "free":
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


def verify_loo_gr_sb(
    x: Batch,
    S: np.ndarray,
    b: np.ndarray,
    dec: Decision,
    passes: list[dict[str, Any]],
    *,
    grid: Grid | None = None,
    cap1: np.ndarray | None = None,
    shared_res: bool = True,
    counts: np.ndarray | None = None,
    task_label: str | None = None,
    draw_idx: int | None = None,
) -> dict:
    """Independent vectorized augmented-audit LOO verifier supporting 1D cap1 and 2D cap1_mat + GR."""
    audit = membership(x.N, S)
    assert not (dec.action[S] != 0).any(), "Admitted an audited item"
    assert dec.called[S].all(), "Skipped calling late model on audited item"
    assert not ((dec.action == x.M) & ~dec.called).any(), "Assigned late action without calling"
    p1_revised = int(((dec.p1 != 0) & (dec.action != dec.p1)).any()) if dec.p1 is not None else 0

    I = np.flatnonzero(~audit)
    V = np.column_stack((np.broadcast_to(S, (len(I), len(S))), I))
    b = np.asarray(b, dtype=np.int64)
    row = np.arange(len(I))

    if grid is None:
        a = np.zeros(V.shape, dtype=np.int8)
        balance = np.broadcast_to(b, (len(I), len(b))).copy()
    else:
        cap1_arr = np.asarray(cap1, dtype=np.int64)
        C_S = grid.counts(S) if counts is None else counts
        if cap1_arr.ndim == 2:
            F = np.flatnonzero((C_S <= cap1_arr).all(axis=1))
            actions_I = grid.actions(F[:, None], I)
            fits = (C_S[F, None] + x.loss[I, actions_I] <= cap1_arr[F, None]).all(axis=2)
            assert fits.any(axis=0).all(), "No feasible Pass-1 policy in augmented audit (2D)"
            k_star = F[fits.argmax(axis=0)]
            a = grid.actions(k_star[:, None], V)
            balance = (
                b - x.loss[V, a].sum(axis=1)
                if shared_res
                else np.broadcast_to(np.maximum(0, b - cap1_arr[k_star]), (len(I), len(b))).copy()
            )
        else:
            F = np.flatnonzero((C_S <= cap1_arr).all(axis=1))
            actions_I = grid.actions(F[:, None], I)
            fits = (C_S[F, None] + x.loss[I, actions_I] <= cap1_arr).all(axis=2)
            assert fits.any(axis=0).all(), "No feasible Pass-1 policy in augmented audit (1D)"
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
# Unified cached runner
# ---------------------------------------------------------------------------

class SBRunner:
    def __init__(self, ctx: BatchContext, spec: SBSpec, b_ref: np.ndarray, cache: dict[str, Any] | None = None):
        self.ctx = ctx
        self.x = ctx.x
        self.spec = spec
        self.b_ref = np.asarray(b_ref, dtype=np.int64)
        self.cache = {} if cache is None else cache
        self.skip_reason: str | None = None

        if spec.kind == "recovery":
            if self.x.M != 3:
                self.skip_reason = "3-stage only"
                return
            self.router = Router(self.x, spec.name)
            return

        nk = ("need", spec.need_sig())
        if nk not in self.cache:
            self.cache[nk] = compute_need(
                self.x,
                self.x.M,
                use_obsA_fin=spec.use_obsA_fin,
                use_obsAB_ag=spec.use_obsAB_ag,
                filter_invalid=spec.filter_invalid,
            )
        self.need, self.best_need, self.valid_mask = self.cache[nk]

        rk = ("rank", spec.rank_sig())
        if rk not in self.cache:
            real_k, best_k = compute_sb_rank_keys(ctx, spec)
            self.cache[rk] = pair_ranks(real_k, best_k)
        self.rank, self.best_rank = self.cache[rk]

        self.grid: Grid | None = None
        self.joint_tables: np.ndarray | None = None
        self.maxima: np.ndarray | None = None
        self.cap1: np.ndarray | None = None

        if spec.kind == "clear":
            gk = ("grid", spec.grid_sig())
            if gk not in self.cache:
                if spec.grid_kind == "standard":
                    self.cache[gk] = Grid(self.x)
                else:
                    self.cache[gk] = StageBLocalGrid(ctx, spec.grid_kind, spec.skew_guard_z)
            self.grid = self.cache[gk]

            ck = ("cap1", spec.cap_sig(), tuple(self.b_ref.tolist()))
            if ck not in self.cache:
                self.cache[ck] = compute_cap1_sb(self.x, self.b_ref, spec, self.grid)
            self.cap1 = self.cache[ck]

            if (spec.tight or spec.joint_mode != "none") and self.x.task in JOINT_TASKS:
                jk = ("joint_shared",)
                if jk not in self.cache:
                    # joint_tables depends ONLY on x, independent of grid structure!
                    jt = self.grid.joint_tables()
                    self.cache[jk] = (jt, jt.max(axis=0))
                self.joint_tables, self.maxima = self.cache[jk]

        self.gr_passes_cfg = None
        if spec.gr_passes:
            local_cache = self.cache.setdefault("_local_setup", {})
            self.gr_passes_cfg = _build_gr_passes_sb(
                ctx,
                spec.gr_passes,
                self.rank,
                self.best_rank,
                self.need,
                self.best_need,
                self.valid_mask,
                local_cache,
            )

    def run(self, S: np.ndarray, b: np.ndarray, counts: np.ndarray | None = None) -> Decision:
        if self.skip_reason is not None:
            raise RuntimeError(f"{self.spec.name} skipped: {self.skip_reason}")
        if self.spec.kind == "recovery":
            return self.router.run(S, b)
        if self.gr_passes_cfg is not None:
            return run_gated_relay_sb(
                self.x,
                S,
                b,
                self.gr_passes_cfg,
                grid=self.grid,
                cap1=self.cap1,
                tight=self.spec.tight,
                shared_res=self.spec.shared_res,
                maxima=self.maxima,
                joint_tables=self.joint_tables,
                joint_mode=self.spec.joint_mode,
                counts=counts,
            )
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
        return run_clear(
            self.x,
            S,
            b,
            self.grid,
            self.cap1,
            self.rank,
            self.need,
            best_rank=self.best_rank,
            best_need=self.best_need,
            requires_all_late=self.spec.requires_all_late,
            valid_mask=self.valid_mask,
            tight=self.spec.tight,
            shared_res=self.spec.shared_res,
            maxima=self.maxima,
            joint_tables=self.joint_tables,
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
        if self.gr_passes_cfg is not None:
            v = verify_loo_gr_sb(
                self.x,
                S,
                b,
                dec,
                self.gr_passes_cfg,
                grid=self.grid,
                cap1=self.cap1,
                shared_res=self.spec.shared_res,
                counts=counts,
                task_label=self.x.task,
                draw_idx=draw_idx,
            )
            if v.get("first_example") is not None:
                v["first_example"]["setting"] = f"{self.ctx.pair}/{self.ctx.prompt}"
            return v
        v = verify_loo(
            self.x,
            S,
            b,
            dec,
            grid=self.grid,
            cap1=self.cap1,
            rank=self.rank,
            need=self.need,
            valid_mask=self.valid_mask,
            shared_res=self.spec.shared_res,
            counts=counts,
            task_label=self.x.task,
            draw_idx=draw_idx,
        )
        if v.get("first_example") is not None:
            v["first_example"]["setting"] = f"{self.ctx.pair}/{self.ctx.prompt}"
        return v


# ---------------------------------------------------------------------------
# Parallel task evaluation worker
# ---------------------------------------------------------------------------

def _load_ctx(pair: str, prompt: str, task: str) -> BatchContext:
    batches, _, costs = load_setting(CLEAN_CACHE, pair, prompt)
    x = batches[task]
    st = load_sample_stats(EXTRACTED_DIR, task, pair, prompt, ids=x.ids)
    return make_context(x, pair, prompt, st, costs[task])


def _eval_task_job(args: tuple) -> dict:
    ckpt_str, pair, prompt, task, draws, loo_draws = args
    ckpt_path = Path(ckpt_str)
    spec_names = [s.name for s in ALL_SB_SPECS]
    if ckpt_path.exists():
        data = json.loads(ckpt_path.read_text("utf-8"))
        if (
            data.get("draws") == draws
            and data.get("loo_draws") == loo_draws
            and data.get("spec_names") == spec_names
        ):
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

    # Check empty prediction counts on late stage for transparency
    late_empty_n = int(np.sum([str(p).strip() == "" for p in x.pred[:, -1]]))
    skew_keep, skew_triggered = sym_skew_guard(x, z=2.0)

    shared_cache: dict[str, Any] = {}
    runners: list[SBRunner] = []
    for sp in ALL_SB_SPECS:
        r = SBRunner(ctx, sp, b, shared_cache)
        if r.skip_reason is None:
            runners.append(r)

    audit_list = list(audits(x.N, n, "C", draws))
    # Precompute grid counts per unique grid_sig once per draw!
    grid_sigs = {r.spec.grid_sig(): r.grid for r in runners if r.spec.kind == "clear"}
    C_by_grid: dict[tuple, list[np.ndarray]] = {
        gs: [g.counts(S) for S in audit_list] for gs, g in grid_sigs.items()
    }

    rows = []
    loo_errors: list[str] = []
    for r in runners:
        sp = r.spec
        ts = time.perf_counter()
        saved = np.empty(draws)
        calls = np.empty(draws)
        tok = np.empty(draws)
        usd = np.empty(draws)
        E = np.empty(draws)
        A = np.empty(draws)
        B = np.empty(draws)
        over = np.empty(draws)
        p1_saved = np.empty(draws)
        p1_s1 = np.empty(draws)
        p1_s2 = np.empty(draws)
        p1_conf = np.empty(draws)
        p2_rec = np.empty(draws)
        p3_rec = np.empty(draws)
        j_rec = np.empty(draws)
        dom = loo_total = budget_exceed = p1_revised = 0
        c_list = C_by_grid[sp.grid_sig()] if sp.kind == "clear" else None

        for draw, S in enumerate(audit_list):
            use_C = c_list[draw] if c_list is not None else None
            dec = r.run(S, b, counts=use_C)
            act = dec.action
            risk = x.loss[np.arange(x.N), act].sum(axis=0) / float(x.N - n)
            saved[draw] = 100.0 * (act > 0).mean()
            calls[draw] = 100.0 * dec.called.mean()
            tok[draw] = 100.0 * float(main_tok[~dec.called].sum()) / tok_total
            usd[draw] = float(usd_item[dec.called].sum()) / float(x.N)
            E[draw] = 100.0 * risk[0]
            A[draw] = 100.0 * risk[1]
            B[draw] = 100.0 * risk[2]
            over[draw] = 100.0 * float((risk > caps + 1e-12).any())
            if dec.p1 is not None:
                p1_saved[draw] = 100.0 * (dec.p1 > 0).mean()
                p1_s1[draw] = 100.0 * (dec.p1 == 1).mean()
                p1_s2[draw] = 100.0 * (dec.p1 == 2).mean()
            else:
                p1_saved[draw] = 0.0
                p1_s1[draw] = 0.0
                p1_s2[draw] = 0.0
            p1_conf[draw] = 100.0 * float(dec.info.get("conflicts", 0)) / float(x.N - n)
            p2_rec[draw] = float(dec.info.get("p2_rec", 0))
            p3_rec[draw] = float(dec.info.get("p3_rec", 0))
            j_rec[draw] = float(dec.info.get("joint_rec", 0))

            if draw < loo_draws:
                v = r.verify(S, b, dec, counts=use_C, draw_idx=draw)
                dom += v["dom"]
                loo_total += v["total"]
                budget_exceed += v["budget_exceed"]
                p1_revised += v["p1_revised"]
                if (v["dom"] or v["budget_exceed"] or v["p1_revised"]) and len(loo_errors) < 10:
                    loo_errors.append(f"{pair}/{prompt}/{task}/{sp.name}/d{draw}: {v}")

        ms_per_draw = 1000.0 * (time.perf_counter() - ts) / float(draws)
        rows.append({
            "setting": f"{pair}/{prompt}",
            "task": task,
            "N": x.N,
            "n": n,
            "M": x.M,
            "method": sp.name,
            "group": sp.group,
            "uses_skew_guard": bool(sp.uses_skew_guard),
            "requires_all_late": bool(sp.requires_all_late),
            "ranking": sp.order_kind + ("+band" if sp.band_mode != "none" else ""),
            "grid_kind": sp.grid_kind,
            "cap_mode": (
                f"W4(gE={sp.gamma_E},s={sp.c_slack},{sp.cap_global_mode}{',tP1' if sp.tP1 else ''})"
                if sp.gamma_E is not None
                else sp.cap_global_mode
            ),
            "draws": draws,
            "saved": float(saved.mean()),
            "calls": float(calls.mean()),
            "tok": float(tok.mean()),
            "usd_1k": float(usd.mean()),
            "E": float(E.mean()),
            "A": float(A.mean()),
            "B": float(B.mean()),
            "over": float(over.mean()),
            "p1_saved": float(p1_saved.mean()),
            "p1_s1": float(p1_s1.mean()),
            "p1_s2": float(p1_s2.mean()),
            "p1_conf": float(p1_conf.mean()),
            "p2_rec": float(p2_rec.mean()),
            "p3_rec": float(p3_rec.mean()),
            "joint_rec": float(j_rec.mean()),
            "loo_draws": loo_draws,
            "loo_dom": int(dom),
            "loo_total": int(loo_total),
            "budget_exceed": int(budget_exceed),
            "p1_revised": int(p1_revised),
            "ms_per_draw": float(ms_per_draw),
        })

    # Skew guard diagnostics
    skew_info = {
        "setting": f"{pair}/{prompt}",
        "task": task,
        "M": x.M,
        "N": x.N,
        "late_empty_n": late_empty_n,
        "triggered": skew_triggered,
        "excluded_n": int((~skew_keep).sum()),
        "excluded_pct": round(100.0 * float((~skew_keep).mean()), 2),
    }
    if task in CLASSES:
        p0 = 1.0 / float(len(CLASSES[task]))
        thr = p0 + 2.0 * math.sqrt(p0 * (1.0 - p0) / float(x.N))
        skew_info["threshold"] = round(thr, 4)
        skew_info["class_rates"] = {
            c: [round(float((x.pred[:, j] == c).mean()), 4) for j in range(x.M - 1)]
            for c in CLASSES[task]
        }

    out = {
        "label": f"{pair}/{prompt}/{task}",
        "draws": draws,
        "loo_draws": loo_draws,
        "spec_names": spec_names,
        "elapsed_s": time.perf_counter() - t0,
        "rows": rows,
        "loo_errors": loo_errors,
        "skew_info": skew_info,
        "from_ckpt": False,
    }
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# Mandatory Safety Audits (ALL new configs, 0 tolerance)
# ---------------------------------------------------------------------------

def run_safety_audits(all_rows: list[dict], skew_infos: list[dict]) -> dict[str, Any]:
    t0 = time.perf_counter()
    new_specs = [sp for sp in ALL_SB_SPECS if sp.kind != "recovery"]

    contexts: dict[tuple[str, str], BatchContext] = {}
    for pair in ("Primary", "SwapS2"):
        batches, _, costs = load_setting(CLEAN_CACHE, pair, "P0")
        for task, x in batches.items():
            st = load_sample_stats(EXTRACTED_DIR, task, pair, "P0", ids=x.ids)
            contexts[(f"{pair}/P0", task)] = make_context(x, pair, "P0", st, costs[task])

    # 1. LOO summary from 200-draw run (10 draws/task x 5 settings)
    loo_dom_total = int(sum(r["loo_dom"] for r in all_rows))
    loo_checks_total = int(sum(r["loo_total"] for r in all_rows))
    budget_exc_total = int(sum(r["budget_exceed"] for r in all_rows))
    p1_rev_total = int(sum(r["p1_revised"] for r in all_rows))
    per_method_loo = {}
    for sp in ALL_SB_SPECS:
        grp = [r for r in all_rows if r["method"] == sp.name]
        per_method_loo[sp.name] = {
            "loo_dom": int(sum(r["loo_dom"] for r in grp)),
            "loo_total": int(sum(r["loo_total"] for r in grp)),
            "budget_exceed": int(sum(r["budget_exceed"] for r in grp)),
            "p1_revised": int(sum(r["p1_revised"] for r in grp)),
        }

    # 2. Label-Blindness Audit (Primary/P0 & SwapS2/P0, all 5 tasks)
    lb_pass = lb_fail = 0
    lb_errors: list[str] = []
    for (setting, task), ctx in contexts.items():
        n = TASKS[task][1]
        S = np.random.default_rng(SEED).permutation(ctx.x.N)[:n]
        b = budget(n)
        audit = membership(ctx.x.N, S)
        flipped = flip_unaudited_labels(ctx, audit)
        cache_a: dict[str, Any] = {}
        cache_b: dict[str, Any] = {}
        for sp in new_specs:
            try:
                ra = SBRunner(ctx, sp, b, cache_a)
                rb = SBRunner(flipped, sp, b, cache_b)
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
                    lb_errors.append(f"LB FAIL {setting}/{task}/{sp.name}")
            except Exception as exc:
                lb_fail += 1
                lb_errors.append(f"LB EXC {setting}/{task}/{sp.name}: {exc}")

    # 3. Masked-Replay Honesty Audit (Primary/P0 all 5 tasks + SwapS2/P0 FinQA/AGNews)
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
    mr_errors: list[str] = []
    for key in mr_keys:
        ctx = contexts[key]
        n = TASKS[key[1]][1]
        S = np.random.default_rng(SEED).permutation(ctx.x.N)[:n]
        b = budget(n)
        audit = membership(ctx.x.N, S)
        ctx_audit = hide_context(ctx, audit, audit)
        cache_full: dict[str, Any] = {}
        cache_plan: dict[str, Any] = {}
        for sp in new_specs:
            if sp.requires_all_late:
                continue
            try:
                rf = SBRunner(ctx, sp, b, cache_full)
                full = rf.run(S, b)
                rp = SBRunner(ctx_audit, sp, b, cache_plan)
                plan = rp.run(S, b).called
                ctx_blind = hide_context(ctx, audit, plan)
                rb = SBRunner(ctx_blind, sp, b)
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
                    mr_errors.append(
                        f"MR FAIL {key}/{sp.name}: "
                        f"plan_diff={int((plan != full.called).sum())}, act_diff={int((blind.action != full.action).sum())}"
                    )
            except Exception as exc:
                mr_fail += 1
                mr_errors.append(f"MR EXC {key}/{sp.name}: {exc}\n{traceback.format_exc(limit=2)}")

    # 4. Permutation-Invariance Audit (Primary/P0 FinQA/AGNews + SwapS2/P0 FinQA)
    perm_keys = [("Primary/P0", "FinQA"), ("Primary/P0", "AGNews"), ("SwapS2/P0", "FinQA")]
    perm_pass = perm_fail = 0
    perm_errors: list[str] = []
    perm_details: list[dict] = []
    rng = np.random.default_rng(12345)
    for key in perm_keys:
        ctx = contexts[key]
        n = TASKS[key[1]][1]
        b = budget(n)
        perm = rng.permutation(ctx.x.N)
        inv = np.argsort(perm)
        pctx = permute_context(ctx, perm)

        # (a) Ranking scores: S5zero, S5clip, S5_sM_clip
        for rname, rsp in (
            ("S5zero", SB_MAP["Scan_S5zero"]),
            ("S5clip", SB_MAP["Scan_S5clip"]),
            ("S5_sM_clip", SB_MAP["Pro_sM_W1f_g0.5_s0"]),
            ("S5clip_band", SB_MAP["Eco_W1f_skew_band_fullb"]),
        ):
            ka = compute_sb_rank_keys(ctx, rsp)[0]
            kb = compute_sb_rank_keys(pctx, rsp)[0]
            diffs = [float(np.max(np.abs(a - b_arr[inv]))) for a, b_arr in zip(ka, kb, strict=True)]
            mx = max(diffs)
            ok = mx < 1e-10
            perm_pass += int(ok)
            perm_fail += int(not ok)
            perm_details.append({"key": f"{key[0]}/{key[1]}", "target": f"rank:{rname}", "max_diff": mx, "ok": ok})
            if not ok:
                perm_errors.append(f"Perm FAIL {key}/rank:{rname}: max_diff={mx:.3e}")

        # (b) SymSkewGuard(z=2.0)
        ka_m, trig_a = sym_skew_guard(ctx.x, z=2.0)
        kb_m, trig_b = sym_skew_guard(pctx.x, z=2.0)
        diff_sk = float(np.max(np.abs(ka_m.astype(float) - kb_m[inv].astype(float))))
        ok_sk = (diff_sk < 1e-10) and (trig_a == trig_b)
        perm_pass += int(ok_sk)
        perm_fail += int(not ok_sk)
        perm_details.append({"key": f"{key[0]}/{key[1]}", "target": "SymSkewGuard(z=2)", "max_diff": diff_sk, "ok": ok_sk})
        if not ok_sk:
            perm_errors.append(f"Perm FAIL {key}/SymSkewGuard: diff={diff_sk}, trig={trig_a} vs {trig_b}")

        # (c) W4_prop_slack cap1_mat & p_k & grid table invariance
        for cname in ("Pro_W1f_g1.0_s1.0_b", "Pro_W1h_g1.0_s1.0_b", "Eco_W1f_skew_W4g1s1", "CLEAR_Zero_W4g1_tP1"):
            csp = SB_MAP[cname]
            ga = StageBLocalGrid(ctx, csp.grid_kind, csp.skew_guard_z)
            gb = StageBLocalGrid(pctx, csp.grid_kind, csp.skew_guard_z)
            ca = compute_cap1_sb(ctx.x, b, csp, ga).astype(np.float64)
            cb = compute_cap1_sb(pctx.x, b, csp, gb).astype(np.float64)
            same_shape = (ca.shape == cb.shape)
            diff_cap = float(np.max(np.abs(ca - cb))) if same_shape else float("inf")
            # Also check exact action matrix match up to permutation
            diff_tbl = float(np.max(np.abs(ga.table.astype(float) - gb.table[:, inv].astype(float)))) if ga.table.shape == gb.table.shape else float("inf")
            ok_w4 = same_shape and diff_cap < 1e-10 and diff_tbl < 1e-10
            perm_pass += int(ok_w4)
            perm_fail += int(not ok_w4)
            perm_details.append({
                "key": f"{key[0]}/{key[1]}",
                "target": f"W4:{cname}",
                "max_diff_cap": diff_cap,
                "max_diff_tbl": diff_tbl,
                "ok": ok_w4,
            })
            if not ok_w4:
                perm_errors.append(f"Perm FAIL {key}/W4:{cname}: cap_diff={diff_cap}, tbl_diff={diff_tbl}")

    # 5. Stage 0 alignment check (G0 baselines vs stage0_summary.csv)
    s0_path = RESULTS_DIR / "stage0_summary.csv"
    s0_align = {"checked": 0, "flagged": []}
    if s0_path.exists():
        with s0_path.open("r", encoding="utf-8") as f:
            s0_rows = [r for r in csv.DictReader(f) if r["cache"] == "crc_fixed"]
        s0_map = {(r["setting"], r["method"]): (float(r["macro_saved"]), float(r["micro_saved"]), float(r["tok_pct"])) for r in s0_rows}
        for pair, prompt in SETTINGS:
            st = f"{pair}/{prompt}"
            for m in ("Late(orig)", "Late(obsA)", "Agree_scan", "CLEAR(orig)", "CLEAR+T+obsA+e23(0.50b)", "Rank-Balance", "Balance scan"):
                if (st, m) not in s0_map:
                    continue
                grp = [r for r in all_rows if r["setting"] == st and r["method"] == m]
                if not grp:
                    continue
                w = np.array([r["N"] for r in grp], dtype=np.float64)
                sv = np.array([r["saved"] for r in grp], dtype=np.float64)
                mac = float(sv.mean())
                mic = float(np.average(sv, weights=w))
                tk = float(np.mean([r["tok"] for r in grp]))
                rmac, rmic, rtk = s0_map[(st, m)]
                s0_align["checked"] += 1
                if abs(mac - rmac) > 1e-6 or abs(mic - rmic) > 1e-6 or abs(tk - rtk) > 1e-6:
                    s0_align["flagged"].append({
                        "setting": st, "method": m,
                        "got": [round(mac, 6), round(mic, 6), round(tk, 6)],
                        "ref": [round(rmac, 6), round(rmic, 6), round(rtk, 6)],
                    })

    # 6. Check if any late empty predictions exist on crc_fixed
    late_empty_total = int(sum(s["late_empty_n"] for s in skew_infos))

    return {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "loo": {
            "total_checks": loo_checks_total,
            "dom": loo_dom_total,
            "budget_exceed": budget_exc_total,
            "p1_revised": p1_rev_total,
            "per_method": per_method_loo,
            "pass": (loo_dom_total == 0 and budget_exc_total == 0 and p1_rev_total == 0),
        },
        "label_blindness": {
            "pass_count": lb_pass,
            "fail_count": lb_fail,
            "errors": lb_errors[:30],
            "pass": lb_fail == 0,
        },
        "masked_replay": {
            "pass_count": mr_pass,
            "fail_count": mr_fail,
            "errors": mr_errors[:30],
            "pass": mr_fail == 0,
        },
        "permutation_invariance": {
            "pass_count": perm_pass,
            "fail_count": perm_fail,
            "details": perm_details,
            "errors": perm_errors[:30],
            "pass": perm_fail == 0,
        },
        "stage0_alignment": s0_align,
        "late_empty_predictions_total": late_empty_total,
        "skew_guard_diagnostics": skew_infos,
        "all_passed": (
            loo_dom_total == 0
            and budget_exc_total == 0
            and p1_rev_total == 0
            and lb_fail == 0
            and mr_fail == 0
            and perm_fail == 0
            and len(s0_align["flagged"]) == 0
        ),
    }


# ---------------------------------------------------------------------------
# Aggregation, Pareto, LOSO, LOTO & Drop-AGNews Analysis
# ---------------------------------------------------------------------------

def _aggregate(by_task: list[dict]) -> tuple[list[dict], list[dict]]:
    by_setting: list[dict] = []
    for pair, prompt in SETTINGS:
        st = f"{pair}/{prompt}"
        for sp in ALL_SB_SPECS:
            grp = [r for r in by_task if r["setting"] == st and r["method"] == sp.name]
            if not grp:
                continue
            w = np.array([r["N"] for r in grp], dtype=np.float64)
            sv = np.array([r["saved"] for r in grp], dtype=np.float64)
            r0 = grp[0]
            by_setting.append({
                "setting": st,
                "method": sp.name,
                "group": sp.group,
                "uses_skew_guard": sp.uses_skew_guard,
                "tasks": len(grp),
                "macro_saved": float(sv.mean()),
                "micro_saved": float(np.average(sv, weights=w)),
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
                "p1_conf": float(np.mean([r["p1_conf"] for r in grp])),
                "p2_rec": float(np.sum([r["p2_rec"] for r in grp])),
                "p3_rec": float(np.sum([r["p3_rec"] for r in grp])),
                "joint_rec": float(np.sum([r["joint_rec"] for r in grp])),
                "loo_dom": int(sum(r["loo_dom"] for r in grp)),
                "loo_total": int(sum(r["loo_total"] for r in grp)),
                "budget_exceed": int(sum(r["budget_exceed"] for r in grp)),
                "p1_revised": int(sum(r["p1_revised"] for r in grp)),
                "ranking": r0["ranking"],
                "grid_kind": r0["grid_kind"],
                "cap_mode": r0["cap_mode"],
            })

    sm = {(r["setting"], r["method"]): r for r in by_setting}
    agr_map = {r["setting"]: r for r in by_setting if r["method"] == "Agree_scan"}
    e23_map = {r["setting"]: r for r in by_setting if r["method"] == "CLEAR+T+obsA+e23(0.50b)"}
    rb_map = {r["setting"]: r for r in by_setting if r["method"] == "Rank-Balance"}

    summary: list[dict] = []
    for sp in ALL_SB_SPECS:
        grp = [sm[(st, sp.name)] for st in SETTING_NAMES if (st, sp.name) in sm]
        if not grp:
            continue
        p0 = sm.get(("Primary/P0", sp.name))
        s1 = sm.get(("SwapS1/P0", sp.name))
        s2 = sm.get(("SwapS2/P0", sp.name))
        p1 = sm.get(("Primary/P1", sp.name))
        p2 = sm.get(("Primary/P2", sp.name))
        grp4 = [sm[(st, sp.name)] for st in SET3_NAMES if (st, sp.name) in sm]

        # Drop-AGNews metrics (task-balanced mean across {FinQA, FinanceBench, HotpotQA, SST-2})
        drop_tasks = ("FinQA", "FinanceBench", "HotpotQA", "SST-2")
        def _drop_ag_mean(settings_subset: tuple[str, ...], mname: str) -> float:
            vals = []
            for t in drop_tasks:
                tr = [r["saved"] for r in by_task if r["method"] == mname and r["task"] == t and r["setting"] in settings_subset]
                if tr:
                    vals.append(float(np.mean(tr)))
            return float(np.mean(vals)) if vals else float("nan")

        drop_ag_5 = _drop_ag_mean(SETTING_NAMES, sp.name) if len(grp) == 5 else float("nan")
        drop_ag_4 = _drop_ag_mean(SET3_NAMES, sp.name)
        drop_ag_4_e23 = _drop_ag_mean(SET3_NAMES, "CLEAR+T+obsA+e23(0.50b)")
        drop_ag_4_rb = _drop_ag_mean(SET3_NAMES, "Rank-Balance")
        drop_ag_5_e23 = _drop_ag_mean(SETTING_NAMES, "CLEAR+T+obsA+e23(0.50b)")
        drop_ag_5_agr = _drop_ag_mean(SETTING_NAMES, "Agree_scan")

        # Note: mean_saved uses available settings (5 for all except Rank-Balance/Balance scan which are 4-set refs)
        mean_saved = float(np.mean([r["macro_saved"] for r in grp]))
        mean_micro = float(np.mean([r["micro_saved"] for r in grp]))
        d_agr = float(np.mean([r["macro_saved"] - agr_map[r["setting"]]["macro_saved"] for r in grp]))
        d_e23 = float(np.mean([r["macro_saved"] - e23_map[r["setting"]]["macro_saved"] for r in grp]))
        d_rb_4 = float(np.mean([r["macro_saved"] - rb_map[r["setting"]]["macro_saved"] for r in grp4])) if len(grp4) == 4 else float("nan")
        wins_agr = int(sum(1 for r in grp if r["macro_saved"] > agr_map[r["setting"]]["macro_saved"] + 1e-9))
        wins_e23 = int(sum(1 for r in grp if r["macro_saved"] > e23_map[r["setting"]]["macro_saved"] + 1e-9))

        summary.append({
            "method": sp.name,
            "group": sp.group,
            "uses_skew_guard": sp.uses_skew_guard,
            "requires_all_late": sp.requires_all_late,
            "settings": len(grp),
            "ranking": grp[0]["ranking"],
            "grid_kind": grp[0]["grid_kind"],
            "cap_mode": grp[0]["cap_mode"],
            "mean_saved": mean_saved,
            "mean_micro": mean_micro,
            "mean4_saved": float(np.mean([r["macro_saved"] for r in grp4])),
            "mean4_tok": float(np.mean([r["tok_pct"] for r in grp4])),
            "mean4_usd": float(np.mean([r["usd_1k"] for r in grp4])),
            "P0": p0["macro_saved"] if p0 else float("nan"),
            "S1": s1["macro_saved"] if s1 else float("nan"),
            "S2": s2["macro_saved"] if s2 else float("nan"),
            "P1": p1["macro_saved"] if p1 else float("nan"),
            "P2": p2["macro_saved"] if p2 else float("nan"),
            "tok_pct": float(np.mean([r["tok_pct"] for r in grp])),
            "P0_tok": p0["tok_pct"] if p0 else float("nan"),
            "P0_usd": p0["usd_1k"] if p0 else float("nan"),
            "mean_usd": float(np.mean([r["usd_1k"] for r in grp])),
            "over_pct": float(np.mean([r["over_pct"] for r in grp])),
            "p1_conf": float(np.mean([r["p1_conf"] for r in grp])),
            "p1_saved": float(np.mean([r["p1_saved"] for r in grp])),
            "p1_s1": float(np.mean([r["p1_s1"] for r in grp])),
            "p1_s2": float(np.mean([r["p1_s2"] for r in grp])),
            "p2_rec": float(np.mean([r["p2_rec"] for r in grp])),
            "p3_rec": float(np.mean([r["p3_rec"] for r in grp])),
            "joint_rec": float(np.mean([r["joint_rec"] for r in grp])),
            "d_agr": d_agr,
            "d_e23": d_e23,
            "d_rb_4set": d_rb_4,
            "wins_agr": wins_agr,
            "wins_e23": wins_e23,
            "drop_ag_5set": drop_ag_5,
            "d_drop_ag_5_vs_e23": drop_ag_5 - drop_ag_5_e23 if len(grp) == 5 else float("nan"),
            "d_drop_ag_5_vs_agr": drop_ag_5 - drop_ag_5_agr if len(grp) == 5 else float("nan"),
            "drop_ag_4set": drop_ag_4,
            "d_drop_ag_4_vs_e23": drop_ag_4 - drop_ag_4_e23,
            "d_drop_ag_4_vs_rb": drop_ag_4 - drop_ag_4_rb,
            "loo_dom": int(sum(r["loo_dom"] for r in grp)),
            "loo_total": int(sum(r["loo_total"] for r in grp)),
            "budget_exceed": int(sum(r["budget_exceed"] for r in grp)),
            "p1_revised": int(sum(r["p1_revised"] for r in grp)),
        })
    return by_setting, summary


def _pareto_flags(rows: list[dict], x_key: str, y_key: str) -> set[str]:
    front = set()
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
            front.add(r["method"])
    return front


def compute_pareto(summary: list[dict]) -> list[dict]:
    s5 = [r for r in summary if r["settings"] == 5]
    s5_ca = [r for r in s5 if not r["uses_skew_guard"]]
    f_ca = _pareto_flags(s5_ca, "tok_pct", "mean_saved")
    f_full = _pareto_flags(s5, "tok_pct", "mean_saved")
    f_p0_ca = _pareto_flags(s5_ca, "P0_tok", "P0")
    f_p0_full = _pareto_flags(s5, "P0_tok", "P0")
    f_4set = _pareto_flags(summary, "mean4_tok", "mean4_saved")
    f_4set_ca = _pareto_flags([r for r in summary if not r["uses_skew_guard"]], "mean4_tok", "mean4_saved")

    out = []
    for r in summary:
        if (
            r["method"] in f_ca
            or r["method"] in f_full
            or r["method"] in f_p0_ca
            or r["method"] in f_p0_full
            or r["method"] in f_4set
            or r["method"] in f_4set_ca
            or r["method"] in ("Agree_scan", "CLEAR+T+obsA+e23(0.50b)", "Rank-Balance", "Balance scan")
        ):
            out.append({
                "method": r["method"],
                "group": r["group"],
                "uses_skew_guard": r["uses_skew_guard"],
                "settings": r["settings"],
                "mean_saved": r["mean_saved"],
                "tok_pct": r["tok_pct"],
                "P0": r["P0"],
                "P0_tok": r["P0_tok"],
                "P0_usd": r["P0_usd"],
                "S2": r["S2"],
                "mean4_saved": r["mean4_saved"],
                "mean4_tok": r["mean4_tok"],
                "d_agr": r["d_agr"],
                "d_e23": r["d_e23"],
                "d_rb_4set": r["d_rb_4set"],
                "p1_saved": r["p1_saved"],
                "p1_conf": r["p1_conf"],
                "over_pct": r["over_pct"],
                "on_pareto_5s_ca": r["method"] in f_ca,
                "on_pareto_5s_full": r["method"] in f_full,
                "on_pareto_P0_ca": r["method"] in f_p0_ca,
                "on_pareto_P0_full": r["method"] in f_p0_full,
                "on_pareto_4s_ca": r["method"] in f_4set_ca,
                "on_pareto_4s_incl_rb": r["method"] in f_4set,
            })
    out.sort(key=lambda r: (-r["mean4_saved"], -r["mean4_tok"]))
    return out


def compute_loso(by_setting: list[dict]) -> list[dict]:
    """5-fold LOSO across 2 pools x 4 tiers."""
    agr_map = {r["setting"]: r["macro_saved"] for r in by_setting if r["method"] == "Agree_scan"}
    e23_map = {r["setting"]: r["macro_saved"] for r in by_setting if r["method"] == "CLEAR+T+obsA+e23(0.50b)"}
    all_5set = sorted({r["method"] for r in by_setting if sum(1 for q in by_setting if q["method"] == r["method"]) == 5})

    pools = {
        "class_agnostic_only": [m for m in all_5set if not SB_MAP[m].uses_skew_guard],
        "full_pool": all_5set,
    }
    tiers = ("max_saved_all", "clear_max_saved", "clear_balanced_tok40", "clear_eco_tok55")
    lookup = {(r["setting"], r["method"]): r for r in by_setting}
    rows = []
    for pool_name, pool_methods in pools.items():
        for tier in tiers:
            for held in SETTING_NAMES:
                train_sets = [s for s in SETTING_NAMES if s != held]
                eligible = []
                for m in pool_methods:
                    tr = [lookup[(s, m)] for s in train_sets]
                    tr_saved = float(np.mean([r["macro_saved"] for r in tr]))
                    tr_tok = float(np.mean([r["tok_pct"] for r in tr]))
                    tr_p1 = float(np.mean([r["p1_saved"] for r in tr]))
                    if tier == "clear_max_saved" and not (tr_p1 > 0.0 and tr_tok >= 28.0):
                        continue
                    if tier == "clear_balanced_tok40" and not (tr_tok >= 40.0):
                        continue
                    if tier == "clear_eco_tok55" and not (tr_tok >= 55.0):
                        continue
                    eligible.append((m, tr_saved, tr_tok, tr_p1))
                if not eligible:
                    rows.append({
                        "pool": pool_name, "tier": tier, "held_out": held,
                        "chosen": "NONE", "uses_skew_guard": False,
                        "train4_saved": float("nan"), "train4_tok": float("nan"),
                        "blind_saved": float("nan"), "blind_tok": float("nan"),
                        "blind_usd_1k": float("nan"), "d_vs_agree": float("nan"),
                        "d_vs_e23": float("nan"), "pool_elig_n": 0,
                    })
                    continue
                eligible.sort(key=lambda t: (-t[1], -t[2], t[0]))
                m_best, tr_sv, tr_tk, _ = eligible[0]
                te = lookup[(held, m_best)]
                rows.append({
                    "pool": pool_name,
                    "tier": tier,
                    "held_out": held,
                    "chosen": m_best,
                    "uses_skew_guard": SB_MAP[m_best].uses_skew_guard,
                    "train4_saved": tr_sv,
                    "train4_tok": tr_tk,
                    "blind_saved": te["macro_saved"],
                    "blind_tok": te["tok_pct"],
                    "blind_usd_1k": te["usd_1k"],
                    "d_vs_agree": te["macro_saved"] - agr_map[held],
                    "d_vs_e23": te["macro_saved"] - e23_map[held],
                    "pool_elig_n": len(eligible),
                })
    return rows


def compute_loto(by_task: list[dict]) -> list[dict]:
    """5-fold LOTO across 2 pools x 4 tiers + explicit drop-AGNews metric."""
    all_5set = sorted({
        r["method"] for r in by_task
        if len({q["setting"] for q in by_task if q["method"] == r["method"]}) == 5
    })
    pools = {
        "class_agnostic_only": [m for m in all_5set if not SB_MAP[m].uses_skew_guard],
        "full_pool": all_5set,
    }
    tiers = ("max_saved_all", "clear_max_saved", "clear_balanced_tok40", "clear_eco_tok55")

    # Precompute per-(method, task) mean across available settings (FinanceBench has 4, others 5)
    mt_stats: dict[tuple[str, str], dict[str, float]] = {}
    for m in (*all_5set, "Rank-Balance", "Balance scan"):
        for t in TASKS:
            grp = [r for r in by_task if r["method"] == m and r["task"] == t]
            if grp:
                mt_stats[(m, t)] = {
                    "saved": float(np.mean([r["saved"] for r in grp])),
                    "tok": float(np.mean([r["tok"] for r in grp])),
                    "usd_1k": float(np.mean([r["usd_1k"] for r in grp])),
                    "p1_saved": float(np.mean([r["p1_saved"] for r in grp])),
                }

    rows = []
    for pool_name, pool_methods in pools.items():
        for tier in tiers:
            for held_t in TASKS:
                train_tasks = [t for t in TASKS if t != held_t]
                eligible = []
                for m in pool_methods:
                    tr_sv = float(np.mean([mt_stats[(m, t)]["saved"] for t in train_tasks]))
                    tr_tk = float(np.mean([mt_stats[(m, t)]["tok"] for t in train_tasks]))
                    tr_p1 = float(np.mean([mt_stats[(m, t)]["p1_saved"] for t in train_tasks]))
                    if tier == "clear_max_saved" and not (tr_p1 > 0.0 and tr_tk >= 28.0):
                        continue
                    if tier == "clear_balanced_tok40" and not (tr_tk >= 40.0):
                        continue
                    if tier == "clear_eco_tok55" and not (tr_tk >= 55.0):
                        continue
                    eligible.append((m, tr_sv, tr_tk, tr_p1))
                if not eligible:
                    rows.append({
                        "pool": pool_name, "tier": tier, "held_out_task": held_t,
                        "chosen": "NONE", "uses_skew_guard": False,
                        "train4_saved": float("nan"), "train4_tok": float("nan"),
                        "blind_saved": float("nan"), "blind_tok": float("nan"),
                        "blind_usd_1k": float("nan"),
                        "d_vs_agree": float("nan"), "d_vs_e23": float("nan"),
                        "d_vs_rb_4set": float("nan"), "pool_elig_n": 0,
                    })
                    continue
                eligible.sort(key=lambda t: (-t[1], -t[2], t[0]))
                m_best, tr_sv, tr_tk, _ = eligible[0]
                te = mt_stats[(m_best, held_t)]
                agr_t = mt_stats[("Agree_scan", held_t)]["saved"]
                e23_t = mt_stats[("CLEAR+T+obsA+e23(0.50b)", held_t)]["saved"]
                # Apples-to-apples 4-set (excl SwapS2) delta vs Rank-Balance on held_t
                m_4s = [r["saved"] for r in by_task if r["method"] == m_best and r["task"] == held_t and r["setting"] in SET3_NAMES]
                rb_4s = [r["saved"] for r in by_task if r["method"] == "Rank-Balance" and r["task"] == held_t and r["setting"] in SET3_NAMES]
                d_rb = float(np.mean(m_4s) - np.mean(rb_4s)) if (m_4s and rb_4s) else float("nan")

                rows.append({
                    "pool": pool_name,
                    "tier": tier,
                    "held_out_task": held_t,
                    "chosen": m_best,
                    "uses_skew_guard": SB_MAP[m_best].uses_skew_guard,
                    "train4_saved": tr_sv,
                    "train4_tok": tr_tk,
                    "blind_saved": te["saved"],
                    "blind_tok": te["tok"],
                    "blind_usd_1k": te["usd_1k"],
                    "d_vs_agree": te["saved"] - agr_t,
                    "d_vs_e23": te["saved"] - e23_t,
                    "d_vs_rb_4set": d_rb,
                    "pool_elig_n": len(eligible),
                })
    return rows


# ---------------------------------------------------------------------------
# CSV & Report writers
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


def _fmt(v: float, nd: int = 2, signed: bool = False) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "—"
    fmt = f"{{:{'+' if signed else ''}.{nd}f}}"
    return fmt.format(v)


def _write_report(
    *,
    total_elapsed: float,
    summary: list[dict],
    by_task: list[dict],
    pareto: list[dict],
    loso: list[dict],
    loto: list[dict],
    safety: dict[str, Any],
) -> None:
    lines = [
        "# Stage B（Wave 2a）报告：正交组合、`W4_prop_slack`、`SymSkewGuard` 与 LOSO/LOTO 交叉验证",
        "",
        f"- 配置：`seed={SEED}`, `draws={DRAWS} × 5 settings`（36 配方；`Rank-Balance`/`Balance scan` 为 3 阶段 4-set 参照），独立 LOO `10 draws/task`，`workers={WORKERS}`，未触碰 `seed=2027`。",
        f"- 总耗时：**{total_elapsed:.1f}s**（安全审计 {safety['elapsed_s']:.1f}s）；全部 36 配方 `requires_all_late=False`、统一 `M=2/3`、零任务名魔数。",
        f"- 备注：干净缓存 `crc_fixed` 晚阶段空预测总数 `late_empty_predictions_total={safety['late_empty_predictions_total']}`；`Rank-Balance` / `Balance scan` 跳过 `SwapS2`，其 `Mean`/`ΔAgr`/`Δe23` 均为 4-set 均值。",
        "",
        "## 1. 安全、LOO 与 Stage 0 对齐审计汇总",
        "",
        f"- **Stage 0 对齐检查**：{safety['stage0_alignment']['checked']} 项，偏差项数 **`{len(safety['stage0_alignment']['flagged'])}`**",
        f"- **独立增广审计 LOO（10 draws/task × 5 settings）**：总检查 **`{safety['loo']['total_checks']:,}`** 次，`dom={safety['loo']['dom']}`，`budget_exceed={safety['loo']['budget_exceed']}`，`p1_revised={safety['loo']['p1_revised']}` — **{'PASS' if safety['loo']['pass'] else 'FAIL'}**",
        f"- **标签盲测（`Primary/P0` & `SwapS2/P0` 全 5 任务）**：`PASS={safety['label_blindness']['pass_count']}` / `FAIL={safety['label_blindness']['fail_count']}` — **{'PASS' if safety['label_blindness']['pass'] else 'FAIL'}**",
        f"- **Masked-Replay 诚实性（`Primary/P0` 全 5 + `SwapS2/P0` FinQA/AGNews，同步清空晚阶段 A4 统计）**：`PASS={safety['masked_replay']['pass_count']}` / `FAIL={safety['masked_replay']['fail_count']}` — **{'PASS' if safety['masked_replay']['pass'] else 'FAIL'}**",
        f"- **排列不变性（`W4_prop_slack`、`SymSkewGuard`、`S5clip`、`S5zero`、`S5_sM_clip`、`band`）**：`PASS={safety['permutation_invariance']['pass_count']}` / `FAIL={safety['permutation_invariance']['fail_count']}` — **{'PASS' if safety['permutation_invariance']['pass'] else 'FAIL'}**",
        "",
        "## 2. 200-draw 全量榜单（36 配方）",
        "",
        "| Method | Grp | Skew | nS | Mean | Micro | P0 | S1 | S2 | P1 | P2 | Tok% | P0Tok% | P0$/1k | Over% | P1Conf% | P1Sav% | P3/J | ΔAgr | Δe23 | dom |",
        "| :--- | :---: | :---: | :-: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |",
    ]
    for r in summary:
        sk = "SKEW" if r["uses_skew_guard"] else "CA"
        pj = f"{r['p3_rec']:.1f}/{r['joint_rec']:.1f}"
        lines.append(
            f"| {r['method']} | {r['group']} | {sk} | {r['settings']} | "
            f"{_fmt(r['mean_saved'])} | {_fmt(r['mean_micro'])} | "
            f"{_fmt(r['P0'])} | {_fmt(r['S1'])} | {_fmt(r['S2'])} | {_fmt(r['P1'])} | {_fmt(r['P2'])} | "
            f"{_fmt(r['tok_pct'])} | {_fmt(r['P0_tok'])} | {_fmt(r['P0_usd'], 3)} | "
            f"{_fmt(r['over_pct'])} | {_fmt(r['p1_conf'])} | {_fmt(r['p1_saved'])} | {pj} | "
            f"{_fmt(r['d_agr'], 2, True)} | {_fmt(r['d_e23'], 2, True)} | {r['loo_dom']} |"
        )

    # 3. Pareto Frontier Analysis & SymSkewGuard trigger table
    lines += [
        "",
        "## 3. 帕累托前沿分析与 `SymSkewGuard(z=2)` 触发审计",
        "",
        "### 3.1 5-set 帕累托前沿（`class_agnostic` 与 `full_pool` 并列）",
        "",
        "| Method | Grp | Skew | Mean5 | Tok% | P0 | P0Tok% | P0$/1k | S2 | ΔAgr | Δe23 | ΔRB(4s) | P1Sav% | PF(CA) | PF(Full) | PF(4s+RB) |",
        "| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |",
    ]
    for r in pareto:
        sk = "SKEW" if r["uses_skew_guard"] else "CA"
        lines.append(
            f"| {r['method']} | {r['group']} | {sk} | {_fmt(r['mean_saved'])} | {_fmt(r['tok_pct'])} | "
            f"{_fmt(r['P0'])} | {_fmt(r['P0_tok'])} | {_fmt(r['P0_usd'], 3)} | {_fmt(r['S2'])} | "
            f"{_fmt(r['d_agr'], 2, True)} | {_fmt(r['d_e23'], 2, True)} | {_fmt(r['d_rb_4set'], 2, True)} | "
            f"{_fmt(r['p1_saved'])} | {'Y' if r['on_pareto_5s_ca'] else ''} | "
            f"{'Y' if r['on_pareto_5s_full'] else ''} | {'Y' if r['on_pareto_4s_incl_rb'] else ''} |"
        )

    # Quick summary bullets for key milestones
    ca_pass1 = [r for r in summary if r["settings"] == 5 and not r["uses_skew_guard"] and r["p1_saved"] > 0]
    beat_agr_p1_ca = [r["method"] for r in ca_pass1 if r["d_agr"] > 0]
    beat_e23_dom_ca = [r["method"] for r in ca_pass1 if r["mean_saved"] > 57.84 and r["tok_pct"] >= 30.0]
    eco_vs_rb = [
        r for r in summary
        if r["settings"] == 5 and r["mean4_tok"] >= 55.0 and r["d_rb_4set"] >= 0.0
    ]
    lines += [
        "",
        f"- 类无关 Pass-1 CLEAR 超过 `Agree_scan` 5-set 均值的配方：**{beat_agr_p1_ca if beat_agr_p1_ca else '无'}**",
        f"- 类无关 Pass-1 CLEAR 在 `Tok%>=30%` 严格支配 `e23`（`57.84%`）的数量：**{len(beat_e23_dom_ca)}** 个（例：`{beat_e23_dom_ca[:6]}`）",
        f"- 在 `4-set Tok%>=55%` 追平或击败 `Rank-Balance`（含 `SKEW` 与 `CA`）：**{[(r['method'], round(r['d_rb_4set'], 2), round(r['mean4_tok'], 1), 'SKEW' if r['uses_skew_guard'] else 'CA') for r in eco_vs_rb]}**",
        "",
        "### 3.2 `SymSkewGuard(z=2.0)` 精确触发类别记录（分类任务 `SST-2`、`AGNews`）",
        "",
        "| Setting | Task | M | N | Threshold | Triggered | Excluded% | 各本地阶段类别占比 |",
        "| :--- | :--- | :-: | ---: | ---: | :---: | ---: | :--- |",
    ]
    for s in safety["skew_guard_diagnostics"]:
        if s["task"] not in CLASSES:
            continue
        rates_str = "; ".join(f"{c}:{vals}" for c, vals in s["class_rates"].items())
        trig_str = ",".join(s["triggered"]) if s["triggered"] else "NONE"
        lines.append(
            f"| {s['setting']} | {s['task']} | {s['M']} | {s['N']} | {s['threshold']:.4f} | "
            f"{trig_str} | {s['excluded_pct']:.2f}% | {rates_str} |"
        )

    # 4. LOSO & LOTO + Drop-AGNews Table
    lines += [
        "",
        "## 4. 严格防过拟合验证：LOSO、LOTO 与“去掉 AGNews 后 4 任务净胜”",
        "",
        "### 4.1 5-Fold LOSO（Leave-One-Setting-Out）",
        "",
        "| Pool | Tier | Fold摘要（选中次数） | Avg Blind Saved | Avg Tok% | Avg $/1k | Avg ΔAgr | Avg Δe23 |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for pool_name in ("class_agnostic_only", "full_pool"):
        for tier in ("max_saved_all", "clear_max_saved", "clear_balanced_tok40", "clear_eco_tok55"):
            grp = [r for r in loso if r["pool"] == pool_name and r["tier"] == tier and r["chosen"] != "NONE"]
            if not grp:
                lines.append(f"| {pool_name} | {tier} | NONE | — | — | — | — | — |")
                continue
            counts: dict[str, int] = {}
            for r in grp:
                counts[r["chosen"]] = counts.get(r["chosen"], 0) + 1
            pick_str = ", ".join(f"{k}({v}/5)" for k, v in sorted(counts.items(), key=lambda kv: -kv[1]))
            lines.append(
                f"| {pool_name} | {tier} | {pick_str} | "
                f"{_fmt(float(np.mean([r['blind_saved'] for r in grp])))} | "
                f"{_fmt(float(np.mean([r['blind_tok'] for r in grp])))} | "
                f"{_fmt(float(np.mean([r['blind_usd_1k'] for r in grp])), 3)} | "
                f"{_fmt(float(np.mean([r['d_vs_agree'] for r in grp])), 2, True)} | "
                f"{_fmt(float(np.mean([r['d_vs_e23'] for r in grp])), 2, True)} |"
            )

    lines += [
        "",
        "### 4.2 5-Fold LOTO（Leave-One-Task-Out）",
        "",
        "| Pool | Tier | Fold摘要（选中次数） | Avg Blind Saved | Avg Tok% | Avg ΔAgr | Avg Δe23 | Avg ΔRB(4s) |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for pool_name in ("class_agnostic_only", "full_pool"):
        for tier in ("max_saved_all", "clear_max_saved", "clear_balanced_tok40", "clear_eco_tok55"):
            grp = [r for r in loto if r["pool"] == pool_name and r["tier"] == tier and r["chosen"] != "NONE"]
            if not grp:
                lines.append(f"| {pool_name} | {tier} | NONE | — | — | — | — | — |")
                continue
            counts = {}
            for r in grp:
                counts[r["chosen"]] = counts.get(r["chosen"], 0) + 1
            pick_str = ", ".join(f"{k}({v}/5)" for k, v in sorted(counts.items(), key=lambda kv: -kv[1]))
            lines.append(
                f"| {pool_name} | {tier} | {pick_str} | "
                f"{_fmt(float(np.mean([r['blind_saved'] for r in grp])))} | "
                f"{_fmt(float(np.mean([r['blind_tok'] for r in grp])))} | "
                f"{_fmt(float(np.mean([r['d_vs_agree'] for r in grp])), 2, True)} | "
                f"{_fmt(float(np.mean([r['d_vs_e23'] for r in grp])), 2, True)} | "
                f"{_fmt(float(np.mean([r['d_vs_rb_4set'] for r in grp])), 2, True)} |"
            )

    # Dedicated drop-AGNews table
    lines += [
        "",
        "### 4.3 去掉 AGNews 后 4 任务净胜（`FinQA / FinanceBench / HotpotQA / SST-2` 等权均值）",
        "",
        "| Method | Skew | 4s DropAG | Δ vs e23 (4s) | Δ vs RB (4s) | 5s DropAG | Δ vs e23 (5s) | Δ vs Agr (5s) | 4s Tok% | 5s Tok% |",
        "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    focus_drop = [
        "Agree_scan", "CLEAR+T+obsA+e23(0.50b)", "Rank-Balance",
        "Scan_S5zero_GR", "Scan_S5clip_GR",
        "CLEAR_Zero_W4g1", "CLEAR_Zero_W4g1_tP1", "CLEAR_Zero_W4g1_s1",
        "Pro_Std_0.5b", "Pro_W1f_g0.5_s0", "Pro_W1f_g1.0_s0",
        "Pro_W1f_g1.0_s0.5_b", "Pro_W1f_g1.0_s1.0_b", "Pro_W1h_g1.0_s1.0_b",
        "Eco_W1h_fullb", "Eco_W1h_0.75b", "Eco_W1f_e0.85_t1",
        "Eco_W1f_skew_W4g1s1", "Eco_W1f_skew_fullb", "Eco_W1h_skew_fullb",
        "Eco_W1f_skew_0.75b", "Eco_W1f_skew_band_fullb",
    ]
    sum_map = {r["method"]: r for r in summary}
    for m in focus_drop:
        if m not in sum_map:
            continue
        r = sum_map[m]
        sk = "SKEW" if r["uses_skew_guard"] else "CA"
        lines.append(
            f"| {m} | {sk} | {_fmt(r['drop_ag_4set'])} | {_fmt(r['d_drop_ag_4_vs_e23'], 2, True)} | "
            f"{_fmt(r['d_drop_ag_4_vs_rb'], 2, True)} | {_fmt(r['drop_ag_5set'])} | "
            f"{_fmt(r['d_drop_ag_5_vs_e23'], 2, True)} | {_fmt(r['d_drop_ag_5_vs_agr'], 2, True)} | "
            f"{_fmt(r['mean4_tok'])} | {_fmt(r['tok_pct'])} |"
        )

    # 5. Primary/P0 and SwapS2/P0 per-task breakdown for Top 6 candidates + key baselines
    lines += [
        "",
        "## 5. `Primary/P0` 与 `SwapS2/P0` 分任务明细（关键基线 + 代表性 Top 6 候选）",
        "",
    ]
    # Pick diverse Top 6 candidates programmatically (no cherry picking!)
    s5_valid = [r for r in summary if r["settings"] == 5 and r["loo_dom"] == 0 and r["group"] != "G0_Base"]
    top6: list[str] = []
    def _add(m: str) -> None:
        if m in sum_map and m not in top6 and len(top6) < 6:
            top6.append(m)
    _add(max(s5_valid, key=lambda r: (r["mean_saved"], r["tok_pct"]))["method"])
    g2_cands = [r for r in s5_valid if r["group"] == "G2_Zero" and r["p1_saved"] > 0]
    if g2_cands:
        _add(max(g2_cands, key=lambda r: (r["mean_saved"], r["tok_pct"]))["method"])
    g3_ca_30 = [r for r in s5_valid if r["group"] == "G3_Pro" and not r["uses_skew_guard"] and r["tok_pct"] >= 35.0]
    if g3_ca_30:
        _add(max(g3_ca_30, key=lambda r: (r["mean_saved"], r["tok_pct"]))["method"])
    g4_ca_45 = [r for r in s5_valid if not r["uses_skew_guard"] and r["tok_pct"] >= 45.0]
    if g4_ca_45:
        _add(max(g4_ca_45, key=lambda r: (r["mean_saved"], r["tok_pct"]))["method"])
    g4_sk_55 = [r for r in s5_valid if r["uses_skew_guard"] and r["tok_pct"] >= 55.0]
    if g4_sk_55:
        _add(max(g4_sk_55, key=lambda r: (r["mean_saved"], r["tok_pct"]))["method"])
    for r in sorted(s5_valid, key=lambda r: (-r["mean_saved"], -r["tok_pct"])):
        _add(r["method"])

    detail_methods = ["Agree_scan", "CLEAR+T+obsA+e23(0.50b)", "Rank-Balance", *top6]
    tm = {(r["setting"], r["task"], r["method"]): r for r in by_task}
    for st in ("Primary/P0", "SwapS2/P0"):
        lines += [
            f"### 5.{'1' if st == 'Primary/P0' else '2'} `{st}`（`Saved% / Tok%`）",
            "",
            "| Method | Skew | FinQA | FinanceBench | HotpotQA | SST-2 | AGNews | Mean |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | ---: |",
        ]
        for m in detail_methods:
            if (st, "FinQA", m) not in tm:
                continue
            sk = "SKEW" if SB_MAP[m].uses_skew_guard else "CA"
            cells = [f"{tm[(st, t, m)]['saved']:.2f}/{tm[(st, t, m)]['tok']:.1f}" for t in TASKS]
            mn = float(np.mean([tm[(st, t, m)]["saved"] for t in TASKS]))
            lines.append(f"| {m} | {sk} | " + " | ".join(cells) + f" | {mn:.2f} |")
        lines.append("")

    # 6. Proposed Top 4-5 final recipes for Stage C
    lines += [
        "## 6. 建议晋升 Stage C（`seed=2027, 500 draws + DIR_SUFFIX_RE`）的 Top 5 最终配方",
        "",
    ]
    rec_list: list[tuple[str, str]] = []
    def _rec(role: str, m: str) -> None:
        if m in sum_map and all(x[1] != m for x in rec_list):
            rec_list.append((role, m))

    # Pure high-acc overall winner (G1/G3)
    best_overall = max(s5_valid, key=lambda r: (r["mean_saved"], r["tok_pct"]))["method"]
    _rec("最强无窗口/接力上限（Scan+GR 或 Pro）", best_overall)
    # Zero-param theoretical flagship (G2)
    if g2_cands:
        _rec("零可调参数理论旗舰（CLEAR-Zero）", max(g2_cands, key=lambda r: (r["mean_saved"], r["tok_pct"]))["method"])
    # High-acc class-agnostic CLEAR-Pro (Tok% >= 30%)
    g3_ca = [r for r in s5_valid if r["group"] == "G3_Pro" and not r["uses_skew_guard"] and r["tok_pct"] >= 30.0]
    if g3_ca:
        _rec("类无关高精度 CLEAR-Pro（Tok%>=30%）", max(g3_ca, key=lambda r: (r["mean_saved"], r["tok_pct"]))["method"])
    # High-savings class-agnostic CLEAR-Eco (Tok% >= 45%)
    if g4_ca_45:
        _rec("类无关高省费 CLEAR-Eco（Tok%>=45%）", max(g4_ca_45, key=lambda r: (r["mean_saved"], r["tok_pct"]))["method"])
    # SymSkewGuard Eco flagship (Tok% >= 55%)
    if g4_sk_55:
        _rec("对称偏差守卫 Eco 旗舰（SymSkewGuard, Tok%>=55%）", max(g4_sk_55, key=lambda r: (r["mean_saved"], r["tok_pct"]))["method"])

    for role, m in rec_list[:5]:
        r = sum_map[m]
        sk = "SymSkewGuard(z=2)" if r["uses_skew_guard"] else "Class-Agnostic"
        lines.append(
            f"- **{role}**：`{m}`（`{sk}`）— 5-set **`{r['mean_saved']:.2f}`**（`ΔAgr {r['d_agr']:+.2f}`, `Δe23 {r['d_e23']:+.2f}`），"
            f"`Tok% {r['tok_pct']:.2f}%`，`P0 $/1k ${r['P0_usd']:.3f}`，`S2 {r['S2']:.2f}`，`4s ΔRB {r['d_rb_4set']:+.2f}`，`4s DropAG Δe23 {r['d_drop_ag_4_vs_e23']:+.2f}`，`LOO dom={r['loo_dom']}`。"
        )
    lines.append("")

    (OUT_DIR / "report.md").write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ensure_extracted()

    jobs = []
    for pair, prompt in SETTINGS:
        for task in tasks_for_setting(prompt):
            ck = CKPT_DIR / f"{pair}__{prompt}__{task}.json"
            jobs.append((str(ck), pair, prompt, task, DRAWS, LOO_DRAWS))

    print(
        f"[StageB] Launching {len(jobs)} jobs x {len(ALL_SB_SPECS)} configs x {DRAWS} draws "
        f"(LOO {LOO_DRAWS} draws/task, workers={WORKERS}, seed={SEED})...",
        flush=True,
    )

    by_task: list[dict] = []
    skew_infos: list[dict] = []
    loo_errors: list[str] = []
    t_eval = time.perf_counter()
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for res in pool.map(_eval_task_job, jobs):
            by_task.extend(res["rows"])
            skew_infos.append(res["skew_info"])
            loo_errors.extend(res["loo_errors"])
            tag = "CKPT" if res.get("from_ckpt") else f"{res['elapsed_s']:.1f}s"
            print(f"  [DONE] {res['label']:<28s} ({tag})", flush=True)
    print(f"[StageB] Evaluation phase finished in {time.perf_counter() - t_eval:.1f}s", flush=True)

    if loo_errors:
        print(f"[WARN] LOO errors detected ({len(loo_errors)}): {loo_errors[:5]}", flush=True)

    safety = run_safety_audits(by_task, skew_infos)
    print(
        f"[StageB] Safety: ALL={safety['all_passed']} | "
        f"LOO dom={safety['loo']['dom']}/{safety['loo']['total_checks']:,} | "
        f"LB={safety['label_blindness']['pass_count']}/{safety['label_blindness']['pass_count']+safety['label_blindness']['fail_count']} | "
        f"MR={safety['masked_replay']['pass_count']}/{safety['masked_replay']['pass_count']+safety['masked_replay']['fail_count']} | "
        f"PERM={safety['permutation_invariance']['pass_count']}/{safety['permutation_invariance']['pass_count']+safety['permutation_invariance']['fail_count']} | "
        f"S0_flags={len(safety['stage0_alignment']['flagged'])}",
        flush=True,
    )

    by_setting, summary = _aggregate(by_task)
    pareto = compute_pareto(summary)
    loso = compute_loso(by_setting)
    loto = compute_loto(by_task)

    _csv_write(OUT_DIR / "by_task_200.csv", by_task)
    _csv_write(OUT_DIR / "summary_200.csv", summary)
    _csv_write(OUT_DIR / "pareto.csv", pareto)
    _csv_write(OUT_DIR / "loso.csv", loso)
    _csv_write(OUT_DIR / "loto.csv", loto)
    (OUT_DIR / "safety.json").write_text(json.dumps(safety, indent=2, ensure_ascii=False), encoding="utf-8")

    total_elapsed = time.perf_counter() - t_start
    _write_report(
        total_elapsed=total_elapsed,
        summary=summary,
        by_task=by_task,
        pareto=pareto,
        loso=loso,
        loto=loto,
        safety=safety,
    )
    print(f"[StageB] Complete in {total_elapsed:.1f}s -> {OUT_DIR}", flush=True)
    return 0 if safety["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
