"""Stage B2 (Wave 2b): High-Eco zero-magic screening on seed=2026 & deterministic recipe lock.

Strict constraints:
- Uses strictly seed=2026, draws=200 x 5 settings, LOO=10 draws/task, workers=10.
- NEVER touches seed=2027 (Stage C blind seed).
- Writes ONLY stageB2_eco_check.py and results/formula_search/stageC/{stageB2_summary.csv,locked_recipes.json}.
- Reuses exact Stage B implementations from stageB_combos.py.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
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
from engine import compute_need, pair_ranks  # noqa: E402
from src.core import Batch, CAPS, Decision, Grid, budget, membership  # noqa: E402
from src.scoring import CLASSES, JOINT_TASKS, TASKS  # noqa: E402
from stageB_combos import (  # noqa: E402
    SB_MAP,
    SBSpec,
    StageBLocalGrid,
    _build_gr_passes_sb,
    _cap_global_vec,
    compute_cap1_sb,
    compute_sb_rank_keys,
    run_gated_relay_sb,
    verify_loo_gr_sb,
)
from suites import audits  # noqa: E402
from test_safety import flip_unaudited_labels, hide_context, permute_context  # noqa: E402

OUT_DIR = RESULTS_DIR / "stageC"
STAGEB_DIR = RESULTS_DIR / "stageB"

SEED = 2026
DRAWS = 200
LOO_DRAWS = 10
WORKERS = 10
SETTING_NAMES = tuple(f"{p}/{pr}" for p, pr in SETTINGS)
SET4_NAMES = ("Primary/P0", "SwapS1/P0", "Primary/P1", "Primary/P2")


# ---------------------------------------------------------------------------
# Extended Eco2 spec & helpers (100% parity with Stage B for existing modes)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Eco2Spec:
    name: str
    group: str = "G4_Eco2"
    grid_kind: str = "W1f"          # "W1f", "W1h", "W1hQA_W1fCLS"
    skew_guard_z: float | None = 2.0
    cap_kind: str = "b"             # "b", "h075_b_050", "sqrt_sub", "rel_eb", "0.75b", "0.50b"
    gamma_mode: str | None = None   # None, "const", "rel"
    gamma_val: float = 1.0
    c_slack: float = 0.0
    tP1: bool = False
    order_kind: str = "s1_logodds"
    eta: float = 1.0
    lam_pos: float = 0.8
    lam_neg: float = 0.2
    clip_neg_logit: bool = True
    margin_tie: bool = True
    gr_passes: tuple[str, ...] = ("M1", "L1", "Mr")
    joint_mode: str = "free"
    shared_res: bool = True

    def as_sb_spec(self, gamma_override: float | None = None) -> SBSpec:
        g_kind = "W1f" if self.grid_kind == "W1hQA_W1fCLS" else self.grid_kind
        c_mode = self.cap_kind if self.cap_kind in ("0.50b", "0.75b", "b", "h075_b_050", "e085_t1") else "b"
        g_e = None if self.gamma_mode is None else (
            float(self.gamma_val) if self.gamma_mode == "const" else float(gamma_override)
        )
        return SBSpec(
            name=self.name,
            group=self.group,
            kind="clear",
            use_obsA_fin=True,
            use_obsAB_ag=True,
            filter_invalid=True,
            order_kind=self.order_kind,
            eta=self.eta,
            lam_pos=self.lam_pos,
            lam_neg=self.lam_neg,
            clip_neg_logit=self.clip_neg_logit,
            margin_tie=self.margin_tie,
            grid_kind=g_kind,
            tight=True,
            skew_guard_z=self.skew_guard_z,
            cap_global_mode=c_mode,
            gamma_E=g_e,
            c_slack=self.c_slack,
            tP1=self.tP1,
            shared_res=self.shared_res,
            gr_passes=self.gr_passes,
            joint_mode=self.joint_mode,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "group": self.group,
            "grid_kind": self.grid_kind,
            "skew_guard_z": self.skew_guard_z,
            "cap_kind": self.cap_kind,
            "gamma_mode": self.gamma_mode,
            "gamma_val": self.gamma_val,
            "c_slack": self.c_slack,
            "tP1": self.tP1,
            "order_kind": self.order_kind,
            "eta": self.eta,
            "lam_pos": self.lam_pos,
            "lam_neg": self.lam_neg,
            "clip_neg_logit": self.clip_neg_logit,
            "margin_tie": self.margin_tie,
            "gr_passes": list(self.gr_passes),
            "joint_mode": self.joint_mode,
            "shared_res": self.shared_res,
        }


def build_eco2_specs() -> list[Eco2Spec]:
    return [
        Eco2Spec(
            name="Eco2_W1hQA_W1fCLS_skew_g1s1",
            grid_kind="W1hQA_W1fCLS",
            skew_guard_z=2.0,
            cap_kind="b",
            gamma_mode="const",
            gamma_val=1.0,
            c_slack=1.0,
        ),
        Eco2Spec(
            name="Eco2_W1hQA_W1fCLS_skew_fullb",
            grid_kind="W1hQA_W1fCLS",
            skew_guard_z=2.0,
            cap_kind="b",
            gamma_mode=None,
        ),
        Eco2Spec(
            name="Eco2_W1hQA_W1fCLS_skew_0.75b",
            grid_kind="W1hQA_W1fCLS",
            skew_guard_z=2.0,
            cap_kind="h075_b_050",
            gamma_mode="const",
            gamma_val=1.0,
            c_slack=1.0,
        ),
        Eco2Spec(
            name="Eco2_W1hQA_W1fCLS_skew_sqrt",
            grid_kind="W1hQA_W1fCLS",
            skew_guard_z=2.0,
            cap_kind="sqrt_sub",
            gamma_mode=None,
        ),
        Eco2Spec(
            name="Eco2_rel_W1f_skew_e",
            grid_kind="W1f",
            skew_guard_z=2.0,
            cap_kind="rel_eb",
            gamma_mode=None,
        ),
        Eco2Spec(
            name="Eco2_rel_W1f_skew_prop",
            grid_kind="W1f",
            skew_guard_z=2.0,
            cap_kind="b",
            gamma_mode="rel",
            c_slack=1.0,
        ),
        Eco2Spec(
            name="Eco2_rel_W1hQA_W1fCLS_skew",
            grid_kind="W1hQA_W1fCLS",
            skew_guard_z=2.0,
            cap_kind="rel_eb",
            gamma_mode=None,
        ),
    ]


ECO2_SPECS: list[Eco2Spec] = build_eco2_specs()
ECO2_MAP: dict[str, Eco2Spec] = {s.name: s for s in ECO2_SPECS}


def compute_rel_local(x: Batch) -> float:
    """Unlabeled local self-consistency reliability rel = mean(x.s[:, -2])."""
    return float(np.mean(x.s[:, -2].astype(np.float64)))


def resolve_grid_kind(x: Batch, grid_kind: str) -> str:
    if grid_kind == "W1hQA_W1fCLS":
        return "W1f" if x.task in CLASSES else "W1h"
    return grid_kind


def compute_cap1_eco2(x: Batch, b: np.ndarray, spec: Eco2Spec, grid: Grid) -> tuple[np.ndarray, float]:
    b = np.asarray(b, dtype=np.int64)
    rel = compute_rel_local(x)
    if spec.cap_kind == "sqrt_sub":
        c0 = max(0, int(b[0]) - math.ceil(math.sqrt(float(b[0]))))
        c1 = int(b[1])
        c2 = max(0, int(b[2]) - math.ceil(math.sqrt(float(b[2]))))
        return np.array([c0, c1, c2], dtype=np.int64), rel
    if spec.cap_kind == "rel_eb":
        c0 = int(math.floor(float(b[0]) * rel + 1e-12))
        c1 = int(b[1])
        c2 = int(math.floor(float(b[2]) * rel + 1e-12))
        return np.array([c0, c1, c2], dtype=np.int64), rel
    if spec.gamma_mode == "rel":
        sb_sp = spec.as_sb_spec(gamma_override=rel)
        return compute_cap1_sb(x, b, sb_sp, grid), rel
    if spec.gamma_mode == "const":
        sb_sp = spec.as_sb_spec()
        return compute_cap1_sb(x, b, sb_sp, grid), rel
    return _cap_global_vec(b, spec.cap_kind), rel


class Eco2Runner:
    def __init__(self, ctx: BatchContext, spec: Eco2Spec, b_ref: np.ndarray, cache: dict[str, Any] | None = None):
        self.ctx = ctx
        self.x = ctx.x
        self.spec = spec
        self.b_ref = np.asarray(b_ref, dtype=np.int64)
        self.cache = {} if cache is None else cache
        sb_sp = spec.as_sb_spec(gamma_override=0.0 if spec.gamma_mode == "rel" else None)

        nk = ("need", sb_sp.need_sig())
        if nk not in self.cache:
            self.cache[nk] = compute_need(
                self.x,
                self.x.M,
                use_obsA_fin=sb_sp.use_obsA_fin,
                use_obsAB_ag=sb_sp.use_obsAB_ag,
                filter_invalid=sb_sp.filter_invalid,
            )
        self.need, self.best_need, self.valid_mask = self.cache[nk]

        rk = ("rank", sb_sp.rank_sig())
        if rk not in self.cache:
            real_k, best_k = compute_sb_rank_keys(ctx, sb_sp)
            self.cache[rk] = pair_ranks(real_k, best_k)
        self.rank, self.best_rank = self.cache[rk]

        eff_gk = resolve_grid_kind(self.x, spec.grid_kind)
        self.eff_grid_kind = eff_gk
        gk = ("grid", eff_gk, spec.skew_guard_z)
        if gk not in self.cache:
            self.cache[gk] = StageBLocalGrid(ctx, eff_gk, spec.skew_guard_z)
        self.grid = self.cache[gk]

        self.cap1, self.rel = compute_cap1_eco2(self.x, self.b_ref, spec, self.grid)

        if self.x.task in JOINT_TASKS:
            jk = ("joint_shared",)
            if jk not in self.cache:
                jt = self.grid.joint_tables()
                self.cache[jk] = (jt, jt.max(axis=0))
            self.joint_tables, self.maxima = self.cache[jk]
        else:
            self.joint_tables = None
            self.maxima = None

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
        return run_gated_relay_sb(
            self.x,
            S,
            b,
            self.gr_passes_cfg,
            grid=self.grid,
            cap1=self.cap1,
            tight=True,
            shared_res=self.spec.shared_res,
            maxima=self.maxima,
            joint_tables=self.joint_tables,
            joint_mode=self.spec.joint_mode,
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


# ---------------------------------------------------------------------------
# Worker (seed=2026 strictly via suites.audits(..., "C", ...))
# ---------------------------------------------------------------------------

def _load_ctx(pair: str, prompt: str, task: str) -> BatchContext:
    batches, _, costs = load_setting(CLEAN_CACHE, pair, prompt)
    x = batches[task]
    st = load_sample_stats(EXTRACTED_DIR, task, pair, prompt, ids=x.ids)
    return make_context(x, pair, prompt, st, costs[task])


def _eval_job(args: tuple) -> dict:
    pair, prompt, task, draws, loo_draws = args
    t0 = time.perf_counter()
    ctx = _load_ctx(pair, prompt, task)
    x = ctx.x
    main_tok = ctx.main_tok
    usd_item = ctx.usd_per_item
    tok_total = float(main_tok.sum())
    n = TASKS[task][1]
    b = budget(n)
    caps = np.asarray(CAPS)

    cache: dict[str, Any] = {}
    runners = [Eco2Runner(ctx, sp, b, cache) for sp in ECO2_SPECS]
    audit_list = list(audits(x.N, n, "C", draws))  # strictly seed=2026

    # Precompute grid counts once per distinct (eff_grid_kind, skew_guard_z)
    grid_map = {(r.eff_grid_kind, r.spec.skew_guard_z): r.grid for r in runners}
    C_by_grid = {gk: [g.counts(S) for S in audit_list] for gk, g in grid_map.items()}

    rows = []
    loo_errors: list[str] = []
    for r in runners:
        sp = r.spec
        saved = np.empty(draws)
        calls = np.empty(draws)
        tok = np.empty(draws)
        usd = np.empty(draws)
        E = np.empty(draws)
        A = np.empty(draws)
        B = np.empty(draws)
        over = np.empty(draws)
        p1_saved = np.empty(draws)
        p1_conf = np.empty(draws)
        p2_rec = np.empty(draws)
        p3_rec = np.empty(draws)
        j_rec = np.empty(draws)
        dom = loo_total = budget_exceed = p1_revised = 0
        c_list = C_by_grid[(r.eff_grid_kind, sp.skew_guard_z)]

        for draw, S in enumerate(audit_list):
            use_C = c_list[draw]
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
            p1_saved[draw] = 100.0 * (dec.p1 > 0).mean() if dec.p1 is not None else 0.0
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

        rows.append({
            "setting": f"{pair}/{prompt}",
            "task": task,
            "N": x.N,
            "n": n,
            "M": x.M,
            "method": sp.name,
            "rel": float(r.rel),
            "saved": float(saved.mean()),
            "calls": float(calls.mean()),
            "tok": float(tok.mean()),
            "usd_1k": float(usd.mean()),
            "E": float(E.mean()),
            "A": float(A.mean()),
            "B": float(B.mean()),
            "over": float(over.mean()),
            "p1_saved": float(p1_saved.mean()),
            "p1_conf": float(p1_conf.mean()),
            "p2_rec": float(p2_rec.mean()),
            "p3_rec": float(p3_rec.mean()),
            "joint_rec": float(j_rec.mean()),
            "loo_dom": int(dom),
            "loo_total": int(loo_total),
            "budget_exceed": int(budget_exceed),
            "p1_revised": int(p1_revised),
        })

    return {
        "label": f"{pair}/{prompt}/{task}",
        "elapsed_s": time.perf_counter() - t0,
        "rows": rows,
        "loo_errors": loo_errors,
        "rel": float(compute_rel_local(x)),
    }


# ---------------------------------------------------------------------------
# Safety audits (LOO, LB, MR, Perm)
# ---------------------------------------------------------------------------

def run_safety_audits(by_task: list[dict]) -> dict[str, Any]:
    t0 = time.perf_counter()
    contexts: dict[tuple[str, str], BatchContext] = {}
    for pair in ("Primary", "SwapS2"):
        batches, _, costs = load_setting(CLEAN_CACHE, pair, "P0")
        for task, x in batches.items():
            st = load_sample_stats(EXTRACTED_DIR, task, pair, "P0", ids=x.ids)
            contexts[(f"{pair}/P0", task)] = make_context(x, pair, "P0", st, costs[task])

    per_method: dict[str, dict[str, Any]] = {}
    for sp in ECO2_SPECS:
        grp = [r for r in by_task if r["method"] == sp.name]
        per_method[sp.name] = {
            "loo_dom": int(sum(r["loo_dom"] for r in grp)),
            "loo_total": int(sum(r["loo_total"] for r in grp)),
            "budget_exceed": int(sum(r["budget_exceed"] for r in grp)),
            "p1_revised": int(sum(r["p1_revised"] for r in grp)),
            "lb_pass": 0, "lb_fail": 0,
            "mr_pass": 0, "mr_fail": 0,
            "perm_pass": 0, "perm_fail": 0,
        }

    errors: list[str] = []

    # 1. Label-Blindness (Primary/P0 & SwapS2/P0, all 5 tasks)
    for (setting, task), ctx in contexts.items():
        n = TASKS[task][1]
        S = np.random.default_rng(SEED).permutation(ctx.x.N)[:n]
        b = budget(n)
        audit = membership(ctx.x.N, S)
        flipped = flip_unaudited_labels(ctx, audit)
        ca: dict[str, Any] = {}
        cb: dict[str, Any] = {}
        for sp in ECO2_SPECS:
            try:
                ra = Eco2Runner(ctx, sp, b, ca)
                rb = Eco2Runner(flipped, sp, b, cb)
                da = ra.run(S, b)
                db = rb.run(S, b)
                ok = (
                    np.array_equal(da.action, db.action)
                    and np.array_equal(da.called, db.called)
                    and np.array_equal(ra.rank, rb.rank)
                )
                per_method[sp.name]["lb_pass" if ok else "lb_fail"] += 1
                if not ok:
                    errors.append(f"LB FAIL {setting}/{task}/{sp.name}")
            except Exception as exc:
                per_method[sp.name]["lb_fail"] += 1
                errors.append(f"LB EXC {setting}/{task}/{sp.name}: {exc}")

    # 2. Masked-Replay Honesty (Primary/P0 all 5 + SwapS2/P0 FinQA/AGNews)
    mr_keys = [
        ("Primary/P0", "FinQA"),
        ("Primary/P0", "FinanceBench"),
        ("Primary/P0", "HotpotQA"),
        ("Primary/P0", "SST-2"),
        ("Primary/P0", "AGNews"),
        ("SwapS2/P0", "FinQA"),
        ("SwapS2/P0", "AGNews"),
    ]
    for key in mr_keys:
        ctx = contexts[key]
        n = TASKS[key[1]][1]
        S = np.random.default_rng(SEED).permutation(ctx.x.N)[:n]
        b = budget(n)
        audit = membership(ctx.x.N, S)
        ctx_audit = hide_context(ctx, audit, audit)
        cf: dict[str, Any] = {}
        cp: dict[str, Any] = {}
        for sp in ECO2_SPECS:
            try:
                rf = Eco2Runner(ctx, sp, b, cf)
                full = rf.run(S, b)
                rp = Eco2Runner(ctx_audit, sp, b, cp)
                plan = rp.run(S, b).called
                ctx_blind = hide_context(ctx, audit, plan)
                rb = Eco2Runner(ctx_blind, sp, b)
                blind = rb.run(S, b)
                ok = (
                    np.array_equal(plan, full.called)
                    and np.array_equal(plan, blind.called)
                    and np.array_equal(blind.action, full.action)
                )
                per_method[sp.name]["mr_pass" if ok else "mr_fail"] += 1
                if not ok:
                    errors.append(f"MR FAIL {key}/{sp.name}")
            except Exception as exc:
                per_method[sp.name]["mr_fail"] += 1
                errors.append(f"MR EXC {key}/{sp.name}: {exc}\n{traceback.format_exc(limit=2)}")

    # 3. Permutation-Invariance (Primary/P0 FinQA/AGNews + SwapS2/P0 FinQA)
    perm_keys = [("Primary/P0", "FinQA"), ("Primary/P0", "AGNews"), ("SwapS2/P0", "FinQA")]
    rng = np.random.default_rng(12345)
    for key in perm_keys:
        ctx = contexts[key]
        n = TASKS[key[1]][1]
        b = budget(n)
        perm = rng.permutation(ctx.x.N)
        inv = np.argsort(perm)
        pctx = permute_context(ctx, perm)
        ca = {}
        cb = {}
        for sp in ECO2_SPECS:
            try:
                ra = Eco2Runner(ctx, sp, b, ca)
                rb = Eco2Runner(pctx, sp, b, cb)
                same_rel = abs(ra.rel - rb.rel) < 1e-12
                same_cap_shape = ra.cap1.shape == rb.cap1.shape
                diff_cap = float(np.max(np.abs(ra.cap1.astype(float) - rb.cap1.astype(float)))) if same_cap_shape else float("inf")
                diff_tbl = float(np.max(np.abs(ra.grid.table.astype(float) - rb.grid.table[:, inv].astype(float)))) if ra.grid.table.shape == rb.grid.table.shape else float("inf")
                ok = same_rel and same_cap_shape and diff_cap < 1e-10 and diff_tbl < 1e-10
                per_method[sp.name]["perm_pass" if ok else "perm_fail"] += 1
                if not ok:
                    errors.append(f"PERM FAIL {key}/{sp.name}: rel={ra.rel} vs {rb.rel}, cap_diff={diff_cap}, tbl_diff={diff_tbl}")
            except Exception as exc:
                per_method[sp.name]["perm_fail"] += 1
                errors.append(f"PERM EXC {key}/{sp.name}: {exc}")

    for m, d in per_method.items():
        d["all_passed"] = (
            d["loo_dom"] == 0
            and d["budget_exceed"] == 0
            and d["p1_revised"] == 0
            and d["lb_fail"] == 0
            and d["mr_fail"] == 0
            and d["perm_fail"] == 0
        )

    return {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "per_method": per_method,
        "errors": errors[:30],
        "totals": {
            "loo_dom": int(sum(d["loo_dom"] for d in per_method.values())),
            "loo_total": int(sum(d["loo_total"] for d in per_method.values())),
            "budget_exceed": int(sum(d["budget_exceed"] for d in per_method.values())),
            "p1_revised": int(sum(d["p1_revised"] for d in per_method.values())),
            "lb_pass": int(sum(d["lb_pass"] for d in per_method.values())),
            "lb_fail": int(sum(d["lb_fail"] for d in per_method.values())),
            "mr_pass": int(sum(d["mr_pass"] for d in per_method.values())),
            "mr_fail": int(sum(d["mr_fail"] for d in per_method.values())),
            "perm_pass": int(sum(d["perm_pass"] for d in per_method.values())),
            "perm_fail": int(sum(d["perm_fail"] for d in per_method.values())),
        },
        "all_passed": all(d["all_passed"] for d in per_method.values()),
    }


# ---------------------------------------------------------------------------
# Aggregation & Deterministic Lock
# ---------------------------------------------------------------------------

def _read_stageb_refs() -> tuple[dict[str, dict[str, Any]], dict[tuple[str, str, str], dict[str, Any]], dict[str, Any]]:
    sb_sum_rows = list(csv.DictReader((STAGEB_DIR / "summary_200.csv").open("r", encoding="utf-8")))
    sb_sum = {r["method"]: r for r in sb_sum_rows}
    sb_bt_rows = list(csv.DictReader((STAGEB_DIR / "by_task_200.csv").open("r", encoding="utf-8")))
    sb_bt = {(r["setting"], r["task"], r["method"]): r for r in sb_bt_rows}
    sb_safety = json.loads((STAGEB_DIR / "safety.json").read_text("utf-8"))
    return sb_sum, sb_bt, sb_safety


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


def _sb_spec_to_dict(name: str) -> dict[str, Any]:
    sp = SB_MAP[name]
    return {
        "source": "stageB_SBSpec",
        "name": sp.name,
        "group": sp.group,
        "kind": sp.kind,
        "use_obsA_fin": sp.use_obsA_fin,
        "use_obsAB_ag": sp.use_obsAB_ag,
        "filter_invalid": sp.filter_invalid,
        "order_kind": sp.order_kind,
        "alpha": sp.alpha,
        "eta": sp.eta,
        "lam_pos": sp.lam_pos,
        "lam_neg": sp.lam_neg,
        "clip_neg_logit": sp.clip_neg_logit,
        "margin_tie": sp.margin_tie,
        "band_mode": sp.band_mode,
        "grid_kind": sp.grid_kind,
        "tight": sp.tight,
        "skew_guard_z": sp.skew_guard_z,
        "cap_global_mode": sp.cap_global_mode,
        "gamma_E": sp.gamma_E,
        "c_slack": sp.c_slack,
        "tP1": sp.tP1,
        "shared_res": sp.shared_res,
        "gr_passes": list(sp.gr_passes),
        "joint_mode": sp.joint_mode,
    }


def _eco2_spec_to_dict(name: str) -> dict[str, Any]:
    d = ECO2_MAP[name].to_dict()
    d["source"] = "stageB2_Eco2Spec"
    return d


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ensure_extracted()

    sb_sum, sb_bt, sb_safety = _read_stageb_refs()
    rb_mean4 = float(sb_sum["Rank-Balance"]["mean4_saved"])
    agr_mean5 = float(sb_sum["Agree_scan"]["mean_saved"])
    e23_mean5 = float(sb_sum["CLEAR+T+obsA+e23(0.50b)"]["mean_saved"])

    jobs = [
        (pair, prompt, task, DRAWS, LOO_DRAWS)
        for pair, prompt in SETTINGS
        for task in tasks_for_setting(prompt)
    ]
    print(f"[StageB2] Launching {len(jobs)} jobs x {len(ECO2_SPECS)} Eco2 configs x {DRAWS} draws (seed={SEED}, LOO={LOO_DRAWS}, workers={WORKERS})...", flush=True)

    by_task: list[dict] = []
    rel_map: dict[str, float] = {}
    loo_errors: list[str] = []
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for res in pool.map(_eval_job, jobs):
            by_task.extend(res["rows"])
            rel_map[res["label"]] = res["rel"]
            loo_errors.extend(res["loo_errors"])
            print(f"  [DONE] {res['label']:<28s} ({res['elapsed_s']:.1f}s, rel={res['rel']:.3f})", flush=True)

    if loo_errors:
        print(f"[WARN] LOO errors: {loo_errors[:5]}", flush=True)

    safety = run_safety_audits(by_task)
    tot = safety["totals"]
    print(
        f"[StageB2] Safety: ALL={safety['all_passed']} | "
        f"LOO dom={tot['loo_dom']}/{tot['loo_total']:,} | "
        f"LB={tot['lb_pass']}/{tot['lb_pass']+tot['lb_fail']} | "
        f"MR={tot['mr_pass']}/{tot['mr_pass']+tot['mr_fail']} | "
        f"PERM={tot['perm_pass']}/{tot['perm_pass']+tot['perm_fail']}",
        flush=True,
    )

    # Aggregate Eco2 summary
    drop_tasks = ("FinQA", "FinanceBench", "HotpotQA", "SST-2")
    summary_rows: list[dict[str, Any]] = []
    for sp in ECO2_SPECS:
        by_st: dict[str, dict[str, float]] = {}
        for st in SETTING_NAMES:
            grp = [r for r in by_task if r["method"] == sp.name and r["setting"] == st]
            w = np.array([r["N"] for r in grp], dtype=np.float64)
            sv = np.array([r["saved"] for r in grp], dtype=np.float64)
            by_st[st] = {
                "macro_saved": float(sv.mean()),
                "micro_saved": float(np.average(sv, weights=w)),
                "tok_pct": float(np.mean([r["tok"] for r in grp])),
                "usd_1k": float(np.mean([r["usd_1k"] for r in grp])),
                "over_pct": float(np.mean([r["over"] for r in grp])),
                "p1_conf": float(np.mean([r["p1_conf"] for r in grp])),
                "p1_saved": float(np.mean([r["p1_saved"] for r in grp])),
                "p2_rec": float(np.sum([r["p2_rec"] for r in grp])),
                "p3_rec": float(np.sum([r["p3_rec"] for r in grp])),
                "joint_rec": float(np.sum([r["joint_rec"] for r in grp])),
            }
        mean5 = float(np.mean([by_st[st]["macro_saved"] for st in SETTING_NAMES]))
        mean5_micro = float(np.mean([by_st[st]["micro_saved"] for st in SETTING_NAMES]))
        mean4 = float(np.mean([by_st[st]["macro_saved"] for st in SET4_NAMES]))
        mean4_tok = float(np.mean([by_st[st]["tok_pct"] for st in SET4_NAMES]))
        tok5 = float(np.mean([by_st[st]["tok_pct"] for st in SETTING_NAMES]))
        p0_fin = next(r for r in by_task if r["method"] == sp.name and r["setting"] == "Primary/P0" and r["task"] == "FinanceBench")
        drop4 = float(np.mean([
            np.mean([r["saved"] for r in by_task if r["method"] == sp.name and r["task"] == t and r["setting"] in SET4_NAMES])
            for t in drop_tasks
        ]))
        drop5 = float(np.mean([
            np.mean([r["saved"] for r in by_task if r["method"] == sp.name and r["task"] == t])
            for t in drop_tasks
        ]))
        sd = safety["per_method"][sp.name]
        passes_eco_gate = (
            bool(sd["all_passed"])
            and sd["loo_dom"] == 0
            and p0_fin["saved"] >= 22.0
            and by_st["SwapS2/P0"]["macro_saved"] >= 54.0
            and tok5 >= 47.0
        )
        summary_rows.append({
            "method": sp.name,
            "source": "stageB2",
            "grid_kind": sp.grid_kind,
            "cap_kind": sp.cap_kind,
            "gamma_mode": sp.gamma_mode or "none",
            "mean5_saved": mean5,
            "mean5_micro": mean5_micro,
            "mean4_saved": mean4,
            "mean4_tok": mean4_tok,
            "P0": by_st["Primary/P0"]["macro_saved"],
            "S1": by_st["SwapS1/P0"]["macro_saved"],
            "S2": by_st["SwapS2/P0"]["macro_saved"],
            "P1": by_st["Primary/P1"]["macro_saved"],
            "P2": by_st["Primary/P2"]["macro_saved"],
            "tok_pct": tok5,
            "P0_tok": by_st["Primary/P0"]["tok_pct"],
            "P0_usd": by_st["Primary/P0"]["usd_1k"],
            "over_pct": float(np.mean([by_st[st]["over_pct"] for st in SETTING_NAMES])),
            "p1_conf": float(np.mean([by_st[st]["p1_conf"] for st in SETTING_NAMES])),
            "p1_saved": float(np.mean([by_st[st]["p1_saved"] for st in SETTING_NAMES])),
            "p3_rec": float(np.mean([by_st[st]["p3_rec"] for st in SETTING_NAMES])),
            "joint_rec": float(np.mean([by_st[st]["joint_rec"] for st in SETTING_NAMES])),
            "P0_fin_saved": float(p0_fin["saved"]),
            "P0_fin_tok": float(p0_fin["tok"]),
            "d_agr": mean5 - agr_mean5,
            "d_e23": mean5 - e23_mean5,
            "d_rb_4set": mean4 - rb_mean4,
            "drop_ag_4set": drop4,
            "drop_ag_5set": drop5,
            "loo_dom": sd["loo_dom"],
            "loo_total": sd["loo_total"],
            "budget_exceed": sd["budget_exceed"],
            "p1_revised": sd["p1_revised"],
            "lb_fail": sd["lb_fail"],
            "mr_fail": sd["mr_fail"],
            "perm_fail": sd["perm_fail"],
            "all_safety_pass": sd["all_passed"],
            "passes_eco_gate": passes_eco_gate,
        })

    # Also append Stage B reference rows for side-by-side comparison in stageB2_summary.csv
    sb_ref_rows: list[dict[str, Any]] = []
    for ref_m in ("Eco_W1f_skew_0.75b", "Eco_W1f_skew_W4g1s1", "Eco_W1f_skew_fullb"):
        sr = sb_sum[ref_m]
        p0_fin_r = sb_bt[("Primary/P0", "FinanceBench", ref_m)]
        sb_l = sb_safety["loo"]["per_method"][ref_m]
        sb_ref_rows.append({
            "method": ref_m,
            "source": "stageB_ref",
            "grid_kind": sr["grid_kind"],
            "cap_kind": sr["cap_mode"],
            "gamma_mode": "ref",
            "mean5_saved": float(sr["mean_saved"]),
            "mean5_micro": float(sr["mean_micro"]),
            "mean4_saved": float(sr["mean4_saved"]),
            "mean4_tok": float(sr["mean4_tok"]),
            "P0": float(sr["P0"]),
            "S1": float(sr["S1"]),
            "S2": float(sr["S2"]),
            "P1": float(sr["P1"]),
            "P2": float(sr["P2"]),
            "tok_pct": float(sr["tok_pct"]),
            "P0_tok": float(sr["P0_tok"]),
            "P0_usd": float(sr["P0_usd"]),
            "over_pct": float(sr["over_pct"]),
            "p1_conf": float(sr["p1_conf"]),
            "p1_saved": float(sr["p1_saved"]),
            "p3_rec": float(sr["p3_rec"]),
            "joint_rec": float(sr["joint_rec"]),
            "P0_fin_saved": float(p0_fin_r["saved"]),
            "P0_fin_tok": float(p0_fin_r["tok"]),
            "d_agr": float(sr["d_agr"]),
            "d_e23": float(sr["d_e23"]),
            "d_rb_4set": float(sr["d_rb_4set"]),
            "drop_ag_4set": float(sr["drop_ag_4set"]),
            "drop_ag_5set": float(sr["drop_ag_5set"]),
            "loo_dom": int(sb_l["loo_dom"]),
            "loo_total": int(sb_l["loo_total"]),
            "budget_exceed": int(sb_l["budget_exceed"]),
            "p1_revised": int(sb_l["p1_revised"]),
            "lb_fail": 0,
            "mr_fail": 0,
            "perm_fail": 0,
            "all_safety_pass": bool(sb_safety["all_passed"]),
            "passes_eco_gate": ref_m in ("Eco_W1f_skew_0.75b", "Eco_W1f_skew_W4g1s1"),
        })

    csv_rows = summary_rows + sb_ref_rows
    _csv_write(OUT_DIR / "stageB2_summary.csv", csv_rows)

    # -----------------------------------------------------------------------
    # Deterministic pre-registered lock rule -> stageC/locked_recipes.json
    # -----------------------------------------------------------------------
    pool_map = {r["method"]: r for r in sb_ref_rows if r["method"] in ("Eco_W1f_skew_0.75b", "Eco_W1f_skew_W4g1s1")}
    for r in summary_rows:
        if r["passes_eco_gate"]:
            pool_map[r["method"]] = r

    # Compare against exact Rank-Balance mean4_saved (~58.46, note threshold 58.46 in spec)
    rb_thr = rb_mean4
    tier1 = [r for r in pool_map.values() if r["tok_pct"] >= 55.0 and r["mean4_saved"] > rb_thr]
    tier2 = [r for r in pool_map.values() if r["mean4_saved"] > rb_thr]
    if tier1:
        tier1.sort(key=lambda r: (-r["mean5_saved"], -r["tok_pct"], r["method"]))
        best_eco = tier1[0]
        lock_branch = "tier1: tok>=55.0 & mean4_saved > Rank-Balance -> max mean5_saved"
    elif tier2:
        tier2.sort(key=lambda r: (-r["mean5_saved"], -r["tok_pct"], r["method"]))
        best_eco = tier2[0]
        lock_branch = "tier2: mean4_saved > Rank-Balance -> max mean5_saved"
    else:
        all_c = sorted(pool_map.values(), key=lambda r: (-r["mean5_saved"], -r["tok_pct"], r["method"]))
        best_eco = all_c[0]
        lock_branch = "tier3: fallback max mean5_saved"

    best_eco_name = best_eco["method"]

    slots: list[dict[str, Any]] = [
        {
            "slot": 1,
            "role": "no_window_upper_bound",
            "method": "Scan_S5clip_GR",
            "spec": _sb_spec_to_dict("Scan_S5clip_GR"),
            "stageB_metrics": {
                "mean5_saved": float(sb_sum["Scan_S5clip_GR"]["mean_saved"]),
                "tok_pct": float(sb_sum["Scan_S5clip_GR"]["tok_pct"]),
                "S2": float(sb_sum["Scan_S5clip_GR"]["S2"]),
                "mean4_saved": float(sb_sum["Scan_S5clip_GR"]["mean4_saved"]),
            },
        },
        {
            "slot": 2,
            "role": "class_agnostic_pass1_champion",
            "method": "Pro_sM_W1f_g0.5_s0",
            "spec": _sb_spec_to_dict("Pro_sM_W1f_g0.5_s0"),
            "stageB_metrics": {
                "mean5_saved": float(sb_sum["Pro_sM_W1f_g0.5_s0"]["mean_saved"]),
                "tok_pct": float(sb_sum["Pro_sM_W1f_g0.5_s0"]["tok_pct"]),
                "S2": float(sb_sum["Pro_sM_W1f_g0.5_s0"]["S2"]),
                "mean4_saved": float(sb_sum["Pro_sM_W1f_g0.5_s0"]["mean4_saved"]),
            },
        },
        {
            "slot": 3,
            "role": "zero_tunable_weights_flagship",
            "method": "CLEAR_Zero_W4g1_tP1",
            "spec": _sb_spec_to_dict("CLEAR_Zero_W4g1_tP1"),
            "stageB_metrics": {
                "mean5_saved": float(sb_sum["CLEAR_Zero_W4g1_tP1"]["mean_saved"]),
                "tok_pct": float(sb_sum["CLEAR_Zero_W4g1_tP1"]["tok_pct"]),
                "S2": float(sb_sum["CLEAR_Zero_W4g1_tP1"]["S2"]),
                "mean4_saved": float(sb_sum["CLEAR_Zero_W4g1_tP1"]["mean4_saved"]),
            },
        },
        {
            "slot": 4,
            "role": "class_agnostic_high_tok_gt_agree",
            "method": "Pro_W1f_g0.75_s0",
            "spec": _sb_spec_to_dict("Pro_W1f_g0.75_s0"),
            "stageB_metrics": {
                "mean5_saved": float(sb_sum["Pro_W1f_g0.75_s0"]["mean_saved"]),
                "tok_pct": float(sb_sum["Pro_W1f_g0.75_s0"]["tok_pct"]),
                "S2": float(sb_sum["Pro_W1f_g0.75_s0"]["S2"]),
                "mean4_saved": float(sb_sum["Pro_W1f_g0.75_s0"]["mean4_saved"]),
            },
        },
        {
            "slot": 5,
            "role": "Best_Eco_Locked",
            "method": best_eco_name,
            "spec": (_eco2_spec_to_dict(best_eco_name) if best_eco_name in ECO2_MAP else _sb_spec_to_dict(best_eco_name)),
            "selection_metrics": best_eco,
        },
    ]
    if best_eco_name != "Eco_W1f_skew_0.75b":
        slots.append({
            "slot": 6,
            "role": "stageB_best_eco_comparison",
            "method": "Eco_W1f_skew_0.75b",
            "spec": _sb_spec_to_dict("Eco_W1f_skew_0.75b"),
            "stageB_metrics": {
                "mean5_saved": float(sb_sum["Eco_W1f_skew_0.75b"]["mean_saved"]),
                "tok_pct": float(sb_sum["Eco_W1f_skew_0.75b"]["tok_pct"]),
                "S2": float(sb_sum["Eco_W1f_skew_0.75b"]["S2"]),
                "mean4_saved": float(sb_sum["Eco_W1f_skew_0.75b"]["mean4_saved"]),
                "P0_fin_saved": float(sb_bt[("Primary/P0", "FinanceBench", "Eco_W1f_skew_0.75b")]["saved"]),
            },
        })

    locked = {
        "locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "selection_seed": SEED,
        "selection_draws": DRAWS,
        "blind_seed_untouched": 2027,
        "lock_rule": {
            "base_pool": ["Eco_W1f_skew_0.75b", "Eco_W1f_skew_W4g1s1"],
            "eco2_gate": "all 4 safety audits pass & LOO dom==0 & P0 FinanceBench Saved% >= 22.0 & SwapS2 Saved% >= 54.0 & 5-set Tok% >= 47.0",
            "rank_balance_mean4_ref": rb_mean4,
            "tier1_rule": "5-set Tok% >= 55.0 and 4-set Mean Saved% > Rank-Balance -> highest 5-set Saved%",
            "tier2_rule": "4-set Mean Saved% > Rank-Balance -> highest 5-set Saved%",
            "branch_triggered": lock_branch,
            "eligible_eco_pool": sorted(pool_map.keys()),
        },
        "stageB2_safety_totals": tot,
        "stageB2_all_safety_pass": bool(safety["all_passed"]),
        "rel_local_values": rel_map,
        "recipes": slots,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (OUT_DIR / "locked_recipes.json").write_text(json.dumps(locked, indent=2, ensure_ascii=False), encoding="utf-8")

    # Print crisp summary table
    print("\n=== Stage B2 Summary (seed=2026, draws=200 x 5 settings) ===")
    print(f"  Rank-Balance 4-set ref = {rb_mean4:.4f} | Lock branch = {lock_branch}")
    print(f"  Eligible Eco pool ({len(pool_map)}): {sorted(pool_map.keys())}")
    print(f"  LOCKED Best_Eco_Locked = {best_eco_name} (slots={len(slots)})")
    for r in csv_rows:
        print(
            f"  {r['method']:<30s} src={r['source']:<10s} M5={r['mean5_saved']:5.2f} M4={r['mean4_saved']:5.2f} "
            f"Tok5={r['tok_pct']:5.2f} P0Fin={r['P0_fin_saved']:5.2f} S2={r['S2']:5.2f} "
            f"dRB={r['d_rb_4set']:+5.2f} dom={r['loo_dom']} gate={'Y' if r['passes_eco_gate'] else 'N'}"
        )
    print(f"[StageB2] Locked -> {OUT_DIR / 'locked_recipes.json'} ({locked['elapsed_s']:.1f}s)", flush=True)
    return 0 if safety["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
