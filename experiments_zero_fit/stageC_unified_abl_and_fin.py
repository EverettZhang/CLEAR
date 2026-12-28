"""v3 Upgrade Step 1: Pure seed=2027 Unified Ablation + Mono-Gate + numeric/extended FIN Sensitivity.

Outputs exclusively under code/results/formula_search/stageC_v3/:
  - ablation_2027_500.csv
  - ablation_2027_by_task.csv
  - fin_protocols_2027_500.csv
  - p0_4task_ref.csv
  - safety_v3.json
  - report.md
  - ckpt/

Strict constraints:
- Never modifies src/, artifacts/, crc_fixed/, prior formula_search results, prior scripts, or paper/.
- Uses exact same seed=2027 500-draw audit stream as stageC_final_blind.py.
- ProcessPoolExecutor workers=10.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import csv
import filecmp
import io
import json
import math
import os
from pathlib import Path
import sys
import time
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
from formulas import ALL_SPECS, PreparedRunner  # noqa: E402
from src.core import CAPS, budget  # noqa: E402
from src.scoring import FIN, TASKS, canonical, number, yesno  # noqa: E402
from stageB_combos import SB_MAP, SBRunner, SBSpec  # noqa: E402
from stageB2_eco_check import Eco2Runner, Eco2Spec  # noqa: E402
from track2_window import T2Runner, T2Spec, build_phase1_specs, build_w4_prop_specs  # noqa: E402
from track3_recovery import T3_MAP, T3Runner  # noqa: E402

CRC_FIXED_ROOT = CODE_DIR / "results" / "crc_fixed"
STAGEC_DIR = RESULTS_DIR / "stageC"
STAGEC_CKPT = STAGEC_DIR / "ckpt"
LOCKED_PATH = STAGEC_DIR / "locked_recipes.json"

OUT_DIR = RESULTS_DIR / "stageC_v3"
CKPT_DIR = OUT_DIR / "ckpt"

BLIND_SEED = 2027
BOOT_SEED = 2027999
DRAWS = 500
LOO_DRAWS = 10
BOOT_REPS = 2000
WORKERS = 10

SETTING_NAMES = tuple(f"{p}/{pr}" for p, pr in SETTINGS)
SET4_NAMES = ("Primary/P0", "SwapS1/P0", "Primary/P1", "Primary/P2")
FB_SET3_NAMES = ("Primary/P0", "SwapS1/P0", "Primary/P1")
P0_4TASKS = ("FinQA", "HotpotQA", "SST-2", "AGNews")

PROTOCOL_DIRS = {
    "original": CRC_FIXED_ROOT / "original" / "data" / "cascades",
    "numeric": CRC_FIXED_ROOT / "numeric" / "data" / "cascades",
    "extended": CRC_FIXED_ROOT / "extended" / "data" / "cascades",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def blind_audits(N: int, n: int, draws: int, seed: int = BLIND_SEED) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [rng.permutation(N)[:n] for _ in range(draws)]


def _csv_read(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _csv_write(path: Path, rows: list[dict[str, Any]]) -> None:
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
    return f"{{:{'+' if signed else ''}.{nd}f}}".format(v)


def _reconstruct_spec(d: dict[str, Any]) -> SBSpec | Eco2Spec:
    src = d.get("source")
    if src == "stageB_SBSpec":
        return SBSpec(
            name=d["name"], group=d["group"], kind=d["kind"],
            use_obsA_fin=bool(d["use_obsA_fin"]), use_obsAB_ag=bool(d["use_obsAB_ag"]),
            filter_invalid=bool(d["filter_invalid"]), order_kind=d["order_kind"],
            alpha=float(d["alpha"]), eta=float(d["eta"]),
            lam_pos=float(d["lam_pos"]), lam_neg=float(d["lam_neg"]),
            clip_neg_logit=bool(d["clip_neg_logit"]), margin_tie=bool(d["margin_tie"]),
            band_mode=d["band_mode"], grid_kind=d["grid_kind"], tight=bool(d["tight"]),
            skew_guard_z=(None if d["skew_guard_z"] is None else float(d["skew_guard_z"])),
            cap_global_mode=d["cap_global_mode"],
            gamma_E=(None if d["gamma_E"] is None else float(d["gamma_E"])),
            c_slack=float(d["c_slack"]), tP1=bool(d["tP1"]),
            shared_res=bool(d["shared_res"]), gr_passes=tuple(d["gr_passes"]),
            joint_mode=d["joint_mode"],
        )
    if src == "stageB2_Eco2Spec":
        return Eco2Spec(
            name=d["name"], group=d["group"], grid_kind=d["grid_kind"],
            skew_guard_z=(None if d["skew_guard_z"] is None else float(d["skew_guard_z"])),
            cap_kind=d["cap_kind"], gamma_mode=d["gamma_mode"],
            gamma_val=float(d["gamma_val"]), c_slack=float(d["c_slack"]),
            tP1=bool(d["tP1"]), order_kind=d["order_kind"], eta=float(d["eta"]),
            lam_pos=float(d["lam_pos"]), lam_neg=float(d["lam_neg"]),
            clip_neg_logit=bool(d["clip_neg_logit"]), margin_tie=bool(d["margin_tie"]),
            gr_passes=tuple(d["gr_passes"]), joint_mode=d["joint_mode"],
            shared_res=bool(d["shared_res"]),
        )
    raise ValueError(f"Unknown locked spec source: {src}")


# ---------------------------------------------------------------------------
# Part A: Unified seed=2027 Ablation Registry
# ---------------------------------------------------------------------------

def _part_a_catalog() -> list[tuple[str, str, str, str, str]]:
    """Return ordered list of (method_name, display_label, component, source_engine, spec_key)."""
    return [
        # Exact Stage C parity references (also C1 / C2 anchors)
        ("Agree_scan", "Agree_scan (baseline ref)", "C1_Ranking", "sb", "Agree_scan"),
        ("CLEAR+T+obsA+e23(0.50b)", "Tight-CLEAR (0.50b, Stage C ref)", "C0_Ref", "sb", "CLEAR+T+obsA+e23(0.50b)"),
        # Component 1: Ranking rule (all-late Order-Scan, zero Pass 1 window)
        ("B1_votes_tie", "Vote-only ranking", "C1_Ranking", "f1", "B1_votes_tie"),
        ("B5_dawid_skene", "Dawid-Skene (all-late)", "C1_Ranking", "f1", "B5_dawid_skene"),
        ("Scan_S5zero", "Signed-Lex scan", "C1_Ranking", "sb", "Scan_S5zero"),
        ("Scan_S5clip", "Clipped-Logit scan", "C1_Ranking", "sb", "Scan_S5clip"),
        # Component 2: Pass 1 window geometry & proportional budget (fixed Agree+C5 order)
        ("Order-Scan (Agree+C5)", "Agree+C5 scan (T2 parity ref)", "C2_Window", "t2", "Order-Scan (Agree+C5)"),
        ("D3_exact_half", "Standard grid (0.5b)", "C2_Window", "t2", "D3_exact_half"),
        ("D3_split_half", "Split-half (no share)", "C2_Window", "t2", "D3_split_half"),
        ("E2_consensus_localgrid", "Consensus local grid", "C2_Window", "t2", "E2_consensus_localgrid"),
        ("W1a_strict", "CF-Grid (strict)", "C2_Window", "t2", "W1a_strict"),
        ("W1f_obsAB_s1agree", "CF-Grid (0.5b)", "C2_Window", "t2", "W1f_obsAB_s1agree"),
        ("W4_gE0.5_tP1", "Prop-Cap (gE=0.5, tP1)", "C2_Window", "t2", "W4_W1f_obsAB_s1agree_gE0.5_t1_tP1"),
        ("W4_gE0.75_tP1", "Prop-Cap (gE=0.75, tP1)", "C2_Window", "t2", "W4_W1f_obsAB_s1agree_gE0.75_t1_tP1"),
        ("W4_gE1.0_tP1", "Prop-Cap (gE=1.0, tP1)", "C2_Window", "t2", "W4_W1f_obsAB_s1agree_gE1_t1_tP1"),
        ("W4_gE1.25_tP1", "Prop-Cap (gE=1.25, tP1)", "C2_Window", "t2", "W4_W1f_obsAB_s1agree_gE1.25_t1_tP1"),
        # Component 3: Pass 3 recovery, Joint release & safety
        ("Scan+R1d_cas_obs", "Naive post-Pass-2 retry", "C3_Recovery", "t3", "Scan+R1d_cas_obs"),
        ("CLEAR+R1d_cas_obs", "Tight-CLEAR + naive retry", "C3_Recovery", "t3", "CLEAR+R1d_cas_obs"),
        ("Scan+GR_M1_L1_Mr", "Agree scan + Relay", "C3_Recovery", "t3", "Scan+GR_M1_L1_Mr"),
        ("StdCLEAR+R1d_obs+J_full", "Tight-CLEAR + Full-Joint", "C3_Recovery", "t3", "StdCLEAR+R1d_obs+J_full"),
        ("StdCLEAR+R1d_obs+J_free", "Tight-CLEAR + Free-Joint", "C3_Recovery", "t3", "StdCLEAR+R1d_obs+J_free"),
        ("CLEAR+GR_M1_L1_Mr+J_free", "Tight-CLEAR + Relay + Free-Joint", "C3_Recovery", "t3", "CLEAR+GR_M1_L1_Mr+Jf"),
        ("F1a_conflict_reuse", "Conflict reuse (elim.)", "C3_Recovery", "t3", "F1a_conflict_reuse"),
        ("Scan_S5zero_GR", "Signed-Lex + Relay", "C3_Recovery", "sb", "Scan_S5zero_GR"),
        ("Scan_S5clip_GR", "Relay-Scan", "C3_Recovery", "sb", "Scan_S5clip_GR"),
        # Component 4: Monotone Mono-Gate vs Non-Monotone CLEAR
        ("Gate-Obs", "Mono-Gate", "C4_MonoGate", "t3", "Gate-Obs"),
        ("Gate-Obs-agree", "Mono-Gate (agree)", "C4_MonoGate", "t3", "Gate-Obs-agree"),
        ("Gate-Obs-agree+GR", "Mono-Gate + Relay", "C4_MonoGate", "t3", "Gate-Obs-agree+GR_M1_L1_Mr"),
        ("CFLG_a(0.50b)+GR", "CF-Grid (0.5b) + Relay", "C4_MonoGate", "t3", "CFLG_a(0.50b)+GR_M1_L1_Mr"),
    ]


def _build_t2_spec_map() -> dict[str, T2Spec]:
    p1 = {s.name: s for s in build_phase1_specs()}
    w4 = {s.name: s for s in build_w4_prop_specs("W1f_obsAB_s1agree", "W2_s1agree_cov")}
    return {**p1, **w4}


def _eval_part_a_job(args: tuple[str, str, str, str, int, int]) -> dict[str, Any]:
    ckpt_str, pair, prompt, task, draws, loo_draws = args
    catalog = _part_a_catalog()
    method_names = [c[0] for c in catalog]
    ckpt_path = Path(ckpt_str)
    if ckpt_path.exists():
        meta = json.loads(ckpt_path.read_text("utf-8"))
        if (
            meta.get("seed") == BLIND_SEED
            and meta.get("draws") == draws
            and meta.get("loo_draws") == loo_draws
            and meta.get("method_names") == method_names
            and meta.get("version") == 1
        ):
            meta["from_ckpt"] = True
            return meta

    t0 = time.perf_counter()
    batches, _, costs = load_setting(CLEAN_CACHE, pair, prompt)
    x = batches[task]
    st = load_sample_stats(EXTRACTED_DIR, task, pair, prompt, ids=x.ids)
    ctx = make_context(x, pair, prompt, st, costs[task])
    main_tok = ctx.main_tok
    usd_item = ctx.usd_per_item
    tok_total = float(main_tok.sum())
    n = TASKS[task][1]
    b = budget(n)
    caps = np.asarray(CAPS)

    audit_list = blind_audits(x.N, n, draws, seed=BLIND_SEED)
    t2_map = _build_t2_spec_map()

    # Keep per-engine caches clean (avoid signature collisions across different runners)
    cache_sb: dict[str, Any] = {}
    cache_f1: dict[str, Any] = {}
    cache_t2: dict[str, Any] = {}
    cache_t3: dict[str, Any] = {}

    prepared: list[tuple[str, str, str, str, Any]] = []
    for m_name, label, comp, eng, sp_key in catalog:
        if eng == "sb":
            r = SBRunner(ctx, SB_MAP[sp_key], b, cache_sb)
        elif eng == "f1":
            r = PreparedRunner(ctx, ALL_SPECS[sp_key], cache_f1)
        elif eng == "t2":
            r = T2Runner(ctx, t2_map[sp_key], cache_t2)
        elif eng == "t3":
            r = T3Runner(ctx, T3_MAP[sp_key], cache_t3)
        else:
            raise ValueError(f"Unknown engine: {eng}")
        if getattr(r, "skip_reason", None) is not None:
            continue
        prepared.append((m_name, label, comp, eng, r))

    # Precompute counts once per distinct grid object
    grid_map: dict[int, Any] = {}
    for _, _, _, _, r in prepared:
        g = getattr(r, "grid", None)
        if g is not None:
            grid_map[id(g)] = g
    C_by_grid = {gid: [g.counts(S) for S in audit_list] for gid, g in grid_map.items()}

    rows: list[dict[str, Any]] = []
    first_counterexamples: dict[str, dict[str, Any]] = {}

    for m_name, label, comp, eng, r in prepared:
        ts = time.perf_counter()
        saved = np.empty(draws, dtype=np.float64)
        calls = np.empty(draws, dtype=np.float64)
        tok = np.empty(draws, dtype=np.float64)
        usd = np.empty(draws, dtype=np.float64)
        E = np.empty(draws, dtype=np.float64)
        A = np.empty(draws, dtype=np.float64)
        B = np.empty(draws, dtype=np.float64)
        over = np.empty(draws, dtype=np.float64)
        p1_saved = np.empty(draws, dtype=np.float64)
        p1_conf_pct = np.empty(draws, dtype=np.float64)
        p1_conf_cnt = np.empty(draws, dtype=np.float64)
        p2_rec = np.empty(draws, dtype=np.float64)
        p3_rec = np.empty(draws, dtype=np.float64)
        p4_rec = np.empty(draws, dtype=np.float64)
        joint_rec = np.empty(draws, dtype=np.float64)
        extra_calls = np.empty(draws, dtype=np.float64)

        dom = loo_total = budget_exceed = p1_revised = 0
        first_ex: dict[str, Any] | None = None
        g = getattr(r, "grid", None)
        c_list = C_by_grid[id(g)] if g is not None else None

        for draw, S in enumerate(audit_list):
            use_C = c_list[draw] if c_list is not None else None
            if eng == "t2":
                dec, diag = r.run(S, b, counts=use_C)
                c_pct = float(diag["p1_conflict_pct"])
                c_cnt = c_pct * float(x.N - n) / 100.0
            else:
                dec = r.run(S, b, counts=use_C)
                c_cnt = float(dec.info.get("conflicts", 0))
                c_pct = 100.0 * c_cnt / float(x.N - n)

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
            p1_conf_pct[draw] = c_pct
            p1_conf_cnt[draw] = c_cnt
            p2_rec[draw] = float(dec.info.get("p2_rec", 0))
            p3_rec[draw] = float(dec.info.get("p3_rec", 0))
            p4_rec[draw] = float(dec.info.get("p4_rec", 0))
            joint_rec[draw] = float(dec.info.get("joint_rec", 0))
            extra_calls[draw] = float(dec.info.get("joint_extra_calls", 0))

            if draw < loo_draws:
                v = r.verify(S, b, dec, counts=use_C, draw_idx=draw)
                dom += int(v["dom"])
                loo_total += int(v["total"])
                budget_exceed += int(v["budget_exceed"])
                p1_revised += int(v["p1_revised"])
                if first_ex is None and v.get("first_example") is not None:
                    ex = dict(v["first_example"])
                    ex.setdefault("setting", f"{pair}/{prompt}")
                    first_ex = ex

        if first_ex is not None:
            first_counterexamples[m_name] = first_ex

        rows.append({
            "setting": f"{pair}/{prompt}",
            "task": task,
            "N": x.N,
            "n": n,
            "M": x.M,
            "method": m_name,
            "label": label,
            "component": comp,
            "engine": eng,
            "draws": draws,
            "saved": float(saved.mean()),
            "saved_sd": float(saved.std(ddof=1)),
            "calls": float(calls.mean()),
            "tok": float(tok.mean()),
            "usd_1k": float(usd.mean()),
            "E": float(E.mean()),
            "A": float(A.mean()),
            "B": float(B.mean()),
            "over": float(over.mean()),
            "p1_saved": float(p1_saved.mean()),
            "p1_conf": float(p1_conf_pct.mean()),
            "p1_conf_cnt": float(p1_conf_cnt.mean()),
            "p2_rec": float(p2_rec.mean()),
            "p3_rec": float(p3_rec.mean()),
            "p4_rec": float(p4_rec.mean()),
            "joint_rec": float(joint_rec.mean()),
            "extra_calls": float(extra_calls.mean()),
            "loo_draws": loo_draws,
            "loo_dom": int(dom),
            "loo_total": int(loo_total),
            "budget_exceed": int(budget_exceed),
            "p1_revised": int(p1_revised),
            "ms_per_draw": float(1000.0 * (time.perf_counter() - ts) / float(draws)),
        })

    meta = {
        "version": 1,
        "label": f"{pair}/{prompt}/{task}",
        "seed": BLIND_SEED,
        "draws": draws,
        "loo_draws": loo_draws,
        "method_names": method_names,
        "elapsed_s": time.perf_counter() - t0,
        "rows": rows,
        "first_counterexamples": first_counterexamples,
        "from_ckpt": False,
    }
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    return meta


def _aggregate_part_a(by_task: list[dict[str, Any]]) -> list[dict[str, Any]]:
    catalog = _part_a_catalog()
    by_setting: dict[tuple[str, str], dict[str, Any]] = {}
    for pair, prompt in SETTINGS:
        st = f"{pair}/{prompt}"
        for m_name, label, comp, eng, _ in catalog:
            grp = [r for r in by_task if r["setting"] == st and r["method"] == m_name]
            if not grp:
                continue
            w = np.array([r["N"] for r in grp], dtype=np.float64)
            sv = np.array([r["saved"] for r in grp], dtype=np.float64)
            by_setting[(st, m_name)] = {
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
                "p1_conf": float(np.mean([r["p1_conf"] for r in grp])),
                "p1_conf_cnt": float(np.sum([r["p1_conf_cnt"] for r in grp])),
                "p2_rec": float(np.sum([r["p2_rec"] for r in grp])),
                "p3_rec": float(np.sum([r["p3_rec"] for r in grp])),
                "p4_rec": float(np.sum([r["p4_rec"] for r in grp])),
                "joint_rec": float(np.sum([r["joint_rec"] for r in grp])),
                "extra_calls": float(np.sum([r["extra_calls"] for r in grp])),
                "loo_dom": int(sum(r["loo_dom"] for r in grp)),
                "loo_total": int(sum(r["loo_total"] for r in grp)),
                "budget_exceed": int(sum(r["budget_exceed"] for r in grp)),
                "p1_revised": int(sum(r["p1_revised"] for r in grp)),
            }

    agr_by_st = {st: by_setting[(st, "Agree_scan")]["macro_saved"] for st in SETTING_NAMES}
    e23_by_st = {st: by_setting[(st, "CLEAR+T+obsA+e23(0.50b)")]["macro_saved"] for st in SETTING_NAMES}

    summary: list[dict[str, Any]] = []
    for m_name, label, comp, eng, _ in catalog:
        grp = [by_setting[(st, m_name)] for st in SETTING_NAMES if (st, m_name) in by_setting]
        if len(grp) != 5:
            continue
        p0 = by_setting[("Primary/P0", m_name)]
        s1 = by_setting[("SwapS1/P0", m_name)]
        s2 = by_setting[("SwapS2/P0", m_name)]
        p1 = by_setting[("Primary/P1", m_name)]
        p2 = by_setting[("Primary/P2", m_name)]
        grp4 = [by_setting[(st, m_name)] for st in SET4_NAMES]
        summary.append({
            "component": comp,
            "method": m_name,
            "label": label,
            "engine": eng,
            "settings": len(grp),
            "mean_saved": float(np.mean([r["macro_saved"] for r in grp])),
            "mean_micro": float(np.mean([r["micro_saved"] for r in grp])),
            "mean4_saved": float(np.mean([r["macro_saved"] for r in grp4])),
            "P0": p0["macro_saved"],
            "S1": s1["macro_saved"],
            "S2": s2["macro_saved"],
            "P1": p1["macro_saved"],
            "P2": p2["macro_saved"],
            "tok_pct": float(np.mean([r["tok_pct"] for r in grp])),
            "P0_tok": p0["tok_pct"],
            "mean_usd": float(np.mean([r["usd_1k"] for r in grp])),
            "P0_usd": p0["usd_1k"],
            "calls_pct": float(np.mean([r["calls_pct"] for r in grp])),
            "E": float(np.mean([r["E"] for r in grp])),
            "A": float(np.mean([r["A"] for r in grp])),
            "B": float(np.mean([r["B"] for r in grp])),
            "over_pct": float(np.mean([r["over_pct"] for r in grp])),
            "p1_saved": float(np.mean([r["p1_saved"] for r in grp])),
            "p1_conf": float(np.mean([r["p1_conf"] for r in grp])),
            "p1_conf_per_setting": float(np.mean([r["p1_conf_cnt"] for r in grp])),
            "p2_rec": float(np.mean([r["p2_rec"] for r in grp])),
            "p3_rec": float(np.mean([r["p3_rec"] for r in grp])),
            "p4_rec": float(np.mean([r["p4_rec"] for r in grp])),
            "local_rec": float(np.mean([r["p3_rec"] + r["p4_rec"] for r in grp])),
            "joint_rec": float(np.mean([r["joint_rec"] for r in grp])),
            "extra_calls": float(np.mean([r["extra_calls"] for r in grp])),
            "d_agr": float(np.mean([by_setting[(st, m_name)]["macro_saved"] - agr_by_st[st] for st in SETTING_NAMES])),
            "d_e23": float(np.mean([by_setting[(st, m_name)]["macro_saved"] - e23_by_st[st] for st in SETTING_NAMES])),
            "loo_dom": int(sum(r["loo_dom"] for r in grp)),
            "loo_total": int(sum(r["loo_total"] for r in grp)),
            "budget_exceed": int(sum(r["budget_exceed"] for r in grp)),
            "p1_revised": int(sum(r["p1_revised"] for r in grp)),
        })
    return summary


# ---------------------------------------------------------------------------
# Part B: Financial Reference Protocol Sensitivity (numeric & extended)
# ---------------------------------------------------------------------------

FIN_BASE_METHODS = (
    "Late(orig)",
    "Late(obsA)",
    "Agree_scan",
    "CLEAR(orig)",
    "CLEAR+T+obsA+e23(0.50b)",
    "Rank-Balance",
    "Scan_S5clip",
)


def _eval_part_b_fin_job(args: tuple[str, str, str, str, str, int, int, list[dict[str, Any]]]) -> dict[str, Any]:
    ckpt_str, proto, pair, prompt, task, draws, loo_draws, locked_entries = args
    locked_names = [e["method"] for e in locked_entries]
    ckpt_path = Path(ckpt_str)
    npz_path = ckpt_path.with_suffix(".npz")
    if ckpt_path.exists() and npz_path.exists():
        meta = json.loads(ckpt_path.read_text("utf-8"))
        if (
            meta.get("seed") == BLIND_SEED
            and meta.get("proto") == proto
            and meta.get("draws") == draws
            and meta.get("loo_draws") == loo_draws
            and meta.get("locked_names") == locked_names
            and meta.get("version") == 1
        ):
            meta["from_ckpt"] = True
            return meta

    t0 = time.perf_counter()
    cache_dir = PROTOCOL_DIRS[proto]
    batches_p, _, costs_p = load_setting(cache_dir, pair, prompt)
    batches_o, _, _ = load_setting(CLEAN_CACHE, pair, prompt)
    x = batches_p[task]
    x_orig = batches_o[task]
    assert np.array_equal(x.ids, x_orig.ids), f"ID mismatch in {proto}/{pair}/{prompt}/{task}"
    assert np.array_equal(x.pred, x_orig.pred), f"Pred mismatch in {proto}/{pair}/{prompt}/{task}"
    assert np.array_equal(x.s, x_orig.s), f"Score mismatch in {proto}/{pair}/{prompt}/{task}"

    st = load_sample_stats(EXTRACTED_DIR, task, pair, prompt, ids=x.ids)
    ctx = make_context(x, pair, prompt, st, costs_p[task])
    main_tok = ctx.main_tok
    usd_item = ctx.usd_per_item
    tok_total = float(main_tok.sum())
    n = TASKS[task][1]
    b = budget(n)
    caps = np.asarray(CAPS)

    specs: list[tuple[str, str, SBSpec | Eco2Spec]] = [(m, "G0_Base" if m != "Scan_S5clip" else "G1_Control", SB_MAP[m]) for m in FIN_BASE_METHODS]
    for e in locked_entries:
        specs.append((e["method"], "G_Locked", _reconstruct_spec(e["spec"])))

    audit_list = blind_audits(x.N, n, draws, seed=BLIND_SEED)
    shared_cache: dict[str, Any] = {}
    runners = []
    for m, grp, sp in specs:
        r = Eco2Runner(ctx, sp, b, shared_cache) if isinstance(sp, Eco2Spec) else SBRunner(ctx, sp, b, shared_cache)
        if isinstance(r, SBRunner) and r.skip_reason is not None:
            continue
        runners.append((m, grp, r))

    grid_map = {id(r.grid): r.grid for _, _, r in runners if getattr(r, "grid", None) is not None}
    C_by_grid = {gid: [g.counts(S) for S in audit_list] for gid, g in grid_map.items()}

    rows: list[dict[str, Any]] = []
    series_arrays: dict[str, np.ndarray] = {}
    loo_errors: list[str] = []

    for m, grp, r in runners:
        saved = np.empty(draws, dtype=np.float64)
        calls = np.empty(draws, dtype=np.float64)
        tok = np.empty(draws, dtype=np.float64)
        usd = np.empty(draws, dtype=np.float64)
        E = np.empty(draws, dtype=np.float64)
        A = np.empty(draws, dtype=np.float64)
        B = np.empty(draws, dtype=np.float64)
        over = np.empty(draws, dtype=np.float64)
        p1_saved = np.empty(draws, dtype=np.float64)
        p3_rec = np.empty(draws, dtype=np.float64)
        joint_rec = np.empty(draws, dtype=np.float64)
        dom = loo_total = budget_exceed = p1_revised = 0
        g = getattr(r, "grid", None)
        c_list = C_by_grid[id(g)] if g is not None else None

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
            p1_saved[draw] = 100.0 * (dec.p1 > 0).mean() if dec.p1 is not None else 0.0
            p3_rec[draw] = float(dec.info.get("p3_rec", 0))
            joint_rec[draw] = float(dec.info.get("joint_rec", 0))

            if draw < loo_draws:
                v = r.verify(S, b, dec, counts=use_C, draw_idx=draw)
                dom += int(v["dom"])
                loo_total += int(v["total"])
                budget_exceed += int(v["budget_exceed"])
                p1_revised += int(v["p1_revised"])
                if (v["dom"] or v["budget_exceed"] or v["p1_revised"]) and len(loo_errors) < 10:
                    loo_errors.append(f"{proto}/{pair}/{prompt}/{task}/{m}/d{draw}: {v}")

        series_arrays[m] = np.vstack([saved, tok, usd, over]).astype(np.float64)
        rows.append({
            "protocol": proto,
            "setting": f"{pair}/{prompt}",
            "task": task,
            "N": x.N,
            "n": n,
            "M": x.M,
            "method": m,
            "group": grp,
            "draws": draws,
            "saved": float(saved.mean()),
            "saved_sd": float(saved.std(ddof=1)),
            "calls": float(calls.mean()),
            "tok": float(tok.mean()),
            "usd_1k": float(usd.mean()),
            "E": float(E.mean()),
            "A": float(A.mean()),
            "B": float(B.mean()),
            "over": float(over.mean()),
            "p1_saved": float(p1_saved.mean()),
            "p3_rec": float(p3_rec.mean()),
            "joint_rec": float(joint_rec.mean()),
            "loo_draws": loo_draws,
            "loo_dom": int(dom),
            "loo_total": int(loo_total),
            "budget_exceed": int(budget_exceed),
            "p1_revised": int(p1_revised),
        })

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz_path, **series_arrays)
    meta = {
        "version": 1,
        "proto": proto,
        "label": f"{proto}/{pair}/{prompt}/{task}",
        "seed": BLIND_SEED,
        "draws": draws,
        "loo_draws": loo_draws,
        "locked_names": locked_names,
        "elapsed_s": time.perf_counter() - t0,
        "rows": rows,
        "loo_errors": loo_errors,
        "npz_path": str(npz_path),
        "from_ckpt": False,
    }
    ckpt_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    return meta


def _inspect_protocol_metadata() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for proto, cdir in PROTOCOL_DIRS.items():
        # Verify non-FIN files and meta files identical to original
        non_fin_diffs: list[str] = []
        meta_diffs: list[str] = []
        if proto != "original":
            orig_dir = PROTOCOL_DIRS["original"]
            for p in sorted(orig_dir.iterdir()):
                if not p.is_file():
                    continue
                is_fin = p.name.startswith("FinQA__") or p.name.startswith("FinanceBench__")
                q = cdir / p.name
                if not q.exists() or not filecmp.cmp(p, q, shallow=False):
                    if p.suffix == ".json":
                        meta_diffs.append(p.name)
                    elif not is_fin:
                        non_fin_diffs.append(p.name)

        fb_rows = [json.loads(l) for l in (cdir / "FinanceBench__Primary__P0.jsonl").read_text("utf-8").splitlines() if l.strip()]
        fq_rows = [json.loads(l) for l in (cdir / "FinQA__Primary__P0.jsonl").read_text("utf-8").splitlines() if l.strip()]
        fb_num_none = sum(1 for r in fb_rows if number(r["y_true"]) is None)
        fb_yesno_strict = sum(1 for r in fb_rows if yesno(r["y_true"]) is not None)
        fb_unparseable_ok = sum(1 for r in fb_rows if (yesno(r["y_true"]) is None and number(r["y_true"]) is None))
        fb_canon_none = sum(1 for r in fb_rows if canonical("FinanceBench", r["y_true"]) is None)
        out[proto] = {
            "non_fin_diffs_vs_orig": non_fin_diffs,
            "meta_diffs_vs_orig": meta_diffs,
            "FinanceBench_P0": {
                "N": len(fb_rows),
                "number_none": fb_num_none,
                "yesno_strict": fb_yesno_strict,
                "unparseable_by_ok": fb_unparseable_ok,
                "canonical_none": fb_canon_none,
                "E_counts": [sum(r["E1"] for r in fb_rows), sum(r["E2"] for r in fb_rows), sum(r["E3"] for r in fb_rows)],
                "A_counts": [sum(r["A1"] for r in fb_rows), sum(r["A2"] for r in fb_rows), sum(r["A3"] for r in fb_rows)],
                "B_counts": [sum(r["B1"] for r in fb_rows), sum(r["B2"] for r in fb_rows), sum(r["B3"] for r in fb_rows)],
            },
            "FinQA_P0": {
                "N": len(fq_rows),
                "E_counts": [sum(r["E1"] for r in fq_rows), sum(r["E2"] for r in fq_rows), sum(r["E3"] for r in fq_rows)],
                "A_counts": [sum(r["A1"] for r in fq_rows), sum(r["A2"] for r in fq_rows), sum(r["A3"] for r in fq_rows)],
                "B_counts": [sum(r["B1"] for r in fq_rows), sum(r["B2"] for r in fq_rows), sum(r["B3"] for r in fq_rows)],
            },
        }
    return out


def _compute_fin_bootstrap_and_table(
    all_proto_rows: dict[str, dict[tuple[str, str, str], dict[str, Any]]],
    all_proto_series: dict[str, dict[tuple[str, str, str], np.ndarray]],
    method_order: list[str],
    locked_names: list[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, DRAWS, size=(BOOT_REPS, DRAWS))

    scopes_cfg = [
        ("5-set Mean", "5-set", ("Agree_scan", "CLEAR+T+obsA+e23(0.50b)", "Scan_S5clip")),
        ("4-set Mean (excl. S2)", "4-set", ("Agree_scan", "CLEAR+T+obsA+e23(0.50b)", "Rank-Balance")),
        ("Primary/P0 (5 tasks)", "P0", ("Agree_scan", "CLEAR+T+obsA+e23(0.50b)", "Rank-Balance")),
        ("FinQA (5-set Mean)", "FQ_5", ("Agree_scan", "CLEAR+T+obsA+e23(0.50b)", "Scan_S5clip")),
        ("FinQA (4-set excl. S2)", "FQ_4", ("Agree_scan", "CLEAR+T+obsA+e23(0.50b)", "Rank-Balance")),
        ("FinQA (Primary/P0)", "FQ_P0", ("Agree_scan", "CLEAR+T+obsA+e23(0.50b)", "Rank-Balance")),
        ("FinanceBench (4-set Mean)", "FB_4", ("Agree_scan", "CLEAR+T+obsA+e23(0.50b)", "Scan_S5clip")),
        ("FinanceBench (3-set excl. S2)", "FB_3", ("Agree_scan", "CLEAR+T+obsA+e23(0.50b)", "Rank-Balance")),
        ("FinanceBench (Primary/P0)", "FB_P0", ("Agree_scan", "CLEAR+T+obsA+e23(0.50b)", "Rank-Balance")),
    ]

    def _scope_avg_arr(src: dict[tuple[str, str, str], np.ndarray], method: str, skey: str) -> np.ndarray | None:
        if skey == "5-set":
            vals = []
            for pair, prompt in SETTINGS:
                st = f"{pair}/{prompt}"
                ts = tasks_for_setting(prompt)
                arrs = [src[(st, t, method)] for t in ts if (st, t, method) in src]
                if len(arrs) != len(ts):
                    return None
                vals.append(np.mean(arrs, axis=0))
            return np.mean(vals, axis=0)
        if skey == "4-set":
            vals = []
            for st in SET4_NAMES:
                prompt = st.split("/")[1]
                ts = tasks_for_setting(prompt)
                arrs = [src[(st, t, method)] for t in ts if (st, t, method) in src]
                if len(arrs) != len(ts):
                    return None
                vals.append(np.mean(arrs, axis=0))
            return np.mean(vals, axis=0)
        if skey == "P0":
            arrs = [src[("Primary/P0", t, method)] for t in tasks_for_setting("P0") if ("Primary/P0", t, method) in src]
            return np.mean(arrs, axis=0) if len(arrs) == 5 else None
        if skey == "FQ_5":
            arrs = [src[(st, "FinQA", method)] for st in SETTING_NAMES if (st, "FinQA", method) in src]
            return np.mean(arrs, axis=0) if len(arrs) == 5 else None
        if skey == "FQ_4":
            arrs = [src[(st, "FinQA", method)] for st in SET4_NAMES if (st, "FinQA", method) in src]
            return np.mean(arrs, axis=0) if len(arrs) == 4 else None
        if skey == "FQ_P0":
            return src.get(("Primary/P0", "FinQA", method))
        if skey == "FB_4":
            arrs = [src[(st, "FinanceBench", method)] for st in SETTING_NAMES if (st, "FinanceBench", method) in src]
            return np.mean(arrs, axis=0) if len(arrs) == 4 else None
        if skey == "FB_3":
            arrs = [src[(st, "FinanceBench", method)] for st in FB_SET3_NAMES if (st, "FinanceBench", method) in src]
            return np.mean(arrs, axis=0) if len(arrs) == 3 else None
        if skey == "FB_P0":
            return src.get(("Primary/P0", "FinanceBench", method))
        raise ValueError(skey)

    def _scope_scalar(rmap: dict[tuple[str, str, str], dict[str, Any]], method: str, skey: str) -> dict[str, float] | None:
        fields = ("saved", "tok", "usd_1k", "calls", "E", "A", "B", "over", "p1_saved", "p3_rec", "joint_rec")

        def _collect_lists(rs: list[dict[str, Any]]) -> dict[str, float]:
            out_d = {f: float(np.mean([r[f] for r in rs])) for f in fields}
            return out_d

        if skey in ("5-set", "4-set"):
            st_list = SETTING_NAMES if skey == "5-set" else SET4_NAMES
            per_st = []
            fin_dom = 0
            fin_tot = 0
            for st in st_list:
                prompt = st.split("/")[1]
                ts = tasks_for_setting(prompt)
                rs = [rmap[(st, t, method)] for t in ts if (st, t, method) in rmap]
                if len(rs) != len(ts):
                    return None
                per_st.append(_collect_lists(rs))
                for t, r in zip(ts, rs, strict=True):
                    if t in FIN:
                        fin_dom += int(r.get("loo_dom", 0))
                        fin_tot += int(r.get("loo_total", 0))
            res = {f: float(np.mean([d[f] for d in per_st])) for f in fields}
            res["fin_loo_dom"] = float(fin_dom)
            res["fin_loo_total"] = float(fin_tot)
            return res

        if skey == "P0":
            ts = tasks_for_setting("P0")
            rs = [rmap[("Primary/P0", t, method)] for t in ts if ("Primary/P0", t, method) in rmap]
            if len(rs) != 5:
                return None
            res = _collect_lists(rs)
            res["fin_loo_dom"] = float(sum(r.get("loo_dom", 0) for t, r in zip(ts, rs, strict=True) if t in FIN))
            res["fin_loo_total"] = float(sum(r.get("loo_total", 0) for t, r in zip(ts, rs, strict=True) if t in FIN))
            return res

        if skey in ("FQ_5", "FQ_4", "FQ_P0"):
            sts = SETTING_NAMES if skey == "FQ_5" else (SET4_NAMES if skey == "FQ_4" else ("Primary/P0",))
            rs = [rmap[(st, "FinQA", method)] for st in sts if (st, "FinQA", method) in rmap]
            if len(rs) != len(sts):
                return None
            res = _collect_lists(rs)
            res["fin_loo_dom"] = float(sum(r.get("loo_dom", 0) for r in rs))
            res["fin_loo_total"] = float(sum(r.get("loo_total", 0) for r in rs))
            return res

        if skey in ("FB_4", "FB_3", "FB_P0"):
            sts = tuple(st for st in SETTING_NAMES if st != "Primary/P2") if skey == "FB_4" else (FB_SET3_NAMES if skey == "FB_3" else ("Primary/P0",))
            rs = [rmap[(st, "FinanceBench", method)] for st in sts if (st, "FinanceBench", method) in rmap]
            if len(rs) != len(sts):
                return None
            res = _collect_lists(rs)
            res["fin_loo_dom"] = float(sum(r.get("loo_dom", 0) for r in rs))
            res["fin_loo_total"] = float(sum(r.get("loo_total", 0) for r in rs))
            return res
        raise ValueError(skey)

    table_rows: list[dict[str, Any]] = []
    ci_rows: list[dict[str, Any]] = []
    metric_names = ("dSaved", "dTok", "dUSD_1k", "dOver")

    # Compute bootstrap CIs per protocol
    ci_lookup: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for proto in ("original", "numeric", "extended"):
        s_map = all_proto_series[proto]
        # Precompute bootstrap means per (st, t, m) -> (4, BOOT_REPS)
        boot_task: dict[tuple[str, str, str], np.ndarray] = {}
        point_task: dict[tuple[str, str, str], np.ndarray] = {}
        for k, arr in s_map.items():
            out = np.empty((4, BOOT_REPS), dtype=np.float64)
            for mi in range(4):
                out[mi] = arr[mi, idx].mean(axis=1)
            boot_task[k] = out
            point_task[k] = arr.mean(axis=1)

        for scope_label, skey, refs in scopes_cfg:
            for m in locked_names:
                bm = _scope_avg_arr(boot_task, m, skey)
                pm = _scope_avg_arr(point_task, m, skey)
                if bm is None or pm is None:
                    continue
                for ref in refs:
                    br = _scope_avg_arr(boot_task, ref, skey)
                    pr = _scope_avg_arr(point_task, ref, skey)
                    if br is None or pr is None:
                        continue
                    diff_b = bm - br
                    diff_p = pm - pr
                    ci_rec: dict[str, Any] = {
                        "protocol": proto,
                        "scope": scope_label,
                        "scope_key": skey,
                        "method": m,
                        "ref": ref,
                        "reps": BOOT_REPS,
                        "boot_seed": BOOT_SEED,
                    }
                    for mi, mn in enumerate(metric_names):
                        lo, hi = np.quantile(diff_b[mi], [0.025, 0.975])
                        ci_rec[f"{mn}_mean"] = float(diff_p[mi])
                        ci_rec[f"{mn}_lo"] = float(lo)
                        ci_rec[f"{mn}_hi"] = float(hi)
                        ci_rec[f"{mn}_sig"] = "+" if lo > 0 else ("-" if hi < 0 else "ns")
                    ci_rows.append(ci_rec)
                    ci_lookup[(proto, skey, m, ref)] = ci_rec

    # Build unified fin_protocols_2027_500.csv rows (protocol x scope x method)
    orig_rmap = all_proto_rows["original"]
    for proto in ("original", "numeric", "extended"):
        rmap = all_proto_rows[proto]
        for scope_label, skey, _ in scopes_cfg:
            for m in method_order:
                cur = _scope_scalar(rmap, m, skey)
                if cur is None:
                    continue
                base_o = _scope_scalar(orig_rmap, m, skey)
                row: dict[str, Any] = {
                    "protocol": proto,
                    "scope": scope_label,
                    "method": m,
                    "is_locked": m in locked_names,
                    "saved": cur["saved"],
                    "d_saved_vs_orig": cur["saved"] - base_o["saved"],
                    "tok": cur["tok"],
                    "d_tok_vs_orig": cur["tok"] - base_o["tok"],
                    "usd_1k": cur["usd_1k"],
                    "calls": cur["calls"],
                    "E": cur["E"],
                    "A": cur["A"],
                    "B": cur["B"],
                    "over": cur["over"],
                    "d_E_vs_orig": cur["E"] - base_o["E"],
                    "d_B_vs_orig": cur["B"] - base_o["B"],
                    "p1_saved": cur["p1_saved"],
                    "p3_rec": cur["p3_rec"],
                    "joint_rec": cur["joint_rec"],
                    "fin_loo_dom": int(cur["fin_loo_dom"]),
                    "fin_loo_total": int(cur["fin_loo_total"]),
                }
                for tag, ref_name in (
                    ("agr", "Agree_scan"),
                    ("e23", "CLEAR+T+obsA+e23(0.50b)"),
                    ("rb", "Rank-Balance"),
                    ("s5c", "Scan_S5clip"),
                ):
                    ci = ci_lookup.get((proto, skey, m, ref_name))
                    if ci is not None:
                        row[f"dSaved_vs_{tag}"] = ci["dSaved_mean"]
                        row[f"dSaved_vs_{tag}_lo"] = ci["dSaved_lo"]
                        row[f"dSaved_vs_{tag}_hi"] = ci["dSaved_hi"]
                        row[f"dSaved_vs_{tag}_sig"] = ci["dSaved_sig"]
                        row[f"dTok_vs_{tag}"] = ci["dTok_mean"]
                        row[f"dUSD_vs_{tag}"] = ci["dUSD_1k_mean"]
                        row[f"dOver_vs_{tag}"] = ci["dOver_mean"]
                    else:
                        row[f"dSaved_vs_{tag}"] = ""
                        row[f"dSaved_vs_{tag}_lo"] = ""
                        row[f"dSaved_vs_{tag}_hi"] = ""
                        row[f"dSaved_vs_{tag}_sig"] = ""
                        row[f"dTok_vs_{tag}"] = ""
                        row[f"dUSD_vs_{tag}"] = ""
                        row[f"dOver_vs_{tag}"] = ""
                table_rows.append(row)

    # Also add exact per-(setting, task) rows for FIN so nothing is lost? No, keep fin_protocols_2027_500.csv clean
    # and save per-task FIN results inside ckpt/fin_by_task.json (and CI JSON in ckpt/fin_bootstrap_ci.json).
    return table_rows, ci_rows


# ---------------------------------------------------------------------------
# Part C: Primary (P0) 4-task (excl. FinanceBench) & 24-pair transparency table
# ---------------------------------------------------------------------------

def build_p0_4task_ref() -> tuple[list[dict[str, Any]], dict[str, float]]:
    sum_rows = _csv_read(STAGEC_DIR / "summary_500.csv")
    bt_rows = _csv_read(STAGEC_DIR / "by_task_500.csv")

    bt_map: dict[tuple[str, str, str], dict[str, str]] = {}
    for r in bt_rows:
        bt_map[(r["setting"], r["task"], r["method"])] = r

    max_p0_diff = 0.0
    max_p2_diff = 0.0
    max_5s_diff = 0.0
    out: list[dict[str, Any]] = []

    for sr in sum_rows:
        m = sr["method"]
        grp = sr["group"]
        p0_all = [bt_map[("Primary/P0", t, m)] for t in TASKS]
        p0_4 = [bt_map[("Primary/P0", t, m)] for t in P0_4TASKS]
        p2_4 = [bt_map[("Primary/P2", t, m)] for t in P0_4TASKS]

        p0_5_sv = float(np.mean([float(r["saved"]) for r in p0_all]))
        p0_5_tk = float(np.mean([float(r["tok"]) for r in p0_all]))
        p0_5_u = float(np.mean([float(r["usd_1k"]) for r in p0_all]))

        p0_4_sv = float(np.mean([float(r["saved"]) for r in p0_4]))
        p0_4_tk = float(np.mean([float(r["tok"]) for r in p0_4]))
        p0_4_u = float(np.mean([float(r["usd_1k"]) for r in p0_4]))
        p0_4_c = float(np.mean([float(r["calls"]) for r in p0_4]))
        p0_4_E = float(np.mean([float(r["E"]) for r in p0_4]))
        p0_4_A = float(np.mean([float(r["A"]) for r in p0_4]))
        p0_4_B = float(np.mean([float(r["B"]) for r in p0_4]))
        p0_4_ov = float(np.mean([float(r["over"]) for r in p0_4]))

        p2_4_sv = float(np.mean([float(r["saved"]) for r in p2_4]))
        p2_4_tk = float(np.mean([float(r["tok"]) for r in p2_4]))
        p2_4_u = float(np.mean([float(r["usd_1k"]) for r in p2_4]))
        p2_4_c = float(np.mean([float(r["calls"]) for r in p2_4]))
        p2_4_E = float(np.mean([float(r["E"]) for r in p2_4]))
        p2_4_A = float(np.mean([float(r["A"]) for r in p2_4]))
        p2_4_B = float(np.mean([float(r["B"]) for r in p2_4]))
        p2_4_ov = float(np.mean([float(r["over"]) for r in p2_4]))

        avail_pairs = [
            bt_map[(f"{p}/{pr}", t, m)]
            for p, pr in SETTINGS
            for t in tasks_for_setting(pr)
            if (f"{p}/{pr}", t, m) in bt_map
        ]
        n_pairs = len(avail_pairs)
        av_sv = float(np.mean([float(r["saved"]) for r in avail_pairs]))
        av_tk = float(np.mean([float(r["tok"]) for r in avail_pairs]))
        av_u = float(np.mean([float(r["usd_1k"]) for r in avail_pairs]))
        av_c = float(np.mean([float(r["calls"]) for r in avail_pairs]))
        av_E = float(np.mean([float(r["E"]) for r in avail_pairs]))
        av_A = float(np.mean([float(r["A"]) for r in avail_pairs]))
        av_B = float(np.mean([float(r["B"]) for r in avail_pairs]))
        av_ov = float(np.mean([float(r["over"]) for r in avail_pairs]))

        max_p0_diff = max(max_p0_diff, abs(p0_5_sv - float(sr["P0"])))
        max_p2_diff = max(max_p2_diff, abs(p2_4_sv - float(sr["P2"])))
        m5_sv = float(sr["mean_saved"])
        m5_tk = float(sr["tok_pct"])
        m5_u = float(sr["mean_usd"])
        max_5s_diff = max(
            max_5s_diff,
            abs(
                float(np.mean([
                    np.mean([float(bt_map[(f"{p}/{pr}", t, m)]["saved"]) for t in tasks_for_setting(pr)])
                    for p, pr in SETTINGS
                    if all((f"{p}/{pr}", t, m) in bt_map for t in tasks_for_setting(pr))
                ])) - m5_sv
            ),
        )

        is_24 = n_pairs == 24
        out.append({
            "method": m,
            "group": grp,
            "settings": int(sr["settings"]),
            "n_pairs": n_pairs,
            "P0_5task_saved": p0_5_sv,
            "P0_5task_tok": p0_5_tk,
            "P0_5task_usd": p0_5_u,
            "P0_4task_saved": p0_4_sv,
            "P0_4task_tok": p0_4_tk,
            "P0_4task_usd": p0_4_u,
            "P0_4task_calls": p0_4_c,
            "P0_4task_E": p0_4_E,
            "P0_4task_A": p0_4_A,
            "P0_4task_B": p0_4_B,
            "P0_4task_over": p0_4_ov,
            "P2_4task_saved": p2_4_sv,
            "P2_4task_tok": p2_4_tk,
            "P2_4task_usd": p2_4_u,
            "P2_4task_calls": p2_4_c,
            "P2_4task_E": p2_4_E,
            "P2_4task_A": p2_4_A,
            "P2_4task_B": p2_4_B,
            "P2_4task_over": p2_4_ov,
            "d_P2_minus_P0_4task_saved": p2_4_sv - p0_4_sv,
            "d_P2_minus_P0_4task_tok": p2_4_tk - p0_4_tk,
            "d_P2_minus_P0_4task_usd": p2_4_u - p0_4_u,
            "mean_5set_saved": m5_sv,
            "mean_5set_tok": m5_tk,
            "mean_5set_usd": m5_u,
            "mean_24pair_saved": av_sv if is_24 else float("nan"),
            "mean_24pair_tok": av_tk if is_24 else float("nan"),
            "mean_24pair_usd": av_u if is_24 else float("nan"),
            "mean_24pair_calls": av_c if is_24 else float("nan"),
            "mean_24pair_E": av_E if is_24 else float("nan"),
            "mean_24pair_A": av_A if is_24 else float("nan"),
            "mean_24pair_B": av_B if is_24 else float("nan"),
            "mean_24pair_over": av_ov if is_24 else float("nan"),
            "d_24pair_minus_5set_saved": (av_sv - m5_sv) if is_24 else float("nan"),
            "mean_avail_pairs_saved": av_sv,
            "mean_avail_pairs_tok": av_tk,
            "mean_avail_pairs_usd": av_u,
        })

    checks = {
        "max_abs_diff_P0_5task_vs_summary": float(max_p0_diff),
        "max_abs_diff_P2_4task_vs_summary": float(max_p2_diff),
        "max_abs_diff_5set_vs_summary": float(max_5s_diff),
    }
    return out, checks


# ---------------------------------------------------------------------------
# Report writer (Chinese UTF-8)
# ---------------------------------------------------------------------------

def _write_report(
    *,
    elapsed_total: float,
    elapsed_a: float,
    elapsed_b: float,
    elapsed_boot: float,
    part_a_summary: list[dict[str, Any]],
    fin_table: list[dict[str, Any]],
    fin_ci: list[dict[str, Any]],
    p0_4_rows: list[dict[str, Any]],
    safety_v3: dict[str, Any],
    locked_names: list[str],
    fin_method_order: list[str],
) -> None:
    lines = [
        "# Stage C v3 Upgrade Step 1 报告：纯 `seed=2027` 统一消融 + `numeric`/`extended` 金融判分敏感性 + `P0` 4 任务/24-pair 对照",
        "",
        f"- **审计流**：全部主表与消融均采用与 `stageC_final_blind.py` 完全一致的 **`seed=2027`（500 draws × 5 settings）** 审计流（`np.random.default_rng(2027).permutation(N)[:n]`），消除 `2026` 与 `2027` 混用；独立 LOO 审计均为 **`10 draws/task`**。",
        f"- **运行耗时**：总耗时 **`{elapsed_total:.1f}s`**（Part A 统一消融 `{elapsed_a:.1f}s`；Part B `numeric`/`extended` FIN 重算 `{elapsed_b:.1f}s`；Paired Bootstrap `{elapsed_boot:.1f}s`；`workers={WORKERS}`）。",
        "",
        "## 0. 一致性与安全核验摘要（`safety_v3.json`）",
        "",
        f"- **`Agree_scan` 对 `stageC/summary_500.csv` 最大绝对误差**：`{safety_v3['parity_checks']['partA_Agree_scan_max_abs_diff']:.2e}`",
        f"- **`CLEAR+T+obsA+e23(0.50b)` 对 `stageC/summary_500.csv` 最大绝对误差**：`{safety_v3['parity_checks']['partA_TightCLEAR_max_abs_diff']:.2e}`",
        f"- **`Order-Scan (Agree+C5)` 对 `Agree_scan` 最大绝对误差**：`{safety_v3['parity_checks']['partA_AgreeC5_vs_Agree_max_abs_diff']:.2e}`",
        f"- **`stageC/safety_500.json` LOO 校验数核验**：5 个锁定配方 = **`{safety_v3['stageC_loo_verification']['locked5_total']:,}`**（预期 `4,634,500`，`dom={safety_v3['stageC_loo_verification']['locked5_dom']}`）；全部 10 个 LOO 审计方法 = **`{safety_v3['stageC_loo_verification']['all10_total']:,}`**（预期 `9,082,500`，`dom={safety_v3['stageC_loo_verification']['all10_dom']}`）。",
        f"- **Part A 非 `F1a` 全部方法 LOO**：总检查 **`{safety_v3['partA_loo']['non_f1a_total_checks']:,}`** 次，`dom={safety_v3['partA_loo']['non_f1a_dom']}`，`budget_exceed={safety_v3['partA_loo']['non_f1a_budget_exceed']}`，`p1_revised={safety_v3['partA_loo']['non_f1a_p1_revised']}` — **{'PASS' if safety_v3['partA_loo']['non_f1a_pass'] else 'FAIL'}**。",
        f"- **`F1a_conflict_reuse`（`seed=2027, 10 draws/task`）**：**`dom={safety_v3['partA_loo']['f1a_dom']}/{safety_v3['partA_loo']['f1a_total']:,}`**；首个反例：`{json.dumps(safety_v3['partA_loo']['f1a_first_counterexample'], ensure_ascii=False)}`。",
        f"- **Part B `numeric` & `extended` FIN 重算 LOO**：`numeric dom={safety_v3['partB_loo']['numeric_dom']}/{safety_v3['partB_loo']['numeric_total']:,}`，`extended dom={safety_v3['partB_loo']['extended_dom']}/{safety_v3['partB_loo']['extended_total']:,}`，`budget_exceed={safety_v3['partB_loo']['budget_exceed']}`，`p1_revised={safety_v3['partB_loo']['p1_revised']}` — **{'PASS' if safety_v3['partB_loo']['pass'] else 'FAIL'}**。",
        f"- **Part B 非 FIN 缓存一致性与 `stageC/ckpt/*.npz` 校验**：非 FIN 与元数据差异 = `{safety_v3['fin_protocol_metadata']['numeric']['non_fin_diffs_vs_orig']}` / `{safety_v3['fin_protocol_metadata']['extended']['non_fin_diffs_vs_orig']}`，`stageC` npz 均值最大误差 = `{safety_v3['parity_checks']['partB_nonfin_npz_max_abs_diff']:.2e}`。",
        f"- **Part C `stageC/by_task_500.csv` 复核**：`P0_5task` 最大误差 `{safety_v3['parity_checks']['partC_max_diff']['max_abs_diff_P0_5task_vs_summary']:.2e}`，`P2_4task` 最大误差 `{safety_v3['parity_checks']['partC_max_diff']['max_abs_diff_P2_4task_vs_summary']:.2e}`，`5-set` 最大误差 `{safety_v3['parity_checks']['partC_max_diff']['max_abs_diff_5set_vs_summary']:.2e}`。",
        "",
        "## 1. Part A：纯 `seed=2027`（500 draws × 5 settings）统一消融主表",
        "",
    ]

    comp_titles = (
        ("C1_Ranking", "1.1 Component 1 — 排序规则（全晚 `Order-Scan`，零 Pass-1 窗口）"),
        ("C2_Window", "1.2 Component 2 — Pass-1 窗口几何与比例预算（固定 Pass-2=`Agree+C5` 隔离纯 Pass-1 效应）"),
        ("C3_Recovery", "1.3 Component 3 — Pass-3 回收、Joint 释放与安全性"),
        ("C4_MonoGate", "1.4 Component 4 — 单调 `Mono-Gate` vs 非单调 `CLEAR`"),
    )
    for comp_key, comp_title in comp_titles:
        lines += [
            f"### {comp_title}",
            "",
            "| Method | Label | Mean | P0 | S2 | Tok% | $/1k | P1Sav% | P1Conf% | Conf/Set | P3/Loc | JRec | ExtraCalls | Over% | LOO dom |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :-: |",
        ]
        for r in part_a_summary:
            if r["component"] != comp_key:
                continue
            lines.append(
                f"| `{r['method']}` | {r['label']} | {r['mean_saved']:.2f} | {r['P0']:.2f} | {r['S2']:.2f} | "
                f"{r['tok_pct']:.2f} | {r['mean_usd']:.3f} | {r['p1_saved']:.2f} | {r['p1_conf']:.2f} | "
                f"{r['p1_conf_per_setting']:.2f} | {r['local_rec']:.1f} | {r['joint_rec']:.2f} | "
                f"{r['extra_calls']:.2f} | {r['over_pct']:.2f} | {r['loo_dom']} |"
            )
        lines.append("")

    # Also print compact C0_Ref line
    c0 = next(r for r in part_a_summary if r["method"] == "CLEAR+T+obsA+e23(0.50b)")
    lines += [
        f"> 注：Stage C 基准 `CLEAR+T+obsA+e23(0.50b)`（`use_obsAB_ag=False`）同流复核：`Mean={c0['mean_saved']:.2f}%`, `P0={c0['P0']:.2f}%`, `S2={c0['S2']:.2f}%`, `Tok%={c0['tok_pct']:.2f}%`, `$/1k={c0['mean_usd']:.3f}`, `P1Sav%={c0['p1_saved']:.2f}%`, `Over%={c0['over_pct']:.2f}%`, `LOO dom={c0['loo_dom']}`。",
        "",
        "## 2. Part B：`numeric` 与 `extended` 金融判分协议敏感性（`seed=2027, 500 draws`）",
        "",
        "### 2.1 `crc_fixed` 金融参考协议核验（`Primary/P0`）",
        "",
        "| Protocol | FB `number()=None` | FB `yesno()=None & number()=None` | FB `canonical()=None` | FB `E1/E2/E3` | FB `B1/B2/B3` | FinQA `E1/E2/E3` | FinQA `B1/B2/B3` |",
        "| :--- | ---: | ---: | ---: | :---: | :---: | :---: | :---: |",
    ]
    for proto in ("original", "numeric", "extended"):
        md = safety_v3["fin_protocol_metadata"][proto]
        fb = md["FinanceBench_P0"]
        fq = md["FinQA_P0"]
        lines.append(
            f"| `{proto}` | {fb['number_none']}/{fb['N']} | {fb['unparseable_by_ok']}/{fb['N']} | {fb['canonical_none']}/{fb['N']} | "
            f"{fb['E_counts'][0]}/{fb['E_counts'][1]}/{fb['E_counts'][2]} | {fb['B_counts'][0]}/{fb['B_counts'][1]}/{fb['B_counts'][2]} | "
            f"{fq['E_counts'][0]}/{fq['E_counts'][1]}/{fq['E_counts'][2]} | {fq['B_counts'][0]}/{fq['B_counts'][1]}/{fq['B_counts'][2]} |"
        )
    fb_o = safety_v3["fin_protocol_metadata"]["original"]["FinanceBench_P0"]
    fb_n = safety_v3["fin_protocol_metadata"]["numeric"]["FinanceBench_P0"]
    fb_e = safety_v3["fin_protocol_metadata"]["extended"]["FinanceBench_P0"]
    lines += [
        "",
        f"> 说明：`src/scoring.py::ok()` 仅在 `yesno(y_true)`（精确 `yes`/`no`）或 `number(y_true)` 成功解析时判定可比，否则直接判错；因此 `original` 的 FinanceBench 有 `{fb_o['number_none']}/150` 条 `number()=None`、`{fb_o['unparseable_by_ok']}/150` 条既非精确 `yes`/`no` 也非可解析数值（含 36 条带长解释的 `Yes,.../No,...` 句式，而 `canonical()=None` 为 `{fb_o['canonical_none']}/150`）。`numeric` 修复了 11 条 FinanceBench 数值参考（`Primary/P0` `E3` 从 {fb_o['E_counts'][2]} 降至 {fb_n['E_counts'][2]}，`E2` 从 {fb_o['E_counts'][1]} 降至 {fb_n['E_counts'][1]}）和 19 条 FinQA 百分比缩放参考；`extended` 在 `numeric` 基础上将 36 条双评委一致的 FinanceBench `yes/no` 答案规范化为纯 `yes`/`no`（`unparseable_by_ok` 从 {fb_o['unparseable_by_ok']}→{fb_n['unparseable_by_ok']}→{fb_e['unparseable_by_ok']}，`yesno_strict` 从 {fb_o['yesno_strict']}→{fb_n['yesno_strict']}→{fb_e['yesno_strict']}，`number()=None` 从 {fb_o['number_none']}→{fb_n['number_none']}→{fb_e['number_none']}），`FinanceBench/Primary/P0` `E3` 进一步从 {fb_n['E_counts'][2]} 降至 {fb_e['E_counts'][2]}。",
        "",
    ]

    fm_map = {(r["protocol"], r["scope"], r["method"]): r for r in fin_table}
    for scope_label in ("5-set Mean", "Primary/P0 (5 tasks)", "FinQA (5-set Mean)", "FinanceBench (4-set Mean)", "FinanceBench (Primary/P0)"):
        lines += [
            f"### 2.2 `{scope_label}` — `original` vs `numeric` vs `extended`",
            "",
            "| Method | orig Saved/Tok | num Saved/Tok (Δorig) | ext Saved/Tok (Δorig) | orig E/B | num E/B | ext E/B | num/ext LOO dom |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :-: |",
        ]
        for m in fin_method_order:
            ro = fm_map.get(("original", scope_label, m))
            rn = fm_map.get(("numeric", scope_label, m))
            re_ = fm_map.get(("extended", scope_label, m))
            if not (ro and rn and re_):
                continue
            lines.append(
                f"| `{m}` | {ro['saved']:.2f}/{ro['tok']:.2f} | "
                f"{rn['saved']:.2f}/{rn['tok']:.2f} ({rn['d_saved_vs_orig']:+.2f}) | "
                f"{re_['saved']:.2f}/{re_['tok']:.2f} ({re_['d_saved_vs_orig']:+.2f}) | "
                f"{ro['E']:.2f}/{ro['B']:.2f} | {rn['E']:.2f}/{rn['B']:.2f} | {re_['E']:.2f}/{re_['B']:.2f} | "
                f"{rn['fin_loo_dom']}/{re_['fin_loo_dom']} |"
            )
        lines.append("")

    # Paired Bootstrap CIs for 5 locked methods on numeric and extended
    ci_map = {(r["protocol"], r["scope"], r["method"], r["ref"]): r for r in fin_ci}
    for proto in ("numeric", "extended"):
        lines += [
            f"### 2.3 `{proto}` Paired 95% Bootstrap CI（`2000 reps`, `rng=2027999`）",
            "",
            "| Scope | Locked Recipe | Ref | ΔSaved% [lo, hi] | Sig | ΔTok% [lo, hi] | Δ$/1k |",
            "| :--- | :--- | :--- | :---: | :-: | :---: | ---: |",
        ]
        for scope_label, refs in (
            ("5-set Mean", ("Agree_scan", "CLEAR+T+obsA+e23(0.50b)")),
            ("Primary/P0 (5 tasks)", ("Agree_scan", "CLEAR+T+obsA+e23(0.50b)", "Rank-Balance")),
            ("4-set Mean (excl. S2)", ("Rank-Balance",)),
            ("FinQA (5-set Mean)", ("Agree_scan", "CLEAR+T+obsA+e23(0.50b)")),
            ("FinQA (4-set excl. S2)", ("Rank-Balance",)),
            ("FinanceBench (4-set Mean)", ("Agree_scan", "CLEAR+T+obsA+e23(0.50b)")),
            ("FinanceBench (3-set excl. S2)", ("Rank-Balance",)),
        ):
            for m in locked_names:
                for ref in refs:
                    c = ci_map.get((proto, scope_label, m, ref))
                    if c is None:
                        continue
                    lines.append(
                        f"| {scope_label} | `{m}` | `{ref}` | "
                        f"{c['dSaved_mean']:+.2f} [{c['dSaved_lo']:+.2f}, {c['dSaved_hi']:+.2f}] | {c['dSaved_sig']} | "
                        f"{c['dTok_mean']:+.2f} [{c['dTok_lo']:+.2f}, {c['dTok_hi']:+.2f}] | {c['dUSD_1k_mean']:+.3f} |"
                    )
        lines.append("")

    # Part C table
    lines += [
        "## 3. Part C：`Primary (P0)` 4 任务均值（excl. FinanceBench）与 `24-pair` 等权均值对照表",
        "",
        "| Method | nPairs | P0 (5-task) Saved/Tok/$ | P0 (4-task excl. FB) Saved/Tok/$ | P2 (4-task) Saved/Tok/$ | Δ(P2 − P0_4t) Saved | 5-set Mean Saved/Tok/$ | 24-pair (or 19-pair*) Saved/Tok/$ |",
        "| :--- | :-: | :---: | :---: | :---: | ---: | :---: | :---: |",
    ]
    for r in p0_4_rows:
        star = "" if r["n_pairs"] == 24 else "*"
        lines.append(
            f"| `{r['method']}` | {r['n_pairs']} | "
            f"{r['P0_5task_saved']:.2f}/{r['P0_5task_tok']:.2f}/{r['P0_5task_usd']:.3f} | "
            f"{r['P0_4task_saved']:.2f}/{r['P0_4task_tok']:.2f}/{r['P0_4task_usd']:.3f} | "
            f"{r['P2_4task_saved']:.2f}/{r['P2_4task_tok']:.2f}/{r['P2_4task_usd']:.3f} | "
            f"{r['d_P2_minus_P0_4task_saved']:+.2f} | "
            f"{r['mean_5set_saved']:.2f}/{r['mean_5set_tok']:.2f}/{r['mean_5set_usd']:.3f} | "
            f"{r['mean_avail_pairs_saved']:.2f}/{r['mean_avail_pairs_tok']:.2f}/{r['mean_avail_pairs_usd']:.3f}{star} |"
        )
    lines += [
        "",
        "> `*` 注：`Rank-Balance` 与 `Balance scan` 仅支持 3 阶段设置（跳过 `SwapS2`），共 `19` 个 `(setting, task)` 组合；在 `p0_4task_ref.csv` 中其 `mean_24pair_*` 列显式置 `NaN`，`mean_avail_pairs_*` 列给出精确 19-pair 均值。其余 16 个方法均为完整 `24` 个 `(setting, task)` 组合。",
        "",
    ]

    (OUT_DIR / "report.md").write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ensure_extracted()

    locked = json.loads(LOCKED_PATH.read_text("utf-8"))
    locked_entries = locked["recipes"]
    locked_names = [e["method"] for e in locked_entries]
    print(f"[v3] Locked recipes ({len(locked_names)}): {locked_names}", flush=True)

    # Check protocol metadata & file integrity
    proto_meta = _inspect_protocol_metadata()
    for p in ("numeric", "extended"):
        assert not proto_meta[p]["non_fin_diffs_vs_orig"], f"Unexpected non-FIN diff in {p}: {proto_meta[p]['non_fin_diffs_vs_orig']}"
        assert not proto_meta[p]["meta_diffs_vs_orig"], f"Unexpected meta diff in {p}: {proto_meta[p]['meta_diffs_vs_orig']}"
    print("[v3] Protocol metadata verified (non-FIN & meta files bit-identical across original/numeric/extended).", flush=True)

    # ------------------------------------------------------------------
    # Part A: Unified seed=2027 ablation (24 jobs, workers=10)
    # ------------------------------------------------------------------
    t_a = time.perf_counter()
    jobs_a = [
        (str(CKPT_DIR / f"partA__{pair}__{prompt}__{task}.json"), pair, prompt, task, DRAWS, LOO_DRAWS)
        for pair, prompt in SETTINGS
        for task in tasks_for_setting(prompt)
    ]
    print(f"[v3][Part A] Running {len(jobs_a)} jobs x {len(_part_a_catalog())} methods x {DRAWS} draws (LOO={LOO_DRAWS}, workers={WORKERS})...", flush=True)
    part_a_by_task: list[dict[str, Any]] = []
    f1a_first_ex: dict[str, Any] | None = None
    non_f1a_first_ex: dict[str, dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for res in pool.map(_eval_part_a_job, jobs_a):
            part_a_by_task.extend(res["rows"])
            for m_k, ex in res["first_counterexamples"].items():
                if m_k == "F1a_conflict_reuse":
                    if f1a_first_ex is None:
                        f1a_first_ex = ex
                elif m_k not in non_f1a_first_ex:
                    non_f1a_first_ex[m_k] = ex
            tag = "CKPT" if res.get("from_ckpt") else f"{res['elapsed_s']:.1f}s"
            print(f"  [Part A] {res['label']:<28s} ({tag})", flush=True)
    elapsed_a = time.perf_counter() - t_a
    part_a_summary = _aggregate_part_a(part_a_by_task)

    # Verify exact parity vs stageC/summary_500.csv for Agree_scan and CLEAR+T+obsA+e23(0.50b)
    sc_sum = {r["method"]: r for r in _csv_read(STAGEC_DIR / "summary_500.csv")}
    pa_map = {r["method"]: r for r in part_a_summary}
    parity_fields = ("mean_saved", "mean_micro", "P0", "S1", "S2", "P1", "P2", "tok_pct", "P0_tok", "P0_usd", "mean_usd", "E", "A", "B", "over_pct")

    def _max_diff_vs_sc(m: str) -> float:
        return max(abs(pa_map[m][k] - float(sc_sum[m][k])) for k in parity_fields)

    diff_agr = _max_diff_vs_sc("Agree_scan")
    diff_e23 = _max_diff_vs_sc("CLEAR+T+obsA+e23(0.50b)")
    diff_s5z = _max_diff_vs_sc("Scan_S5zero")
    diff_s5c = _max_diff_vs_sc("Scan_S5clip")
    diff_s5z_gr = _max_diff_vs_sc("Scan_S5zero_GR")
    diff_s5c_gr = _max_diff_vs_sc("Scan_S5clip_GR")
    diff_agrc5_vs_agr = max(abs(pa_map["Order-Scan (Agree+C5)"][k] - pa_map["Agree_scan"][k]) for k in parity_fields)
    print(
        f"[v3][Part A] Done in {elapsed_a:.1f}s | parity vs stageC: "
        f"Agree_scan={diff_agr:.2e}, Tight-CLEAR={diff_e23:.2e}, "
        f"S5zero={diff_s5z:.2e}, S5clip={diff_s5c:.2e}, S5zero_GR={diff_s5z_gr:.2e}, S5clip_GR={diff_s5c_gr:.2e}, "
        f"AgreeC5_vs_Agree={diff_agrc5_vs_agr:.2e}",
        flush=True,
    )

    _csv_write(OUT_DIR / "ablation_2027_500.csv", part_a_summary)
    _csv_write(OUT_DIR / "ablation_2027_by_task.csv", part_a_by_task)

    # ------------------------------------------------------------------
    # Part B: numeric & extended FIN sensitivity (18 FIN jobs, workers=10)
    # ------------------------------------------------------------------
    t_b = time.perf_counter()
    fin_method_order = [*FIN_BASE_METHODS, *locked_names]
    jobs_b = [
        (
            str(CKPT_DIR / f"partB__{proto}__{pair}__{prompt}__{task}.json"),
            proto, pair, prompt, task, DRAWS, LOO_DRAWS, locked_entries,
        )
        for proto in ("numeric", "extended")
        for pair, prompt in SETTINGS
        for task in tasks_for_setting(prompt)
        if task in FIN
    ]
    print(f"[v3][Part B] Running {len(jobs_b)} FIN jobs x {len(fin_method_order)} methods x {DRAWS} draws (LOO={LOO_DRAWS}, workers={WORKERS})...", flush=True)

    fin_by_task: dict[str, dict[tuple[str, str, str], dict[str, Any]]] = {"numeric": {}, "extended": {}}
    fin_series: dict[str, dict[tuple[str, str, str], np.ndarray]] = {"numeric": {}, "extended": {}}
    part_b_loo_errors: list[str] = []
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for res in pool.map(_eval_part_b_fin_job, jobs_b):
            proto = res["proto"]
            part_b_loo_errors.extend(res["loo_errors"])
            for r in res["rows"]:
                fin_by_task[proto][(r["setting"], r["task"], r["method"])] = r
            _, pair, prompt, task = res["label"].split("/")
            st = f"{pair}/{prompt}"
            with np.load(res["npz_path"], allow_pickle=False) as npz:
                for k in npz.files:
                    fin_series[proto][(st, task, k)] = npz[k]
            tag = "CKPT" if res.get("from_ckpt") else f"{res['elapsed_s']:.1f}s"
            print(f"  [Part B] {res['label']:<36s} ({tag})", flush=True)
    elapsed_b = time.perf_counter() - t_b

    # Load Stage C original by_task & npz series for ALL tasks (and reuse non-FIN for numeric/extended)
    sc_bt = _csv_read(STAGEC_DIR / "by_task_500.csv")
    orig_rmap: dict[tuple[str, str, str], dict[str, Any]] = {}
    for r in sc_bt:
        m = r["method"]
        if m not in fin_method_order:
            continue
        orig_rmap[(r["setting"], r["task"], m)] = {
            "protocol": "original",
            "setting": r["setting"],
            "task": r["task"],
            "method": m,
            "saved": float(r["saved"]),
            "tok": float(r["tok"]),
            "usd_1k": float(r["usd_1k"]),
            "calls": float(r["calls"]),
            "E": float(r["E"]),
            "A": float(r["A"]),
            "B": float(r["B"]),
            "over": float(r["over"]),
            "p1_saved": float(r["p1_saved"]),
            "p3_rec": float(r["p3_rec"]),
            "joint_rec": float(r["joint_rec"]),
            "loo_dom": int(r["loo_dom"]) if r["loo_checked"] == "True" else 0,
            "loo_total": int(r["loo_total"]) if r["loo_checked"] == "True" else 0,
            "budget_exceed": int(r["budget_exceed"]) if r["loo_checked"] == "True" else 0,
            "p1_revised": int(r["p1_revised"]) if r["loo_checked"] == "True" else 0,
        }

    orig_series: dict[tuple[str, str, str], np.ndarray] = {}
    nonfin_npz_max_diff = 0.0
    for pair, prompt in SETTINGS:
        st = f"{pair}/{prompt}"
        for task in tasks_for_setting(prompt):
            npz_p = STAGEC_CKPT / f"{pair}__{prompt}__{task}.npz"
            with np.load(npz_p, allow_pickle=False) as npz:
                for m in fin_method_order:
                    if m not in npz.files:
                        continue
                    arr = npz[m]
                    orig_series[(st, task, m)] = arr
                    if task not in FIN:
                        ref_r = orig_rmap[(st, task, m)]
                        nonfin_npz_max_diff = max(
                            nonfin_npz_max_diff,
                            abs(float(arr[0].mean()) - ref_r["saved"]),
                            abs(float(arr[1].mean()) - ref_r["tok"]),
                            abs(float(arr[2].mean()) - ref_r["usd_1k"]),
                            abs(float(arr[3].mean()) - ref_r["over"]),
                        )

    all_proto_rows: dict[str, dict[tuple[str, str, str], dict[str, Any]]] = {"original": orig_rmap}
    all_proto_series: dict[str, dict[tuple[str, str, str], np.ndarray]] = {"original": orig_series}
    for proto in ("numeric", "extended"):
        rm = dict(fin_by_task[proto])
        sm = dict(fin_series[proto])
        for key, val in orig_rmap.items():
            if key[1] not in FIN:
                rm[key] = {**val, "protocol": proto, "loo_dom": 0, "loo_total": 0, "budget_exceed": 0, "p1_revised": 0}
        for key, arr in orig_series.items():
            if key[1] not in FIN:
                sm[key] = arr
        all_proto_rows[proto] = rm
        all_proto_series[proto] = sm

    t_boot = time.perf_counter()
    fin_table, fin_ci = _compute_fin_bootstrap_and_table(all_proto_rows, all_proto_series, fin_method_order, locked_names)
    elapsed_boot = time.perf_counter() - t_boot
    _csv_write(OUT_DIR / "fin_protocols_2027_500.csv", fin_table)
    (CKPT_DIR / "fin_bootstrap_ci.json").write_text(json.dumps(fin_ci, ensure_ascii=False, indent=2), encoding="utf-8")
    (CKPT_DIR / "fin_by_task.json").write_text(
        json.dumps(
            {proto: list(fin_by_task[proto].values()) for proto in ("numeric", "extended")},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"[v3][Part B] Done in {elapsed_b:.1f}s (bootstrap {elapsed_boot:.1f}s) | nonfin_npz_diff={nonfin_npz_max_diff:.2e}", flush=True)

    # ------------------------------------------------------------------
    # Part C: Primary (P0) 4-task (excl. FB) & 24-pair transparency table
    # ------------------------------------------------------------------
    p0_4_rows, p0_4_checks = build_p0_4task_ref()
    _csv_write(OUT_DIR / "p0_4task_ref.csv", p0_4_rows)
    print(f"[v3][Part C] Done | checks={p0_4_checks}", flush=True)

    # ------------------------------------------------------------------
    # safety_v3.json
    # ------------------------------------------------------------------
    sc_safety = json.loads((STAGEC_DIR / "safety_500.json").read_text("utf-8"))
    per_m_sc = sc_safety["loo"]["per_method"]
    locked5_total = int(sum(per_m_sc[m]["loo_total"] for m in locked_names))
    locked5_dom = int(sum(per_m_sc[m]["loo_dom"] for m in locked_names))
    all10_total = int(sum(d["loo_total"] for d in per_m_sc.values()))
    all10_dom = int(sum(d["loo_dom"] for d in per_m_sc.values()))
    assert locked5_total == 4_634_500, f"Expected 4,634,500, got {locked5_total}"
    assert all10_total == 9_082_500, f"Expected 9,082,500, got {all10_total}"
    assert all10_total == int(sc_safety["loo"]["total_checks"])

    non_f1a = [r for r in part_a_summary if r["method"] != "F1a_conflict_reuse"]
    f1a_row = next(r for r in part_a_summary if r["method"] == "F1a_conflict_reuse")
    pa_non_f1a_dom = int(sum(r["loo_dom"] for r in non_f1a))
    pa_non_f1a_tot = int(sum(r["loo_total"] for r in non_f1a))
    pa_non_f1a_bud = int(sum(r["budget_exceed"] for r in non_f1a))
    pa_non_f1a_p1r = int(sum(r["p1_revised"] for r in non_f1a))

    num_dom = int(sum(r["loo_dom"] for r in fin_by_task["numeric"].values()))
    num_tot = int(sum(r["loo_total"] for r in fin_by_task["numeric"].values()))
    ext_dom = int(sum(r["loo_dom"] for r in fin_by_task["extended"].values()))
    ext_tot = int(sum(r["loo_total"] for r in fin_by_task["extended"].values()))
    pb_bud = int(sum(r["budget_exceed"] for p in ("numeric", "extended") for r in fin_by_task[p].values()))
    pb_p1r = int(sum(r["p1_revised"] for p in ("numeric", "extended") for r in fin_by_task[p].values()))

    elapsed_total = time.perf_counter() - t0
    safety_v3 = {
        "seed": BLIND_SEED,
        "draws": DRAWS,
        "loo_draws_per_task": LOO_DRAWS,
        "boot_reps": BOOT_REPS,
        "boot_seed": BOOT_SEED,
        "workers": WORKERS,
        "runtime_s": {
            "partA": round(elapsed_a, 2),
            "partB": round(elapsed_b, 2),
            "bootstrap": round(elapsed_boot, 2),
            "total": round(elapsed_total, 2),
        },
        "stageC_loo_verification": {
            "locked5_methods": locked_names,
            "locked5_total": locked5_total,
            "locked5_dom": locked5_dom,
            "locked5_matches_4634500": locked5_total == 4_634_500,
            "all10_method_count": len(per_m_sc),
            "all10_total": all10_total,
            "all10_dom": all10_dom,
            "all10_matches_9082500": all10_total == 9_082_500,
        },
        "parity_checks": {
            "partA_Agree_scan_max_abs_diff": float(diff_agr),
            "partA_TightCLEAR_max_abs_diff": float(diff_e23),
            "partA_Scan_S5zero_max_abs_diff": float(diff_s5z),
            "partA_Scan_S5clip_max_abs_diff": float(diff_s5c),
            "partA_Scan_S5zero_GR_max_abs_diff": float(diff_s5z_gr),
            "partA_Scan_S5clip_GR_max_abs_diff": float(diff_s5c_gr),
            "partA_AgreeC5_vs_Agree_max_abs_diff": float(diff_agrc5_vs_agr),
            "partB_nonfin_npz_max_abs_diff": float(nonfin_npz_max_diff),
            "partC_max_diff": p0_4_checks,
        },
        "partA_loo": {
            "non_f1a_method_count": len(non_f1a),
            "non_f1a_total_checks": pa_non_f1a_tot,
            "non_f1a_dom": pa_non_f1a_dom,
            "non_f1a_budget_exceed": pa_non_f1a_bud,
            "non_f1a_p1_revised": pa_non_f1a_p1r,
            "non_f1a_pass": (pa_non_f1a_dom == 0 and pa_non_f1a_bud == 0 and pa_non_f1a_p1r == 0),
            "non_f1a_first_examples": non_f1a_first_ex,
            "f1a_dom": int(f1a_row["loo_dom"]),
            "f1a_total": int(f1a_row["loo_total"]),
            "f1a_budget_exceed": int(f1a_row["budget_exceed"]),
            "f1a_p1_revised": int(f1a_row["p1_revised"]),
            "f1a_first_counterexample": f1a_first_ex,
            "per_method": {
                r["method"]: {
                    "loo_dom": int(r["loo_dom"]),
                    "loo_total": int(r["loo_total"]),
                    "budget_exceed": int(r["budget_exceed"]),
                    "p1_revised": int(r["p1_revised"]),
                }
                for r in part_a_summary
            },
        },
        "partB_loo": {
            "numeric_dom": num_dom,
            "numeric_total": num_tot,
            "extended_dom": ext_dom,
            "extended_total": ext_tot,
            "total_checks": num_tot + ext_tot,
            "budget_exceed": pb_bud,
            "p1_revised": pb_p1r,
            "errors": part_b_loo_errors,
            "pass": (num_dom == 0 and ext_dom == 0 and pb_bud == 0 and pb_p1r == 0),
            "per_protocol_method": {
                proto: {
                    m: {
                        "loo_dom": int(sum(r["loo_dom"] for r in fin_by_task[proto].values() if r["method"] == m)),
                        "loo_total": int(sum(r["loo_total"] for r in fin_by_task[proto].values() if r["method"] == m)),
                    }
                    for m in fin_method_order
                }
                for proto in ("numeric", "extended")
            },
        },
        "fin_protocol_metadata": proto_meta,
    }
    (OUT_DIR / "safety_v3.json").write_text(json.dumps(safety_v3, ensure_ascii=False, indent=2), encoding="utf-8")

    _write_report(
        elapsed_total=elapsed_total,
        elapsed_a=elapsed_a,
        elapsed_b=elapsed_b,
        elapsed_boot=elapsed_boot,
        part_a_summary=part_a_summary,
        fin_table=fin_table,
        fin_ci=fin_ci,
        p0_4_rows=p0_4_rows,
        safety_v3=safety_v3,
        locked_names=locked_names,
        fin_method_order=fin_method_order,
    )

    print(
        f"[v3] ALL DONE in {elapsed_total:.1f}s | "
        f"PartA non-F1a dom={pa_non_f1a_dom}/{pa_non_f1a_tot:,} | F1a dom={f1a_row['loo_dom']}/{f1a_row['loo_total']:,} | "
        f"PartB dom={num_dom + ext_dom}/{num_tot + ext_tot:,}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
