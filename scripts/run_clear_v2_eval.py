"""Frozen-output evaluation and certificate audit for CLEAR (seed=2027).

Runs on DIR_SUFFIX_RE-fixed caches (`results/crc_fixed/{original,numeric,extended}/data/cascades`)
using identical 500-draw seed=2027 audit streams and 2,000-rep paired bootstrap (seed=2027999).

Use --replay to recompute the routers from frozen predictions in results/clear_replay,
leaving the original results intact. Historical controls still use Stage C records.
After rebuild_answers.py, --corrected original or --corrected reviewed reruns the
Stage C controls too. Append --smoke for a separate two-draw run.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from copy import copy
import csv
from dataclasses import replace
import io
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np

CODE_DIR = Path(__file__).resolve().parents[1]
EXP_DIR = CODE_DIR / "experiments_zero_fit"
for _p in (str(CODE_DIR), str(EXP_DIR), str(CODE_DIR / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from data_utils import load_meta as du_load_meta  # noqa: E402
from src.clear_plus import (  # noqa: E402
    LOCKED_METHODS,
    SPECS,
    ClearPlusRouter,
    ClearPlusSpec,
    _GR_M1_L1_MR,
)
from src.core import CAPS, Batch, Decision, budget, membership  # noqa: E402
from src.scoring import FIN, TASKS  # noqa: E402
from tools.cache import load as cache_load  # noqa: E402
from verify_clear_plus import (  # noqa: E402
    _flip_unaudited,
    _hide_batch_and_margin,
    _verify_loo_independent,
)

CRC_FIXED = CODE_DIR / "results" / "crc_fixed"
PROTOCOLS = {
    "original": CRC_FIXED / "original" / "data" / "cascades",
    "numeric": CRC_FIXED / "numeric" / "data" / "cascades",
    "extended": CRC_FIXED / "extended" / "data" / "cascades",
}
SAMPLE_STATS_DIR = CODE_DIR / "results" / "formula_search" / "sample_stats"
STAGEC_DIR = CODE_DIR / "results" / "formula_search" / "stageC"
STAGEC_CKPT = STAGEC_DIR / "ckpt"
STAGEC_V3 = CODE_DIR / "results" / "formula_search" / "stageC_v3"
REPLAY = "--replay" in sys.argv
OUT_DIR = CODE_DIR / "results" / ("clear_replay" if REPLAY else "clear_v2")

SETTINGS: tuple[tuple[str, str], ...] = (
    ("Primary", "P0"),
    ("SwapS1", "P0"),
    ("SwapS2", "P0"),
    ("Primary", "P1"),
    ("Primary", "P2"),
)
SETTING_NAMES = tuple(f"{p}/{pr}" for p, pr in SETTINGS)
THREE_STAGE_SETTINGS = ("Primary/P0", "SwapS1/P0", "Primary/P1", "Primary/P2")
TASK_ORDER = ("FinQA", "FinanceBench", "HotpotQA", "SST-2", "AGNews")

BLIND_SEED = 2027
BOOT_SEED = 2027999
DRAWS = 500
LOO_DRAWS = 50
BOOT_REPS = 2000
WORKERS = 8
CORRECTED = "--corrected" in sys.argv
MAIN_PROTOCOL = "original"
FIN_VARIANTS = ("numeric", "extended")
if CORRECTED:
    MAIN_PROTOCOL = sys.argv[sys.argv.index("--corrected") + 1]
    if MAIN_PROTOCOL not in ("original", "reviewed"):
        raise ValueError("--corrected requires original or reviewed")
    root = CODE_DIR / "results/clear_corrected"
    PROTOCOLS = {k: root / "data" / k for k in ("original", "numeric", "extended", "reviewed")}
    SAMPLE_STATS_DIR = root / "sample_stats"
    OUT_DIR = root / MAIN_PROTOCOL
    if MAIN_PROTOCOL == "reviewed":
        FIN_VARIANTS = ()  # Numeric and extended use strict HotpotQA, as in the original run.
    if "--smoke" in sys.argv:
        OUT_DIR = root / "smoke" / MAIN_PROTOCOL
        DRAWS, LOO_DRAWS = 2, 1
    STAGEC_DIR = OUT_DIR / "stageC"
    STAGEC_CKPT = STAGEC_DIR / "ckpt"
    REPLAY = True


def tasks_for(prompt: str) -> tuple[str, ...]:
    return tuple(t for t in TASK_ORDER if not (prompt == "P2" and t == "FinanceBench"))


def load_task_data(protocol: str, pair: str, prompt: str, task: str) -> tuple[Batch, np.ndarray, np.ndarray, np.ndarray]:
    cache_dir = PROTOCOLS[protocol]
    meta = du_load_meta(cache_dir, prompt)
    role = "swap" if pair == "SwapS1" else "terra"
    price = meta["prices_per_million"][role]
    rate_vec = np.array([price["in"], price["out"]], dtype=np.float64)
    x = cache_load(cache_dir, task, pair, prompt)
    main_tok = x.tok[:, -1].sum(axis=1).astype(np.float64)
    samp = np.array(meta["sampling"][f"{task}/{role}"], dtype=np.float64)
    usage = x.tok[:, -1].astype(np.float64) + samp
    usd_per_item = (usage @ rate_vec) / 1000.0
    with np.load(SAMPLE_STATS_DIR / f"{task}__{pair}__{prompt}.npz", allow_pickle=False) as st:
        ids = st["ids"]
        margin = st["margin"]
    if not np.array_equal(ids, x.ids.astype(str)):
        pos = {str(u): i for i, u in enumerate(ids)}
        margin = margin[[pos[str(u)] for u in x.ids]]
    return x, main_tok, usd_per_item, margin


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=keys, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    path.write_text(buf.getvalue(), encoding="utf-8", newline="")


def _all_v2_specs() -> dict[str, ClearPlusSpec]:
    """All ClearPlusRouter specs needed for Main, Ablations, and Sensitivity."""
    pro = SPECS["CLEAR-Pro"]
    return {
        # Locked / production methods
        "Scan-S5clip": SPECS["Scan-S5clip"],
        "Scan-S5zero": SPECS["Scan-S5zero"],
        "Scan-S5zero-GR": SPECS["Scan-S5zero-GR"],
        "Relay-Scan": SPECS["Scan-S5clip-GR"],
        "CLEAR-Pro": pro,
        "CLEAR-Bal": SPECS["CLEAR-Pro-Bal"],
        "CLEAR-Zero": SPECS["CLEAR-Zero"],
        "CLEAR-Eco": SPECS["CLEAR-Eco"],
        # Matched parent-child ablation intermediates for CLEAR-Pro
        "Pro-W1f-noGP": replace(
            pro,
            name="Pro-W1f-noGP",
            stage_c_name="Pro_W1f_g0.5_nogp",
            grid_kind="W1f",
            require_local_agree=False,
            prune_ghost=False,
        ),
        "Pro-W1f-GP": replace(
            pro,
            name="Pro-W1f-GP",
            stage_c_name="Pro_W1f_g0.5_gp",
            grid_kind="W1f",
            require_local_agree=False,
            prune_ghost=True,
        ),
        "Pro-noJoint": replace(
            pro,
            name="Pro-noJoint",
            stage_c_name="Pro_W1c_g0.5_gp_noJ",
            joint_mode="none",
        ),
    }


def _eval_original_job(args: tuple[str, str, str]) -> dict[str, Any]:
    pair, prompt, task = args
    st = f"{pair}/{prompt}"
    # Save per-job checkpoint inside _eval_original_job
    ckpt_dir = OUT_DIR / "ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_json = ckpt_dir / f"orig__{pair}__{prompt}__{task}.json"
    ckpt_npz = ckpt_dir / f"orig__{pair}__{prompt}__{task}.npz"
    if not REPLAY and ckpt_json.exists() and ckpt_npz.exists():
        meta_c = json.loads(ckpt_json.read_text(encoding="utf-8"))
        with np.load(ckpt_npz, allow_pickle=False) as d_c:
            meta_c["series"] = {k: d_c[k] for k in d_c.files}
        return meta_c
    x, main_tok, usd_item, margin = load_task_data(MAIN_PROTOCOL, pair, prompt, task)
    n = TASKS[task][1]
    b = budget(n)
    caps = np.asarray(CAPS)
    tok_tot = float(main_tok.sum())
    rng = np.random.default_rng(BLIND_SEED)
    audits = [rng.permutation(x.N)[:n] for _ in range(DRAWS)]

    specs = _all_v2_specs()
    loo_methods = {"Relay-Scan", "CLEAR-Pro", "CLEAR-Bal", "CLEAR-Zero", "CLEAR-Eco"}
    prune_methods = {"CLEAR-Pro", "CLEAR-Bal", "CLEAR-Zero", "CLEAR-Eco"}

    task_rows = []
    cert_rows = []
    prune_rows = []
    series = {}
    safety_events = {"lb_pass": 0, "lb_fail": 0, "mr_pass": 0, "mr_fail": 0, "perm_pass": 0, "perm_fail": 0}

    # Pre-cache grid counts by (grid_kind, skew_guard_z)
    counts_cache: dict[tuple[str, float | None], list[np.ndarray]] = {}

    for mname, sp in specs.items():
        router = ClearPlusRouter(x, mname, sample_margin=margin, spec=sp)
        if router.grid is not None:
            gkey = (sp.grid_kind, sp.skew_guard_z)
            if gkey not in counts_cache:
                counts_cache[gkey] = [router.grid.counts(S) for S in audits]
            g_counts = counts_cache[gkey]
        else:
            g_counts = [None] * DRAWS

        # Call-pruning & eager replay routers if applicable
        do_prune = mname in prune_methods
        if do_prune:
            first_r = copy(router)
            first_r.gr_passes_cfg = router.gr_passes_cfg[:1]
            eager_r = copy(router)
            eager_r.gr_passes_cfg = [
                dict(p, best_need=np.zeros_like(p["best_need"])) for p in router.gr_passes_cfg
            ]

        saved_arr = np.empty(DRAWS, dtype=np.float64)
        tok_arr = np.empty(DRAWS, dtype=np.float64)
        usd_arr = np.empty(DRAWS, dtype=np.float64)
        calls_arr = np.empty(DRAWS, dtype=np.float64)
        risk_arr = np.empty((DRAWS, 3), dtype=np.float64)
        over_arr = np.empty(DRAWS, dtype=np.float64)
        p1_arr = np.empty(DRAWS, dtype=np.float64)
        p1_tok = np.zeros(DRAWS)
        l1_arr = np.empty(DRAWS, dtype=np.float64)
        j_arr = np.empty(DRAWS, dtype=np.float64)

        loo_dom = loo_tot = bud_exc = p1_rev = 0
        q_tot = p1_cnt = l1_cnt = j_cnt = pruned_cnt = rel_cnt = bad_call = bad_act = 0

        for draw, S in enumerate(audits):
            c_raw = g_counts[draw]
            dec = router.run(S, b, counts=c_raw)
            act = dec.action
            risk = x.loss[np.arange(x.N), act].sum(axis=0) / float(x.N - n)
            saved_arr[draw] = 100.0 * (act > 0).mean()
            tok_arr[draw] = 100.0 * float(main_tok[~dec.called].sum()) / tok_tot
            usd_arr[draw] = float(usd_item[dec.called].sum()) / float(x.N)
            calls_arr[draw] = 100.0 * float(dec.called.mean())
            risk_arr[draw] = 100.0 * risk
            over_arr[draw] = 100.0 * float((risk > caps + 1e-12).any())
            p1_n = int(np.count_nonzero(dec.p1)) if dec.p1 is not None else 0
            p1_arr[draw] = 100.0 * p1_n / float(x.N)
            if do_prune:
                p1_tok[draw] = 100.0 * main_tok[dec.p1 > 0].sum() / tok_tot
            l1_n = int(dec.info.get("p3_rec", 0))
            j_n = int(dec.info.get("joint_rec", 0))
            l1_arr[draw] = l1_n
            j_arr[draw] = j_n

            if mname in loo_methods and draw < LOO_DRAWS:
                v = _verify_loo_independent(router, S, b, dec, counts=c_raw)
                loo_dom += v["dom"]
                loo_tot += v["total"]
                bud_exc += v["budget_exceed"]
                p1_rev += v["p1_revised"]

            if do_prune:
                plan = first_r.run(S, b, counts=c_raw)
                full = eager_r.run(S, b, counts=c_raw)
                q_tot += x.N - n
                p1_cnt += p1_n
                l1_cnt += l1_n
                j_cnt += j_n
                pruned_cnt += int(np.count_nonzero(full.called & ~dec.called))
                rel_cnt += int(np.count_nonzero(act))
                bad_call += int(np.count_nonzero(plan.called != dec.called))
                bad_act += int(np.count_nonzero(full.action != dec.action))

        # Safety checks on draw 0 for locked methods
        if mname in loo_methods:
            S0 = audits[0]
            dec0 = router.run(S0, b, counts=g_counts[0])
            audit_mask = membership(x.N, S0)
            # Label blindness
            x_flip = _flip_unaudited(x, audit_mask)
            r_flip = ClearPlusRouter(x_flip, mname, sample_margin=margin, spec=sp)
            dec_flip = r_flip.run(S0, b)
            if np.array_equal(dec0.action, dec_flip.action) and np.array_equal(dec0.called, dec_flip.called):
                safety_events["lb_pass"] += 1
            else:
                safety_events["lb_fail"] += 1
            # Masked replay honesty (on Primary/P0 and SwapS2/P0)
            if st in ("Primary/P0", "SwapS2/P0"):
                x_plan, m_plan = _hide_batch_and_margin(x, margin, audit_mask, audit_mask)
                r_plan = ClearPlusRouter(x_plan, mname, sample_margin=m_plan, spec=sp)
                dec_plan = r_plan.run(S0, b)
                x_blind, m_blind = _hide_batch_and_margin(x, margin, audit_mask, dec_plan.called)
                r_blind = ClearPlusRouter(x_blind, mname, sample_margin=m_blind, spec=sp)
                dec_blind = r_blind.run(S0, b)
                if np.array_equal(dec0.called, dec_plan.called) and np.array_equal(dec0.action, dec_blind.action):
                    safety_events["mr_pass"] += 1
                else:
                    safety_events["mr_fail"] += 1
                # Permutation invariance (on Primary/P0)
                if st == "Primary/P0":
                    perm = np.random.default_rng(777).permutation(x.N)
                    inv = np.empty_like(perm)
                    inv[perm] = np.arange(x.N)
                    x_p = x.subset(perm)
                    m_p = margin[perm]
                    r_p = ClearPlusRouter(x_p, mname, sample_margin=m_p, spec=sp)
                    # Recheck the certificate after permutation. Tie keys can change.
                    S_p = inv[S0]
                    dec_p = r_p.run(S_p, b)
                    vp = _verify_loo_independent(r_p, S_p, b, dec_p)
                    if vp["dom"] == 0 and vp["budget_exceed"] == 0 and vp["p1_revised"] == 0:
                        safety_events["perm_pass"] += 1
                    else:
                        safety_events["perm_fail"] += 1

            cert_rows.append({
                "setting": st,
                "task": task,
                "method": mname,
                "loo_draws": LOO_DRAWS,
                "loo_total": loo_tot,
                "loo_dom": loo_dom,
                "p1_revised": p1_rev,
                "budget_exceed": bud_exc,
            })

        if do_prune:
            prune_rows.append({
                "setting": st,
                "task": task,
                "method": mname,
                "draws": DRAWS,
                "queries": q_tot,
                "pass1_releases": p1_cnt,
                "local_gate_rec": l1_cnt,
                "joint_rec": j_cnt,
                "pruned_calls": pruned_cnt,
                "released": rel_cnt,
                "call_mismatch": bad_call,
                "action_mismatch": bad_act,
            })

        task_rows.append({
            "setting": st,
            "task": task,
            "N": x.N,
            "n": n,
            "method": mname,
            "saved": float(saved_arr.mean()),
            "tok": float(tok_arr.mean()),
            "usd_1k": float(usd_arr.mean()),
            "calls_pct": float(calls_arr.mean()),
            "E": float(risk_arr[:, 0].mean()),
            "A": float(risk_arr[:, 1].mean()),
            "B": float(risk_arr[:, 2].mean()),
            "E_se": float(risk_arr[:, 0].std(ddof=1) / np.sqrt(DRAWS)),
            "A_se": float(risk_arr[:, 1].std(ddof=1) / np.sqrt(DRAWS)),
            "B_se": float(risk_arr[:, 2].std(ddof=1) / np.sqrt(DRAWS)),
            "over": float(over_arr.mean()),
            "p1_saved": float(p1_arr.mean()),
            "local_rec": float(l1_arr.mean()),
            "joint_rec": float(j_arr.mean()),
        })
        series[f"{mname}__saved"] = saved_arr
        series[f"{mname}__tok"] = tok_arr
        series[f"{mname}__over"] = over_arr
        if do_prune:
            series[f"{mname}__pass1_tok"] = p1_tok
        for j, coord in enumerate("EAB"):
            series[f"{mname}__{coord}"] = risk_arr[:, j]

    res_obj = {
        "setting": st,
        "task": task,
        "task_rows": task_rows,
        "cert_rows": cert_rows,
        "prune_rows": prune_rows,
        "safety": safety_events,
    }
    ckpt_json.write_text(json.dumps(res_obj, indent=2), encoding="utf-8")
    np.savez_compressed(ckpt_npz, **series)
    res_obj["series"] = series
    return res_obj


def _eval_fin_protocol_job(args: tuple[str, str, str, str]) -> dict[str, Any]:
    protocol, pair, prompt, task = args
    st = f"{pair}/{prompt}"
    x, main_tok, usd_item, margin = load_task_data(protocol, pair, prompt, task)
    n = TASKS[task][1]
    b = budget(n)
    caps = np.asarray(CAPS)
    tok_tot = float(main_tok.sum())
    rng = np.random.default_rng(BLIND_SEED)
    audits = [rng.permutation(x.N)[:n] for _ in range(DRAWS)]

    all_sp = _all_v2_specs()
    proto_methods = ("Scan-S5clip", "Relay-Scan", "CLEAR-Pro", "CLEAR-Bal", "CLEAR-Zero", "CLEAR-Eco")
    rows = []
    series = {}
    counts_cache: dict[tuple[str, float | None], list[np.ndarray]] = {}
    for mname in proto_methods:
        sp = all_sp[mname]
        router = ClearPlusRouter(x, mname, sample_margin=margin, spec=sp)
        if router.grid is not None:
            gkey = (sp.grid_kind, sp.skew_guard_z)
            if gkey not in counts_cache:
                counts_cache[gkey] = [router.grid.counts(S) for S in audits]
            g_counts = counts_cache[gkey]
        else:
            g_counts = [None] * DRAWS
        sv = np.empty(DRAWS, dtype=np.float64)
        tk = np.empty(DRAWS, dtype=np.float64)
        ov = np.empty(DRAWS, dtype=np.float64)
        loo_dom = loo_tot = 0
        for draw, S in enumerate(audits):
            dec = router.run(S, b, counts=g_counts[draw])
            act = dec.action
            risk = x.loss[np.arange(x.N), act].sum(axis=0) / float(x.N - n)
            sv[draw] = 100.0 * (act > 0).mean()
            tk[draw] = 100.0 * float(main_tok[~dec.called].sum()) / tok_tot
            ov[draw] = 100.0 * float((risk > caps + 1e-12).any())
            if draw < 10:
                v = _verify_loo_independent(router, S, b, dec, counts=g_counts[draw])
                loo_dom += v["dom"]
                loo_tot += v["total"]
        rows.append({
            "protocol": protocol,
            "setting": st,
            "task": task,
            "method": mname,
            "saved": float(sv.mean()),
            "tok": float(tk.mean()),
            "over": float(ov.mean()),
            "loo_dom": loo_dom,
            "loo_total": loo_tot,
        })
        series[f"{mname}__saved"] = sv
        series[f"{mname}__tok"] = tk
    return {"protocol": protocol, "setting": st, "task": task, "rows": rows, "series": series}


def _rerun_controls(args):
    import stageC_final_blind as stage
    pair, prompt, task = args
    x, tok, usd, margin = load_task_data(MAIN_PROTOCOL, pair, prompt, task)
    with np.load(SAMPLE_STATS_DIR / f"{task}__{pair}__{prompt}.npz") as stats:
        assert np.array_equal(x.ids, stats["ids"]) and np.array_equal(margin, stats["margin"])
        ctx = stage.make_context(x, pair, prompt, stats, {"main_tok": tok, "usd_per_item": usd})
    # Re-run the independent Relay implementation as a cross-check on the same draws.
    lock, _ = stage.load_locked_recipes()
    relay = [e for e in lock["recipes"] if e["method"] == "Scan_S5clip_GR"]
    assert len(relay) == 1
    path = STAGEC_CKPT / f"{pair}__{prompt}__{task}.json"
    meta = stage._eval_main_job((str(path), pair, prompt, task, DRAWS, LOO_DRAWS, relay), context=ctx)
    assert not meta["loo_errors"], meta["loo_errors"]
    return meta["rows"]


def _eval_ext_baseline_job(args: tuple[str, str, str]) -> list[dict[str, Any]]:
    from src.baselines import grid_rule
    from src.core import Grid
    pair, prompt, task = args
    st = f"{pair}/{prompt}"
    x, main_tok, usd_item, _ = load_task_data(MAIN_PROTOCOL, pair, prompt, task)
    n = TASKS[task][1]
    caps = np.asarray(CAPS)
    tok_tot = float(main_tok.sum())
    rng = np.random.default_rng(BLIND_SEED)
    audits = [rng.permutation(x.N)[:n] for _ in range(DRAWS)]
    grid = Grid(x)
    out = []
    for name in ("Aldirawi-Grid", "Envelope CRC"):
        sv = np.empty(DRAWS, dtype=np.float64)
        tk = np.empty(DRAWS, dtype=np.float64)
        usd = np.empty(DRAWS, dtype=np.float64)
        cl = np.empty(DRAWS, dtype=np.float64)
        rk = np.empty((DRAWS, 3), dtype=np.float64)
        ov = np.empty(DRAWS, dtype=np.float64)
        for draw, S in enumerate(audits):
            dec = grid_rule(name, grid, S, grid.counts(S))
            act = dec.action
            risk = x.loss[np.arange(x.N), act].sum(axis=0) / float(x.N - n)
            sv[draw] = 100.0 * (act > 0).mean()
            tk[draw] = 100.0 * float(main_tok[~dec.called].sum()) / tok_tot
            usd[draw] = float(usd_item[dec.called].sum()) / float(x.N)
            cl[draw] = 100.0 * float(dec.called.mean())
            rk[draw] = 100.0 * risk
            ov[draw] = 100.0 * float((risk > caps + 1e-12).any())
        out.append({
            "setting": st, "task": task, "N": x.N, "n": n, "method": name,
            "saved": float(sv.mean()), "tok": float(tk.mean()), "usd_1k": float(usd.mean()),
            "calls_pct": float(cl.mean()), "E": float(rk[:, 0].mean()), "A": float(rk[:, 1].mean()),
            "B": float(rk[:, 2].mean()),
            **{k+"_se": float(rk[:, j].std(ddof=1) / np.sqrt(DRAWS)) for j, k in enumerate("EAB")},
            "over": float(ov.mean()), "p1_saved": 0.0, "local_rec": 0.0, "joint_rec": 0.0,
        })
    return out


def _agg_5set_series(series_map: dict, method: str, metric: str, settings=SETTING_NAMES) -> np.ndarray:
    per_st = []
    for st in settings:
        pr = st.split("/")[1]
        ts = tasks_for(pr)
        arrs = [series_map[(st, t)][f"{method}__{metric}"] for t in ts]
        per_st.append(np.mean(arrs, axis=0))
    return np.mean(per_st, axis=0)


def _boot_ci(diff: np.ndarray, idx: np.ndarray) -> tuple[float, float, float]:
    mean = float(diff.mean())
    reps = diff[idx].mean(axis=1)
    lo, hi = np.percentile(reps, [2.5, 97.5])
    return mean, float(lo), float(hi)


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[CLEAR v2] {MAIN_PROTOCOL}, {DRAWS} draws, {LOO_DRAWS} LOO, {OUT_DIR}", flush=True)
    jobs = [(p, pr, t) for p, pr in SETTINGS for t in tasks_for(pr)]
    v2_task_rows = []
    cert_rows = []
    prune_rows = []
    series_map: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    safety_tot = {"lb_pass": 0, "lb_fail": 0, "mr_pass": 0, "mr_fail": 0, "perm_pass": 0, "perm_fail": 0}

    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for res in pool.map(_eval_original_job, jobs):
            st, task = res["setting"], res["task"]
            v2_task_rows.extend(res["task_rows"])
            cert_rows.extend(res["cert_rows"])
            prune_rows.extend(res["prune_rows"])
            series_map[(st, task)] = res["series"]
            for k, v in res["safety"].items():
                safety_tot[k] += v
            print(f"  [Main] {st}/{task} done", flush=True)

    # Hard safety assertions
    tot_dom = sum(r["loo_dom"] for r in cert_rows)
    tot_p1r = sum(r["p1_revised"] for r in cert_rows)
    tot_bud = sum(r["budget_exceed"] for r in cert_rows)
    tot_bad_call = sum(r["call_mismatch"] for r in prune_rows)
    tot_bad_act = sum(r["action_mismatch"] for r in prune_rows)
    assert tot_dom == 0, f"LOO dominance violation: {tot_dom}"
    assert tot_p1r == 0, f"Pass 1 revision: {tot_p1r}"
    assert tot_bud == 0, f"Reference budget violation: {tot_bud}"
    assert tot_bad_call == 0, f"Call-plan mismatch: {tot_bad_call}"
    assert tot_bad_act == 0, f"Action mismatch: {tot_bad_act}"
    assert safety_tot["lb_fail"] == 0, f"Label blindness fail: {safety_tot}"
    assert safety_tot["mr_fail"] == 0, f"Masked replay fail: {safety_tot}"
    assert safety_tot["perm_fail"] == 0, f"Perm LOO fail: {safety_tot}"

    # Merge legacy baselines from DIR-fixed stageC/by_task_500.csv and stageC/ckpt/*.npz
    legacy_names = (
        "CompCRC", "ConfCascade", "Matched scan", "Late(orig)", "Late(obsA)",
        "CLEAR(orig)", "CLEAR+T+obsA+e23(0.50b)", "Agree_scan", "Rank-Balance", "Balance scan",
    )
    if CORRECTED:
        legacy_csv = []
        with ProcessPoolExecutor(max_workers=WORKERS) as pool:
            for rows in pool.map(_rerun_controls, jobs):
                legacy_csv.extend(rows)
                print(f"  [Controls] {rows[0]['setting']}/{rows[0]['task']} done", flush=True)
        _write_csv(STAGEC_DIR / f"by_task_{DRAWS}.csv", legacy_csv)
    else:
        legacy_csv = list(csv.DictReader((STAGEC_DIR / "by_task_500.csv").open(encoding="utf-8")))
    # Verify exact parity between our Relay-Scan and stageC Scan_S5clip_GR!
    for r in legacy_csv:
        if r["method"] == "Scan_S5clip_GR":
            ours = [x for x in v2_task_rows if x["method"] == "Relay-Scan" and x["setting"] == r["setting"] and x["task"] == r["task"]][0]
            diff = abs(ours["saved"] - float(r["saved"]))
            diff_usd = abs(ours["usd_1k"] - float(r["usd_1k"]))
            assert diff < 1e-9, f"StageC saved parity mismatch on {r['setting']}/{r['task']}: {diff}"
            assert diff_usd < 1e-6, f"StageC usd_1k parity mismatch on {r['setting']}/{r['task']}: {diff_usd}"
    print(f"  [PARITY] Relay saved and usd match {STAGEC_DIR}", flush=True)

    all_task_rows = []
    for r in legacy_csv:
        if r["method"] in legacy_names:
            all_task_rows.append({
                "setting": r["setting"],
                "task": r["task"],
                "N": int(r["N"]),
                "n": int(r["n"]),
                "method": r["method"],
                "saved": float(r["saved"]),
                "tok": float(r["tok"]),
                "usd_1k": float(r["usd_1k"]),
                "calls_pct": float(r["calls"]),
                "E": float(r["E"]),
                "A": float(r["A"]),
                "B": float(r["B"]),
                **{k+"_se": float(r.get(k+"_se", 0)) for k in "EAB"},
                "over": float(r["over"]),
                "p1_saved": float(r["p1_saved"]),
                "local_rec": float(r["p3_rec"]),
                "joint_rec": float(r["joint_rec"]),
            })
    all_task_rows.extend(v2_task_rows)

    print("[CLEAR v2] Phase 1b: External non-monotone baselines (Aldirawi-Grid, Envelope CRC)...", flush=True)
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for ext_rows in pool.map(_eval_ext_baseline_job, jobs):
            all_task_rows.extend(ext_rows)
            print(f"  [Grid] {ext_rows[0]['setting']}/{ext_rows[0]['task']} done", flush=True)

    # Load legacy series from stageC/ckpt/*.npz for paired bootstrap (shape (4, 500): saved, tok, usd, over)
    for p, pr in SETTINGS:
        st = f"{p}/{pr}"
        for t in tasks_for(pr):
            npz = STAGEC_CKPT / f"{p}__{pr}__{t}.npz"
            with np.load(npz, allow_pickle=False) as d:
                if CORRECTED:
                    for j, metric in enumerate(("saved", "tok")):
                        assert np.allclose(d["Scan_S5clip_GR"][j], series_map[(st, t)]["Relay-Scan__"+metric],
                                           atol=1e-9, rtol=0), (st, t, metric)
                for m in legacy_names:
                    if m in d.files:
                        arr = d[m]
                        series_map[(st, t)][f"{m}__saved"] = arr[0]
                        series_map[(st, t)][f"{m}__tok"] = arr[1]
                        series_map[(st, t)][f"{m}__over"] = arr[3]

    # Also add legacy CLEAR(orig) & Tight-CLEAR certificate rows from stageC/by_task_500.csv
    for r in legacy_csv:
        if r["method"] in ("CLEAR(orig)", "CLEAR+T+obsA+e23(0.50b)") and int(r["loo_total"]) > 0:
            cert_rows.append({
                "setting": r["setting"],
                "task": r["task"],
                "method": "CLEAR (base)" if r["method"] == "CLEAR(orig)" else "Tight-CLEAR",
                "loo_draws": LOO_DRAWS,
                "loo_total": int(r["loo_total"]),
                "loo_dom": int(r["loo_dom"]),
                "p1_revised": int(r["p1_revised"]),
                "budget_exceed": int(r["budget_exceed"]),
            })

    # Phase 2: Financial grading protocols (numeric & extended; reuse original from Phase 1)
    print(f"[CLEAR v2] Additional financial protocols: {FIN_VARIANTS}", flush=True)
    fin_jobs = [
        (proto, p, pr, t)
        for proto in FIN_VARIANTS
        for p, pr in SETTINGS
        for t in tasks_for(pr)
        if t in FIN
    ]
    fin_series: dict[tuple[str, str, str], dict[str, np.ndarray]] = {}
    fin_task_rows = []
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for res in pool.map(_eval_fin_protocol_job, fin_jobs):
            fin_task_rows.extend(res["rows"])
            fin_series[(res["protocol"], res["setting"], res["task"])] = res["series"]
            print(f"  [Fin/{res['protocol']}] {res['setting']}/{res['task']} done", flush=True)
    assert all(r["loo_dom"] == 0 for r in fin_task_rows), "Financial protocol LOO violation!"

    # Build 5-setting summary, per-dataset summary, paired bootstrap CIs
    rng_boot = np.random.default_rng(BOOT_SEED)
    boot_idx = rng_boot.integers(0, DRAWS, size=(BOOT_REPS, DRAWS))

    method_list = [
        "Aldirawi-Grid", "Envelope CRC",
        "CompCRC", "ConfCascade", "Matched scan", "Late(orig)", "CLEAR(orig)",
        "CLEAR+T+obsA+e23(0.50b)", "Agree_scan", "Scan-S5zero", "Scan-S5clip",
        "Scan-S5zero-GR", "Relay-Scan", "CLEAR-Pro", "CLEAR-Bal", "CLEAR-Zero", "CLEAR-Eco",
        "Rank-Balance", "Pro-W1f-noGP", "Pro-W1f-GP", "Pro-noJoint",
    ]
    summary_rows = []
    by_dataset_rows = []
    for m in method_list:
        m_rows = [r for r in all_task_rows if r["method"] == m]
        sets = sorted(set(r["setting"] for r in m_rows))
        st_means = {}
        for st in sets:
            sub = [r for r in m_rows if r["setting"] == st]
            st_means[st] = {k: float(np.mean([r[k] for r in sub])) for k in ("saved", "tok", "usd_1k", "calls_pct", "E", "A", "B", "over", "p1_saved")}
        row_s = {
            "method": m,
            "settings": len(sets),
            "mean_saved": float(np.mean([st_means[st]["saved"] for st in sets])),
            "mean_tok": float(np.mean([st_means[st]["tok"] for st in sets])),
            "mean_usd": float(np.mean([st_means[st]["usd_1k"] for st in sets])),
            "mean_calls": float(np.mean([st_means[st]["calls_pct"] for st in sets])),
            "E": float(np.mean([st_means[st]["E"] for st in sets])),
            "A": float(np.mean([st_means[st]["A"] for st in sets])),
            "B": float(np.mean([st_means[st]["B"] for st in sets])),
            "over": float(np.mean([st_means[st]["over"] for st in sets])),
            "p1_saved": float(np.mean([st_means[st]["p1_saved"] for st in sets])),
        }
        for st in SETTING_NAMES:
            row_s[st] = st_means[st]["saved"] if st in st_means else float("nan")
        summary_rows.append(row_s)

        for t in TASK_ORDER:
            sub = [r for r in m_rows if r["task"] == t]
            if not sub:
                continue
            by_dataset_rows.append({
                "method": m,
                "task": t,
                "n_settings": len(sub),
                "saved": float(np.mean([r["saved"] for r in sub])),
                "tok": float(np.mean([r["tok"] for r in sub])),
                "usd_1k": float(np.mean([r["usd_1k"] for r in sub])),
                "E": float(np.mean([r["E"] for r in sub])),
                "A": float(np.mean([r["A"] for r in sub])),
                "B": float(np.mean([r["B"] for r in sub])),
                "over": float(np.mean([r["over"] for r in sub])),
                "p1_saved": float(np.mean([r["p1_saved"] for r in sub])),
                "local_rec": float(np.mean([r["local_rec"] for r in sub])),
                "joint_rec": float(np.mean([r["joint_rec"] for r in sub])),
            })

    # Key paired bootstrap contrasts (5-setting mean)
    ci_rows = []
    contrasts = [
        ("CLEAR-Pro", "Agree_scan"),
        ("CLEAR-Pro", "CLEAR+T+obsA+e23(0.50b)"),
        ("CLEAR-Pro", "Scan-S5clip"),
        ("CLEAR-Pro", "Relay-Scan"),
        ("CLEAR-Pro", "Pro-W1f-GP"),
        ("Pro-W1f-GP", "Pro-W1f-noGP"),
        ("CLEAR-Pro", "Pro-noJoint"),
        ("Relay-Scan", "Scan-S5clip"),
        ("Relay-Scan", "Agree_scan"),
        ("Scan-S5clip", "Agree_scan"),
        ("Scan-S5zero", "Agree_scan"),
        ("CLEAR-Bal", "Scan-S5clip"),
        ("CLEAR-Bal", "Relay-Scan"),
        ("CLEAR-Zero", "Scan-S5clip"),
        ("CLEAR-Zero", "Relay-Scan"),
        ("CLEAR-Eco", "Scan-S5clip"),
        ("CLEAR-Eco", "Relay-Scan"),
    ]
    for a_m, b_m in contrasts:
        ds = _agg_5set_series(series_map, a_m, "saved") - _agg_5set_series(series_map, b_m, "saved")
        dt = _agg_5set_series(series_map, a_m, "tok") - _agg_5set_series(series_map, b_m, "tok")
        ms, lo_s, hi_s = _boot_ci(ds, boot_idx)
        mt, lo_t, hi_t = _boot_ci(dt, boot_idx)
        ci_rows.append({
            "scope": "5-set Mean",
            "method_a": a_m,
            "method_b": b_m,
            "dSaved": ms,
            "dSaved_lo": lo_s,
            "dSaved_hi": hi_s,
            "dTok": mt,
            "dTok_lo": lo_t,
            "dTok_hi": hi_t,
        })
    # Also SwapS2 contrasts for Ghost Pruning & CLEAR-Pro vs Relay-Scan
    for a_m, b_m in [("Pro-W1f-GP", "Pro-W1f-noGP"), ("CLEAR-Pro", "Relay-Scan"), ("CLEAR-Pro", "Scan-S5clip")]:
        ds = _agg_5set_series(series_map, a_m, "saved", ("SwapS2/P0",)) - _agg_5set_series(series_map, b_m, "saved", ("SwapS2/P0",))
        dt = _agg_5set_series(series_map, a_m, "tok", ("SwapS2/P0",)) - _agg_5set_series(series_map, b_m, "tok", ("SwapS2/P0",))
        ms, lo_s, hi_s = _boot_ci(ds, boot_idx)
        mt, lo_t, hi_t = _boot_ci(dt, boot_idx)
        ci_rows.append({
            "scope": "SwapS2/P0",
            "method_a": a_m,
            "method_b": b_m,
            "dSaved": ms,
            "dSaved_lo": lo_s,
            "dSaved_hi": hi_s,
            "dTok": mt,
            "dTok_lo": lo_t,
            "dTok_hi": hi_t,
        })
    # Drop-AGNews 4-setting 3-stage comparison vs Rank-Balance
    for a_m in ("Relay-Scan", "CLEAR-Pro", "CLEAR-Bal", "CLEAR-Zero", "CLEAR-Eco"):
        # Equal weight over 4 tasks (FinQA, FinanceBench, HotpotQA, SST-2) across available 3-stage settings
        def _drop_ag_arr(m_name: str, metric: str) -> np.ndarray:
            t_arrs = []
            for t in ("FinQA", "FinanceBench", "HotpotQA", "SST-2"):
                avail = [st for st in THREE_STAGE_SETTINGS if t in tasks_for(st.split("/")[1])]
                t_arrs.append(np.mean([series_map[(st, t)][f"{m_name}__{metric}"] for st in avail], axis=0))
            return np.mean(t_arrs, axis=0)
        ds = _drop_ag_arr(a_m, "saved") - _drop_ag_arr("Rank-Balance", "saved")
        dt = _drop_ag_arr(a_m, "tok") - _drop_ag_arr("Rank-Balance", "tok")
        ms, lo_s, hi_s = _boot_ci(ds, boot_idx)
        mt, lo_t, hi_t = _boot_ci(dt, boot_idx)
        ci_rows.append({
            "scope": "3-stage excl. AGNews",
            "method_a": a_m,
            "method_b": "Rank-Balance",
            "dSaved": ms,
            "dSaved_lo": lo_s,
            "dSaved_hi": hi_s,
            "dTok": mt,
            "dTok_lo": lo_t,
            "dTok_hi": hi_t,
        })

    # Financial sensitivity summary (5-setting mean, replacing FinQA/FB series under Numeric/Extended)
    fin_sens_rows = []
    proto_methods = ("Scan-S5clip", "Relay-Scan", "CLEAR-Pro", "CLEAR-Bal", "CLEAR-Zero", "CLEAR-Eco")
    for proto in (MAIN_PROTOCOL, *FIN_VARIANTS):
        def _proto_5set(m_name: str, metric: str) -> np.ndarray:
            per_st = []
            for st in SETTING_NAMES:
                pr = st.split("/")[1]
                arrs = []
                for t in tasks_for(pr):
                    if proto != MAIN_PROTOCOL and t in FIN:
                        arrs.append(fin_series[(proto, st, t)][f"{m_name}__{metric}"])
                    else:
                        arrs.append(series_map[(st, t)][f"{m_name}__{metric}"])
                per_st.append(np.mean(arrs, axis=0))
            return np.mean(per_st, axis=0)

        base_clip_s = _proto_5set("Scan-S5clip", "saved")
        base_clip_t = _proto_5set("Scan-S5clip", "tok")
        base_rel_s = _proto_5set("Relay-Scan", "saved")
        base_rel_t = _proto_5set("Relay-Scan", "tok")
        for m_name in proto_methods:
            ms_arr = _proto_5set(m_name, "saved")
            mt_arr = _proto_5set(m_name, "tok")
            dcs, dcs_lo, dcs_hi = _boot_ci(ms_arr - base_clip_s, boot_idx)
            dct = float((mt_arr - base_clip_t).mean())
            drs, drs_lo, drs_hi = _boot_ci(ms_arr - base_rel_s, boot_idx)
            drt = float((mt_arr - base_rel_t).mean())
            # Also FinQA and FinanceBench task means
            finqa_m = float(np.mean([
                (fin_series[(proto, st, "FinQA")][f"{m_name}__saved"] if proto != MAIN_PROTOCOL else series_map[(st, "FinQA")][f"{m_name}__saved"]).mean()
                for st in SETTING_NAMES
            ]))
            fb_m = float(np.mean([
                (fin_series[(proto, st, "FinanceBench")][f"{m_name}__saved"] if proto != MAIN_PROTOCOL else series_map[(st, "FinanceBench")][f"{m_name}__saved"]).mean()
                for st in ("Primary/P0", "SwapS1/P0", "SwapS2/P0", "Primary/P1")
            ]))
            fin_sens_rows.append({
                "protocol": proto,
                "method": m_name,
                "saved": float(ms_arr.mean()),
                "tok": float(mt_arr.mean()),
                "FinQA": finqa_m,
                "FinanceBench": fb_m,
                "dSaved_vs_Clipped": dcs,
                "dSaved_vs_Clipped_lo": dcs_lo,
                "dSaved_vs_Clipped_hi": dcs_hi,
                "dTok_vs_Clipped": dct,
                "dSaved_vs_Relay": drs,
                "dSaved_vs_Relay_lo": drs_lo,
                "dSaved_vs_Relay_hi": drs_hi,
                "dTok_vs_Relay": drt,
            })

    # Aggregate Certificate table by dataset (summed across the 5 locked rules, and per CLEAR-Pro)
    cert_by_task = []
    for t in TASK_ORDER:
        sub_all = [r for r in cert_rows if r["task"] == t and r["method"] in ("Relay-Scan", "CLEAR-Pro", "CLEAR-Bal", "CLEAR-Zero", "CLEAR-Eco")]
        sub_pro = [r for r in cert_rows if r["task"] == t and r["method"] == "CLEAR-Pro"]
        sub_base = [r for r in cert_rows if r["task"] == t and r["method"] == "CLEAR (base)"]
        cert_by_task.append({
            "task": t,
            "settings": len(sub_pro),
            "pro_checks": sum(r["loo_total"] for r in sub_pro),
            "all5_checks": sum(r["loo_total"] for r in sub_all),
            "base_checks": sum(r["loo_total"] for r in sub_base),
            "loo_dom": sum(r["loo_dom"] for r in sub_all) + sum(r["loo_dom"] for r in sub_base),
            "p1_revised": sum(r["p1_revised"] for r in sub_all) + sum(r["p1_revised"] for r in sub_base),
            "budget_exceed": sum(r["budget_exceed"] for r in sub_all) + sum(r["budget_exceed"] for r in sub_base),
        })

    # Aggregate Recovery & Pruning by dataset (for CLEAR-Pro) and by method (summed over all tasks/settings)
    prune_by_task_pro = []
    for t in TASK_ORDER:
        sub = [r for r in prune_rows if r["method"] == "CLEAR-Pro" and r["task"] == t]
        n_st = len(sub)
        prune_by_task_pro.append({
            "task": t,
            "settings": n_st,
            "queries": sum(r["queries"] for r in sub),
            "pass1_per_draw": sum(r["pass1_releases"] for r in sub) / float(DRAWS * n_st),
            "local_rec_per_draw": sum(r["local_gate_rec"] for r in sub) / float(DRAWS * n_st),
            "joint_total": sum(r["joint_rec"] for r in sub),
            "pruned_calls": sum(r["pruned_calls"] for r in sub),
            "pruned_per_draw": sum(r["pruned_calls"] for r in sub) / float(DRAWS * n_st),
            "call_mismatch": sum(r["call_mismatch"] for r in sub),
            "action_mismatch": sum(r["action_mismatch"] for r in sub),
        })
    prune_by_method = []
    for m in ("CLEAR-Pro", "CLEAR-Bal", "CLEAR-Zero", "CLEAR-Eco"):
        sub = [r for r in prune_rows if r["method"] == m]
        prune_by_method.append({
            "method": m,
            "queries": sum(r["queries"] for r in sub),
            "pass1_releases": sum(r["pass1_releases"] for r in sub),
            "local_rec_per_setting_draw": sum(r["local_gate_rec"] for r in sub) / float(DRAWS * 5),
            "joint_total": sum(r["joint_rec"] for r in sub),
            "pruned_calls": sum(r["pruned_calls"] for r in sub),
            "call_mismatch": sum(r["call_mismatch"] for r in sub),
            "action_mismatch": sum(r["action_mismatch"] for r in sub),
        })

    # Write all outputs
    _write_csv(OUT_DIR / "main_by_setting_task.csv", all_task_rows)
    _write_csv(OUT_DIR / "main_by_dataset.csv", by_dataset_rows)
    _write_csv(OUT_DIR / "main_summary.csv", summary_rows)
    _write_csv(OUT_DIR / "ci_bootstrap.csv", ci_rows)
    _write_csv(OUT_DIR / "certificate_detail.csv", cert_rows)
    _write_csv(OUT_DIR / "certificate_by_task.csv", cert_by_task)
    _write_csv(OUT_DIR / "recovery_pruning_detail.csv", prune_rows)
    _write_csv(OUT_DIR / "recovery_pruning_by_task_pro.csv", prune_by_task_pro)
    _write_csv(OUT_DIR / "recovery_pruning_by_method.csv", prune_by_method)
    _write_csv(OUT_DIR / "fin_sensitivity.csv", fin_sens_rows)
    _write_csv(OUT_DIR / "fin_sensitivity_detail.csv", fin_task_rows)

    safety_out = {
        "protocol": MAIN_PROTOCOL,
        "rerun_controls": CORRECTED,
        "seed": BLIND_SEED,
        "draws": DRAWS,
        "loo_draws": LOO_DRAWS,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "scoring_dir_suffix_fixed": True,
        "loo_total_checks_all7": sum(r["loo_total"] for r in cert_rows),
        "loo_total_checks_locked5": sum(r["loo_total"] for r in cert_rows if r["method"] in ("Relay-Scan", "CLEAR-Pro", "CLEAR-Bal", "CLEAR-Zero", "CLEAR-Eco")),
        "loo_dom": tot_dom,
        "p1_revised": tot_p1r,
        "budget_exceed": tot_bud,
        "call_pruning_queries": sum(r["queries"] for r in prune_rows),
        "call_pruning_skipped": sum(r["pruned_calls"] for r in prune_rows),
        "call_mismatch": tot_bad_call,
        "action_mismatch": tot_bad_act,
        "safety_audits": safety_tot,
        "all_passed": True,
    }
    (OUT_DIR / "safety_v2.json").write_text(json.dumps(safety_out, indent=2), encoding="utf-8")
    if CORRECTED:
        from clear_diagnostics import estimates
        estimates(OUT_DIR, STAGEC_CKPT)

    # Print crisp executive summary
    print(f"\n=== CLEAR v2 EVALUATION COMPLETE ({time.perf_counter()-t0:.1f}s) ===", flush=True)
    print(f"Safety: LOO dom={tot_dom}/{safety_out['loo_total_checks_all7']:,}, P1 rev={tot_p1r}, Bud={tot_bud}, "
          f"Prune call/act mismatch={tot_bad_call}/{tot_bad_act} across {safety_out['call_pruning_queries']:,} queries "
          f"(skipped {safety_out['call_pruning_skipped']:,}), LB={safety_tot['lb_pass']}/{safety_tot['lb_fail']}, "
          f"MR={safety_tot['mr_pass']}/{safety_tot['mr_fail']}")
    print("\n--- 5-SETTING SUMMARY ---")
    for r in summary_rows:
        print(f"{r['method']:<24s} Saved={r['mean_saved']:5.2f} Tok={r['mean_tok']:5.2f} $/1k={r['mean_usd']:5.2f} "
              f"E/A/B={r['E']:4.2f}/{r['A']:4.2f}/{r['B']:4.2f} Over={r['over']:5.2f} S2={r['SwapS2/P0']:5.2f}")
    print("\n--- KEY CONTRASTS (5-SET MEAN) ---")
    for r in ci_rows:
        print(f"[{r['scope']:<20s}] {r['method_a']:<12s} - {r['method_b']:<24s}: "
              f"dSaved={r['dSaved']:+.3f} [{r['dSaved_lo']:+.3f}, {r['dSaved_hi']:+.3f}], dTok={r['dTok']:+.2f}")
    print("\n--- FINANCIAL SENSITIVITY ---")
    for r in fin_sens_rows:
        print(f"[{r['protocol']:<8s}] {r['method']:<12s} Saved={r['saved']:5.2f} Tok={r['tok']:5.2f} "
              f"vsClip={r['dSaved_vs_Clipped']:+.3f}[{r['dSaved_vs_Clipped_lo']:+.2f},{r['dSaved_vs_Clipped_hi']:+.2f}] "
              f"vsRel={r['dSaved_vs_Relay']:+.3f}[{r['dSaved_vs_Relay_lo']:+.2f},{r['dSaved_vs_Relay_hi']:+.2f}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
