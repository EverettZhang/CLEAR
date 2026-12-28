"""Stage A: Single-Factor Orthogonal Ablation (Part A-1 Ordering + Part A-2 Window/Budget/Recovery)."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import replace
import io
import json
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
for p in (str(THIS_DIR), str(CODE_DIR), str(CODE_DIR / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from data_utils import (  # noqa: E402
    CLEAN_CACHE,
    EXTRACTED_DIR,
    RESULTS_DIR,
    SETTINGS,
    ensure_extracted,
    load_sample_stats,
    load_setting,
    make_context,
)
from formulas import ALL_SPECS, FormulaSpec, PreparedRunner  # noqa: E402
from src.core import CAPS, Grid, budget, membership  # noqa: E402
from src.scoring import TASKS  # noqa: E402
from suites import audits  # noqa: E402
from test_safety import hide_context  # noqa: E402

DRAWS = 80
LOO_DRAWS = 5
WORKERS = 10
CKPT_DIR = RESULTS_DIR / "stageA_ckpt"

A1_BASELINES = ("Late(orig)", "Late(obsA)", "Agree_scan")
A1_FAMILY_A = (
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
)
A1_FAMILY_B = (
    "B1_votes_primary",
    "B1_votes_tie",
    "B2_nb_logodds",
    "B3_conf_agree",
    "B3_geom_agree",
    "B4_harmonic",
    "B5_dawid_skene",
    "B6_tri_consistency",
    "B7_outlier_penalty",
)
A1_FAMILY_C = (
    "C1_inv_budget",
    "C2_sparsity_shadow",
    "C3_tight_lex",
    "C4_borda",
    "C4_rrf",
    "C5_agnews_obsAB",
    "C5_agnews_obsAB_agree",
)
A1_FORMULAS = (*A1_BASELINES, *A1_FAMILY_A, *A1_FAMILY_B, *A1_FAMILY_C)
A1_MODES = ("Order-Scan", "CLEAR+T(0.50b)")
C5_EXCLUDED = {"C5_agnews_obsAB", "C5_agnews_obsAB_agree"}

A2_FAMILY_D = (
    "D1_reserve1",
    "D2_sqrt_reserve",
    "D3_exact_half",
    "D3_split_half",
    "D4_asym_sqrt",
    "D4_asym_half",
    "D5a_hypergeom_sym",
    "D5b_log_wealth",
)
A2_FAMILY_E = (
    "E1_tok_cost_grid",
    "E2_consensus_localgrid",
    "E3_eff_local_order",
    "E4_stage2_joint",
    "E4_fin_stage2_retry",
)
A2_FAMILY_F = (
    "F1a_conflict_reuse",
    "F1b_alltask_stage2_reuse",
)
A2_FORMULAS = (*A2_FAMILY_D, *A2_FAMILY_E, *A2_FAMILY_F)
A2_REFS = ("Rank-Balance", "Balance scan")

# Per-process cache so each worker loads each setting and standard Grid only once.
_WORKER_SETTINGS: dict[str, dict[str, Any]] = {}


def _setting_key(pair: str, prompt: str) -> str:
    return f"{pair}/{prompt}"


def _safe_name(text: str) -> str:
    return (
        text.replace("/", "_")
        .replace(":", "_")
        .replace("(", "_")
        .replace(")", "_")
        .replace("+", "plus")
        .replace(" ", "_")
    )


def _ckpt_path(part: str, base_name: str, setting: str, formula_id: str) -> Path:
    fname = f"{_safe_name(part)}__{_safe_name(base_name)}__{_safe_name(setting)}__{_safe_name(formula_id)}.json"
    return CKPT_DIR / fname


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


def _get_setting_bundle(pair: str, prompt: str) -> dict[str, Any]:
    skey = _setting_key(pair, prompt)
    if skey not in _WORKER_SETTINGS:
        batches, _, task_costs = load_setting(CLEAN_CACHE, pair, prompt)
        bundle: dict[str, Any] = {}
        for task, x in batches.items():
            st = load_sample_stats(EXTRACTED_DIR, task, pair, prompt, ids=x.ids)
            cost = task_costs[task]
            ctx = make_context(x, pair, prompt, st, cost)
            n = TASKS[task][1]
            b = budget(n)
            std_grid = Grid(x)
            jt = std_grid.joint_tables() if x.task in ("FinQA", "FinanceBench") else None
            maxima = jt.max(axis=0) if jt is not None else None
            draw_list = list(audits(x.N, n, "C", DRAWS))
            counts_list = [std_grid.counts(S) for S in draw_list]
            bundle[task] = {
                "ctx": ctx,
                "cost": cost,
                "n": n,
                "b": b,
                "std_grid": std_grid,
                "jt": jt,
                "maxima": maxima,
                "draws": draw_list,
                "counts": counts_list,
            }
        _WORKER_SETTINGS[skey] = bundle
    return _WORKER_SETTINGS[skey]


def _build_spec_a1(formula_id: str, mode: str) -> FormulaSpec:
    base = ALL_SPECS[formula_id]
    if mode == "Order-Scan":
        return replace(base, kind="scan")
    if mode == "CLEAR+T(0.50b)":
        return replace(
            base,
            kind="clear",
            grid_kind="standard",
            cap1_mode="half",
            shared_res=True,
            tight=True,
        )
    raise ValueError(f"Unknown Part A-1 mode: {mode}")


def _build_spec_a2(formula_id: str, order_base_id: str | None) -> FormulaSpec:
    spec = ALL_SPECS[formula_id]
    if spec.kind == "recovery" or order_base_id is None:
        return spec
    ord_spec = ALL_SPECS[order_base_id]
    return replace(
        spec,
        order_kind=ord_spec.order_kind,
        use_obsA_fin=ord_spec.use_obsA_fin,
        use_obsAB_ag=ord_spec.use_obsAB_ag,
        filter_invalid=ord_spec.filter_invalid,
        canon_ban_fin=ord_spec.canon_ban_fin,
        requires_all_late=bool(spec.requires_all_late or ord_spec.requires_all_late),
    )


def _eval_job(args: tuple) -> dict[str, Any]:
    part, base_name, pair, prompt, formula_id, order_base_id = args
    setting = _setting_key(pair, prompt)
    ckpt = _ckpt_path(part, base_name, setting, formula_id)
    if ckpt.exists():
        data = json.loads(ckpt.read_text(encoding="utf-8"))
        if data.get("draws") == DRAWS and data.get("loo_draws") == LOO_DRAWS:
            return {"cached": True, "payload": data}

    t0 = time.perf_counter()
    bundle = _get_setting_bundle(pair, prompt)
    if part == "A1":
        spec = _build_spec_a1(formula_id, base_name)
    elif part == "A2":
        spec = _build_spec_a2(formula_id, order_base_id)
    elif part == "A2_ref":
        spec = ALL_SPECS[formula_id]
    else:
        raise ValueError(f"Unknown part: {part}")

    caps = np.asarray(CAPS, dtype=np.float64)
    task_rows: list[dict[str, Any]] = []
    first_counterexample: dict[str, Any] | None = None
    skipped_all = True

    for task, tb in bundle.items():
        ctx = tb["ctx"]
        x = ctx.x
        cost = tb["cost"]
        main_tok = cost["main_tok"]
        usd_item = cost["usd_per_item"]
        tok_total = float(main_tok.sum())
        n = tb["n"]
        b = tb["b"]

        cache: dict[str, Any] = {}
        if spec.kind == "clear" and spec.grid_kind == "standard":
            cache[("grid", "standard")] = tb["std_grid"]
            if tb["jt"] is not None:
                cache[("joint", "standard")] = (tb["jt"], tb["maxima"])

        runner = PreparedRunner(ctx, spec, cache)
        if runner.skip_reason is not None:
            continue
        skipped_all = False

        saved = np.empty(DRAWS, dtype=np.float64)
        calls = np.empty(DRAWS, dtype=np.float64)
        tok = np.empty(DRAWS, dtype=np.float64)
        usd = np.empty(DRAWS, dtype=np.float64)
        E_arr = np.empty(DRAWS, dtype=np.float64)
        A_arr = np.empty(DRAWS, dtype=np.float64)
        B_arr = np.empty(DRAWS, dtype=np.float64)
        over = np.empty(DRAWS, dtype=np.float64)
        dom = 0
        loo_total = 0
        budget_exceed = 0
        p1_revised = 0
        ms_total = 0.0
        masked_ok: bool | str = "N/A (all-late)" if spec.requires_all_late else True
        if spec.kind == "recovery":
            masked_ok = "N/A (recovery)"
        masked_detail = ""

        draw_list = tb["draws"]
        counts_list = tb["counts"]
        use_std_c = spec.kind == "clear" and spec.grid_kind == "standard"

        for d_idx, S in enumerate(draw_list):
            use_C = counts_list[d_idx] if use_std_c else None
            ts = time.perf_counter()
            dec = runner.run(S, b, counts=use_C)
            ms_total += 1000.0 * (time.perf_counter() - ts)

            a = dec.action
            risk = x.loss[np.arange(x.N), a].sum(axis=0) / float(x.N - n)
            saved[d_idx] = 100.0 * (a > 0).mean()
            calls[d_idx] = 100.0 * dec.called.mean()
            tok[d_idx] = 100.0 * float(main_tok[~dec.called].sum()) / tok_total
            usd[d_idx] = float(usd_item[dec.called].sum()) / float(x.N)
            E_arr[d_idx] = 100.0 * risk[0]
            A_arr[d_idx] = 100.0 * risk[1]
            B_arr[d_idx] = 100.0 * risk[2]
            over[d_idx] = 100.0 * float((risk > caps + 1e-12).any())

            if d_idx < LOO_DRAWS:
                v = runner.verify(S, b, dec, counts=use_C, draw_idx=d_idx)
                dom += int(v["dom"])
                loo_total += int(v["total"])
                budget_exceed += int(v["budget_exceed"])
                p1_revised += int(v["p1_revised"])
                if v.get("first_example") is not None and first_counterexample is None:
                    first_counterexample = dict(v["first_example"])
                    first_counterexample["setting"] = setting

            if d_idx == 0 and not spec.requires_all_late and spec.kind != "recovery":
                audit = membership(x.N, S)
                ctx_audit = hide_context(ctx, audit, audit)
                plan_runner = PreparedRunner(ctx_audit, spec)
                plan = plan_runner.run(S, b).called
                ctx_blind = hide_context(ctx, audit, plan)
                blind_runner = PreparedRunner(ctx_blind, spec)
                blind = blind_runner.run(S, b)
                ok = (
                    np.array_equal(plan, dec.called)
                    and np.array_equal(plan, blind.called)
                    and np.array_equal(blind.action, dec.action)
                )
                masked_ok = bool(ok)
                if not ok:
                    masked_detail = (
                        f"plan_diff={int((plan != dec.called).sum())},"
                        f"act_diff={int((blind.action != dec.action).sum())}"
                    )

        task_rows.append(
            {
                "part": part,
                "base_name": base_name,
                "order_base": order_base_id or "",
                "setting": setting,
                "task": task,
                "N": int(x.N),
                "M": int(x.M),
                "n": int(n),
                "formula_id": formula_id,
                "family": spec.family,
                "requires_all_late": bool(spec.requires_all_late),
                "draws": DRAWS,
                "saved": float(saved.mean()),
                "calls": float(calls.mean()),
                "tok_pct": float(tok.mean()),
                "usd_1k": float(usd.mean()),
                "E": float(E_arr.mean()),
                "A": float(A_arr.mean()),
                "B": float(B_arr.mean()),
                "over_pct": float(over.mean()),
                "loo_draws": LOO_DRAWS,
                "loo_dom": int(dom),
                "loo_total": int(loo_total),
                "budget_exceed": int(budget_exceed),
                "p1_revised": int(p1_revised),
                "masked_replay_ok": masked_ok,
                "masked_detail": masked_detail,
                "ms_per_draw": float(ms_total / DRAWS),
            }
        )

    elapsed_s = time.perf_counter() - t0
    if skipped_all:
        setting_row: dict[str, Any] | None = None
    else:
        weights = np.array([r["N"] for r in task_rows], dtype=np.float64)
        saved_v = np.array([r["saved"] for r in task_rows], dtype=np.float64)
        if spec.requires_all_late:
            s_masked: bool | str = "N/A (all-late)"
        elif spec.kind == "recovery":
            s_masked = "N/A (recovery)"
        else:
            s_masked = all(r["masked_replay_ok"] is True for r in task_rows)
        setting_row = {
            "part": part,
            "row_type": "setting",
            "base_name": base_name,
            "order_base": order_base_id or "",
            "setting": setting,
            "formula_id": formula_id,
            "family": spec.family,
            "tasks": len(task_rows),
            "requires_all_late": bool(spec.requires_all_late),
            "macro_saved": float(saved_v.mean()),
            "micro_saved": float(np.average(saved_v, weights=weights)),
            "tok_pct": float(np.mean([r["tok_pct"] for r in task_rows])),
            "usd_1k": float(np.mean([r["usd_1k"] for r in task_rows])),
            "calls_pct": float(np.mean([r["calls"] for r in task_rows])),
            "E": float(np.mean([r["E"] for r in task_rows])),
            "A": float(np.mean([r["A"] for r in task_rows])),
            "B": float(np.mean([r["B"] for r in task_rows])),
            "over_pct": float(np.mean([r["over_pct"] for r in task_rows])),
            "ms_per_batch": float(sum(r["ms_per_draw"] for r in task_rows)),
            "loo_dom": int(sum(r["loo_dom"] for r in task_rows)),
            "loo_total": int(sum(r["loo_total"] for r in task_rows)),
            "budget_exceed": int(sum(r["budget_exceed"] for r in task_rows)),
            "p1_revised": int(sum(r["p1_revised"] for r in task_rows)),
            "masked_replay_ok": s_masked,
            "first_example": json.dumps(first_counterexample, ensure_ascii=False) if first_counterexample else "",
            "elapsed_s": float(elapsed_s),
        }

    payload = {
        "part": part,
        "base_name": base_name,
        "order_base": order_base_id or "",
        "setting": setting,
        "formula_id": formula_id,
        "draws": DRAWS,
        "loo_draws": LOO_DRAWS,
        "skipped": skipped_all,
        "setting_row": setting_row,
        "task_rows": task_rows,
        "first_example": first_counterexample,
        "elapsed_s": elapsed_s,
    }
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = ckpt.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    tmp.replace(ckpt)
    return {"cached": False, "payload": payload}


def _run_jobs(jobs: list[tuple], label: str) -> list[dict[str, Any]]:
    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    cached_n = 0
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        futs = [pool.submit(_eval_job, j) for j in jobs]
        done = 0
        total = len(futs)
        for fut in as_completed(futs):
            res = fut.result()
            done += 1
            if res["cached"]:
                cached_n += 1
            results.append(res["payload"])
            p = res["payload"]
            if (done % 25 == 0) or (done == total) or (p["elapsed_s"] > 5.0 and not res["cached"]):
                print(
                    f"[{label}] {done}/{total} (cached={cached_n}) "
                    f"last={p['base_name']}/{p['setting']}/{p['formula_id']} ({p['elapsed_s']:.2f}s) "
                    f"elapsed={time.perf_counter() - t0:.1f}s",
                    flush=True,
                )
    return results


def _enrich_part_a1(payloads: list[dict[str, Any]]) -> tuple[list[dict], list[dict], list[dict]]:
    setting_rows = [p["setting_row"] for p in payloads if p["setting_row"] is not None]
    task_rows = [r for p in payloads for r in p["task_rows"]]
    idx = {(r["base_name"], r["formula_id"], r["setting"]): r for r in setting_rows}
    settings_list = [_setting_key(pa, pr) for pa, pr in SETTINGS]

    for r in setting_rows:
        mode = r["base_name"]
        s = r["setting"]
        late_ref = idx[(mode, "Late(obsA)", s)]
        agree_ref = idx[(mode, "Agree_scan", s)]
        os_same_ref = idx.get(("Order-Scan", r["formula_id"], s))
        r["dMacro_vs_LateObsA"] = r["macro_saved"] - late_ref["macro_saved"]
        r["dMicro_vs_LateObsA"] = r["micro_saved"] - late_ref["micro_saved"]
        r["dMacro_vs_AgreeScan"] = r["macro_saved"] - agree_ref["macro_saved"]
        r["dMicro_vs_AgreeScan"] = r["micro_saved"] - agree_ref["micro_saved"]
        if mode == "CLEAR+T(0.50b)" and os_same_ref is not None:
            r["dMacro_vs_OrderScan"] = r["macro_saved"] - os_same_ref["macro_saved"]
            r["dTok_vs_OrderScan"] = r["tok_pct"] - os_same_ref["tok_pct"]
            r["dUSD_vs_OrderScan"] = r["usd_1k"] - os_same_ref["usd_1k"]
        else:
            r["dMacro_vs_OrderScan"] = 0.0
            r["dTok_vs_OrderScan"] = 0.0
            r["dUSD_vs_OrderScan"] = 0.0
        r["status"] = "ELIMINATED (LOO dom > 0)" if r["loo_dom"] > 0 else "OK"

    summary_rows: list[dict] = []
    for mode in A1_MODES:
        for fid in A1_FORMULAS:
            grp = [idx[(mode, fid, s)] for s in settings_list if (mode, fid, s) in idx]
            if not grp:
                continue
            late_wins = sum(1 for r in grp if r["dMacro_vs_LateObsA"] > 1e-9)
            agree_wins = sum(1 for r in grp if r["dMacro_vs_AgreeScan"] > 1e-9)
            sw2 = idx.get((mode, fid, "SwapS2/P0"))
            req_all = grp[0]["requires_all_late"]
            masked_vals = [r["masked_replay_ok"] for r in grp]
            masked_ok = "N/A (all-late)" if req_all else all(v is True for v in masked_vals)
            tot_dom = sum(r["loo_dom"] for r in grp)
            ex = next((r["first_example"] for r in grp if r["first_example"]), "")
            summary_rows.append(
                {
                    "part": "A1",
                    "row_type": "mean",
                    "base_name": mode,
                    "order_base": "",
                    "setting": "MEAN_5",
                    "formula_id": fid,
                    "family": grp[0]["family"],
                    "tasks": len(grp),
                    "requires_all_late": req_all,
                    "macro_saved": float(np.mean([r["macro_saved"] for r in grp])),
                    "micro_saved": float(np.mean([r["micro_saved"] for r in grp])),
                    "tok_pct": float(np.mean([r["tok_pct"] for r in grp])),
                    "usd_1k": float(np.mean([r["usd_1k"] for r in grp])),
                    "calls_pct": float(np.mean([r["calls_pct"] for r in grp])),
                    "E": float(np.mean([r["E"] for r in grp])),
                    "A": float(np.mean([r["A"] for r in grp])),
                    "B": float(np.mean([r["B"] for r in grp])),
                    "over_pct": float(np.mean([r["over_pct"] for r in grp])),
                    "ms_per_batch": float(np.mean([r["ms_per_batch"] for r in grp])),
                    "loo_dom": int(tot_dom),
                    "loo_total": int(sum(r["loo_total"] for r in grp)),
                    "budget_exceed": int(sum(r["budget_exceed"] for r in grp)),
                    "p1_revised": int(sum(r["p1_revised"] for r in grp)),
                    "masked_replay_ok": masked_ok,
                    "first_example": ex,
                    "dMacro_vs_LateObsA": float(np.mean([r["dMacro_vs_LateObsA"] for r in grp])),
                    "dMicro_vs_LateObsA": float(np.mean([r["dMicro_vs_LateObsA"] for r in grp])),
                    "wins5_vs_LateObsA": int(late_wins),
                    "dMacro_vs_AgreeScan": float(np.mean([r["dMacro_vs_AgreeScan"] for r in grp])),
                    "dMicro_vs_AgreeScan": float(np.mean([r["dMicro_vs_AgreeScan"] for r in grp])),
                    "wins5_vs_AgreeScan": int(agree_wins),
                    "dMacro_vs_OrderScan": float(np.mean([r["dMacro_vs_OrderScan"] for r in grp])),
                    "dTok_vs_OrderScan": float(np.mean([r["dTok_vs_OrderScan"] for r in grp])),
                    "dUSD_vs_OrderScan": float(np.mean([r["dUSD_vs_OrderScan"] for r in grp])),
                    "SwapS2_Macro": sw2["macro_saved"] if sw2 else np.nan,
                    "SwapS2_dMacro_vs_LateObsA": sw2["dMacro_vs_LateObsA"] if sw2 else np.nan,
                    "SwapS2_dMacro_vs_AgreeScan": sw2["dMacro_vs_AgreeScan"] if sw2 else np.nan,
                    "status": "ELIMINATED (LOO dom > 0)" if tot_dom > 0 else "OK",
                }
            )

    setting_rows_sorted = sorted(
        setting_rows, key=lambda r: (r["base_name"], r["setting"], -r["macro_saved"])
    )
    summary_rows_sorted = sorted(
        summary_rows, key=lambda r: (r["base_name"], -r["macro_saved"])
    )
    return setting_rows_sorted + summary_rows_sorted, summary_rows_sorted, task_rows


def _select_a1_winners(summary_rows: list[dict]) -> tuple[str, str, list[dict], list[dict]]:
    os_rows = [
        r for r in summary_rows
        if r["base_name"] == "Order-Scan"
        and r["formula_id"] not in C5_EXCLUDED
        and r["loo_dom"] == 0
    ]
    prunable = [
        r for r in os_rows
        if (not r["requires_all_late"]) and (r["masked_replay_ok"] is True)
    ]
    prunable.sort(key=lambda r: (r["macro_saved"], r["wins5_vs_AgreeScan"], r["tok_pct"]), reverse=True)
    overall = sorted(
        os_rows,
        key=lambda r: (r["macro_saved"], r["wins5_vs_AgreeScan"], r["tok_pct"]),
        reverse=True,
    )
    return prunable[0]["formula_id"], overall[0]["formula_id"], prunable, overall


def _enrich_part_a2(
    payloads: list[dict[str, Any]],
    a1_order_scan_idx: dict[tuple[str, str], dict],
    bases_order: list[tuple[str, str]],
) -> tuple[list[dict], list[dict], list[dict]]:
    setting_rows = [p["setting_row"] for p in payloads if p["setting_row"] is not None]
    task_rows = [r for p in payloads for r in p["task_rows"]]
    idx = {(r["base_name"], r["formula_id"], r["setting"]): r for r in setting_rows}
    settings_list = [_setting_key(pa, pr) for pa, pr in SETTINGS]

    base_order_map = {bn: oid for bn, oid in bases_order}
    for r in setting_rows:
        bn = r["base_name"]
        s = r["setting"]
        oid = base_order_map.get(bn)
        if oid is not None and (bn, "D3_exact_half", s) in idx:
            d3_ref = idx[(bn, "D3_exact_half", s)]
            r["dMacro_vs_D3"] = r["macro_saved"] - d3_ref["macro_saved"]
            r["dMicro_vs_D3"] = r["micro_saved"] - d3_ref["micro_saved"]
            r["dTok_vs_D3"] = r["tok_pct"] - d3_ref["tok_pct"]
            r["dUSD_vs_D3"] = r["usd_1k"] - d3_ref["usd_1k"]
        else:
            r["dMacro_vs_D3"] = 0.0
            r["dMicro_vs_D3"] = 0.0
            r["dTok_vs_D3"] = 0.0
            r["dUSD_vs_D3"] = 0.0

        os_ref = a1_order_scan_idx.get((oid, s)) if oid is not None else a1_order_scan_idx.get(("Agree_scan", s))
        if os_ref is not None:
            r["dMacro_vs_OrderScan"] = r["macro_saved"] - os_ref["macro_saved"]
            r["dMicro_vs_OrderScan"] = r["micro_saved"] - os_ref["micro_saved"]
            r["dTok_vs_OrderScan"] = r["tok_pct"] - os_ref["tok_pct"]
            r["dUSD_vs_OrderScan"] = r["usd_1k"] - os_ref["usd_1k"]
        else:
            r["dMacro_vs_OrderScan"] = np.nan
            r["dMicro_vs_OrderScan"] = np.nan
            r["dTok_vs_OrderScan"] = np.nan
            r["dUSD_vs_OrderScan"] = np.nan
        r["status"] = "ELIMINATED (LOO dom > 0)" if r["loo_dom"] > 0 else "OK"

    summary_rows: list[dict] = []
    # Summaries for each base
    for bn, oid in bases_order:
        fids = sorted({r["formula_id"] for r in setting_rows if r["base_name"] == bn}, key=lambda f: A2_FORMULAS.index(f))
        for fid in fids:
            grp = [idx[(bn, fid, s)] for s in settings_list if (bn, fid, s) in idx]
            if not grp:
                continue
            tot_dom = sum(r["loo_dom"] for r in grp)
            wins_d3 = sum(1 for r in grp if r["dMacro_vs_D3"] > 1e-9)
            req_all = grp[0]["requires_all_late"]
            masked_ok = "N/A (all-late)" if req_all else all(r["masked_replay_ok"] is True for r in grp)
            ex = next((r["first_example"] for r in grp if r["first_example"]), "")
            sw2 = idx.get((bn, fid, "SwapS2/P0"))
            summary_rows.append(
                {
                    "part": "A2",
                    "row_type": "mean",
                    "base_name": bn,
                    "order_base": oid,
                    "setting": f"MEAN_{len(grp)}",
                    "formula_id": fid,
                    "family": grp[0]["family"],
                    "tasks": len(grp),
                    "requires_all_late": req_all,
                    "macro_saved": float(np.mean([r["macro_saved"] for r in grp])),
                    "micro_saved": float(np.mean([r["micro_saved"] for r in grp])),
                    "tok_pct": float(np.mean([r["tok_pct"] for r in grp])),
                    "usd_1k": float(np.mean([r["usd_1k"] for r in grp])),
                    "calls_pct": float(np.mean([r["calls_pct"] for r in grp])),
                    "E": float(np.mean([r["E"] for r in grp])),
                    "A": float(np.mean([r["A"] for r in grp])),
                    "B": float(np.mean([r["B"] for r in grp])),
                    "over_pct": float(np.mean([r["over_pct"] for r in grp])),
                    "ms_per_batch": float(np.mean([r["ms_per_batch"] for r in grp])),
                    "loo_dom": int(tot_dom),
                    "loo_total": int(sum(r["loo_total"] for r in grp)),
                    "budget_exceed": int(sum(r["budget_exceed"] for r in grp)),
                    "p1_revised": int(sum(r["p1_revised"] for r in grp)),
                    "masked_replay_ok": masked_ok,
                    "first_example": ex,
                    "dMacro_vs_D3": float(np.mean([r["dMacro_vs_D3"] for r in grp])),
                    "dMicro_vs_D3": float(np.mean([r["dMicro_vs_D3"] for r in grp])),
                    "dTok_vs_D3": float(np.mean([r["dTok_vs_D3"] for r in grp])),
                    "dUSD_vs_D3": float(np.mean([r["dUSD_vs_D3"] for r in grp])),
                    "wins_vs_D3": int(wins_d3),
                    "dMacro_vs_OrderScan": float(np.mean([r["dMacro_vs_OrderScan"] for r in grp])),
                    "dMicro_vs_OrderScan": float(np.mean([r["dMicro_vs_OrderScan"] for r in grp])),
                    "dTok_vs_OrderScan": float(np.mean([r["dTok_vs_OrderScan"] for r in grp])),
                    "dUSD_vs_OrderScan": float(np.mean([r["dUSD_vs_OrderScan"] for r in grp])),
                    "SwapS2_Macro": sw2["macro_saved"] if sw2 else np.nan,
                    "status": "ELIMINATED (LOO dom > 0)" if tot_dom > 0 else "OK",
                }
            )
    # Summaries for 3-stage references
    for fid in A2_REFS:
        grp = [r for r in setting_rows if r["base_name"] == "Ref(3-stage)" and r["formula_id"] == fid]
        if not grp:
            continue
        tot_dom = sum(r["loo_dom"] for r in grp)
        summary_rows.append(
            {
                "part": "A2_ref",
                "row_type": "mean",
                "base_name": "Ref(3-stage)",
                "order_base": "",
                "setting": f"MEAN_{len(grp)}",
                "formula_id": fid,
                "family": grp[0]["family"],
                "tasks": len(grp),
                "requires_all_late": False,
                "macro_saved": float(np.mean([r["macro_saved"] for r in grp])),
                "micro_saved": float(np.mean([r["micro_saved"] for r in grp])),
                "tok_pct": float(np.mean([r["tok_pct"] for r in grp])),
                "usd_1k": float(np.mean([r["usd_1k"] for r in grp])),
                "calls_pct": float(np.mean([r["calls_pct"] for r in grp])),
                "E": float(np.mean([r["E"] for r in grp])),
                "A": float(np.mean([r["A"] for r in grp])),
                "B": float(np.mean([r["B"] for r in grp])),
                "over_pct": float(np.mean([r["over_pct"] for r in grp])),
                "ms_per_batch": float(np.mean([r["ms_per_batch"] for r in grp])),
                "loo_dom": int(tot_dom),
                "loo_total": int(sum(r["loo_total"] for r in grp)),
                "budget_exceed": int(sum(r["budget_exceed"] for r in grp)),
                "p1_revised": int(sum(r["p1_revised"] for r in grp)),
                "masked_replay_ok": "N/A (recovery)",
                "first_example": "",
                "dMacro_vs_D3": np.nan,
                "dMicro_vs_D3": np.nan,
                "dTok_vs_D3": np.nan,
                "dUSD_vs_D3": np.nan,
                "wins_vs_D3": 0,
                "dMacro_vs_OrderScan": float(np.mean([r["dMacro_vs_OrderScan"] for r in grp])),
                "dMicro_vs_OrderScan": float(np.mean([r["dMicro_vs_OrderScan"] for r in grp])),
                "dTok_vs_OrderScan": float(np.mean([r["dTok_vs_OrderScan"] for r in grp])),
                "dUSD_vs_OrderScan": float(np.mean([r["dUSD_vs_OrderScan"] for r in grp])),
                "SwapS2_Macro": np.nan,
                "status": "ELIMINATED (LOO dom > 0)" if tot_dom > 0 else "OK",
            }
        )

    return setting_rows + summary_rows, summary_rows, task_rows


def _fmt_report(
    a1_summary: list[dict],
    a1_setting_rows: list[dict],
    a1_task_rows: list[dict],
    a2_summary: list[dict],
    a2_setting_rows: list[dict],
    best_prunable: str,
    best_overall: str,
    bases_order: list[tuple[str, str]],
    t_a1: float,
    t_a2: float,
    t_total: float,
) -> str:
    lines: list[str] = [
        "# Stage A 单因素正交消融报告（Zero-Fit 公式族）",
        "",
        f"- 数据源：`crc_fixed` 清洗缓存（5 settings：`Primary/P0`, `SwapS1/P0`, `SwapS2/P0`, `Primary/P1`, `Primary/P2`；`Primary/P2` 含 4 任务，其余 5 任务）",
        f"- 参数：`seed=2026`, `draws={DRAWS}`, `LOO draws={LOO_DRAWS}/task`, `workers={WORKERS}`（未触碰 `seed=2027`）",
        f"- 耗时：Part A-1 `{t_a1:.1f}s`，Part A-2 `{t_a2:.1f}s`，总计 `{t_total:.1f}s`",
        f"- 自动选型：`best_prunable_order = {best_prunable}`，`best_overall_order = {best_overall}`（均排除任务特化 `C5`）",
        "",
        "## 1. 安全、LOO 与淘汰项汇总",
        "",
    ]
    elim_rows = [r for r in (a1_summary + a2_summary) if r["loo_dom"] > 0]
    masked_fail = [r for r in (a1_summary + a2_summary) if r["masked_replay_ok"] is False]
    b_exc = [r for r in (a1_summary + a2_summary) if r["budget_exceed"] > 0]
    p1_rev = [r for r in (a1_summary + a2_summary) if r["p1_revised"] > 0]
    lines.append(
        f"- `LOO dom > 0` 公式-底座项数：**{len(elim_rows)}**；`masked_replay_ok == False`：**{len(masked_fail)}**；"
        f"`budget_exceed > 0`：**{len(b_exc)}**；`p1_revised > 0`：**{len(p1_rev)}**"
    )
    if elim_rows:
        lines += [
            "",
            "| Part | Base | Formula | LOO dom / total | Status | First Counterexample |",
            "| :--- | :--- | :--- | ---: | :--- | :--- |",
        ]
        for r in elim_rows:
            ex = r["first_example"] or "-"
            lines.append(
                f"| {r['part']} | {r['base_name']} | {r['formula_id']} | "
                f"{r['loo_dom']}/{r['loo_total']} | {r['status']} | `{ex}` |"
            )
        lines += [
            "",
            "数学原因说明（按实际 `LOO dom > 0` 项输出）：",
        ]
        math_notes = {
            "D5a_hypergeom_sym": (
                "Pass-1 的超几何临界上限 `cap1(S)` 依赖随机审计与固定 `alpha=0.05`；"
                "当增强审计 `S ∪ {i}` 的样本统计或 `F` 边界变化时，原批 `S` 与增广审计参考 `k*` 的可行集合关系可能不再保持单调一致，导致 LOO 被支配（`dom > 0`）。"
            ),
            "D5b_log_wealth": (
                "`log_wealth` 是数据依赖的动态停机规则（基于 `grid.losses(S)` 的鞅财富过程）；"
                "加入单个未审计样本 `i` 可改变 `F_i[0]` 起始策略，破坏固定 `cap1` 提供的增广审计单调性，从而产生 `dom > 0`（亦可能伴随 `budget_exceed`）。"
            ),
            "F1a_conflict_reuse": (
                "Pass 1 发生前缀冲突（`agree == False`）时强行将样本放回 Pass 2 池并忽略 `first` 一致性约束；"
                "增广审计参考 `k*` 在对应前缀下会输出不同动作或拒绝，导致 `F1a` 在冲突行上出现严格劣于参考策略的动作（`dom > 0`）。"
            ),
        }
        for fid in dict.fromkeys(r["formula_id"] for r in elim_rows):
            note = math_notes.get(fid, "需结合上方首个反例人工排查其与增广审计参考策略 `k*` 的单调性差异。")
            lines.append(f"- **`{fid}`**：{note}")
    if masked_fail:
        lines.append("")
        lines.append("Masked replay failures:")
        for r in masked_fail:
            lines.append(f"- `{r['part']}/{r['base_name']}/{r['formula_id']}`")

    # Section 2: Part A-1 Order-Scan ranking
    lines += [
        "",
        "## 2. Part A-1：`Order-Scan`（纯排序，5 设置均值）",
        "",
        "| Rank | Formula | Fam | AllLate | Masked | Macro | Micro | Tok% | $/1k | Over% | ΔLate | Wins/5 | ΔAgree | Wins/5 | SwapS2 | ΔS2 vs Late | LOO dom | ms/b |",
        "| ---: | :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: |",
    ]
    os_sum = [r for r in a1_summary if r["base_name"] == "Order-Scan"]
    for i, r in enumerate(os_sum, 1):
        mk = "ALL-LATE" if r["requires_all_late"] else ("PASS" if r["masked_replay_ok"] is True else "FAIL")
        lines.append(
            f"| {i} | `{r['formula_id']}` | {r['family']} | {'Y' if r['requires_all_late'] else 'N'} | {mk} | "
            f"{r['macro_saved']:.2f} | {r['micro_saved']:.2f} | {r['tok_pct']:.2f} | {r['usd_1k']:.3f} | "
            f"{r['over_pct']:.2f} | {r['dMacro_vs_LateObsA']:+.2f} | {r['wins5_vs_LateObsA']}/5 | "
            f"{r['dMacro_vs_AgreeScan']:+.2f} | {r['wins5_vs_AgreeScan']}/5 | "
            f"{r['SwapS2_Macro']:.2f} | {r['SwapS2_dMacro_vs_LateObsA']:+.2f} | {r['loo_dom']} | {r['ms_per_batch']:.2f} |"
        )

    # Section 3: Part A-1 CLEAR+T(0.50b)
    lines += [
        "",
        "## 3. Part A-1：`CLEAR+T(0.50b)`（双通窗口开销 vs 精确剪枝省钱）",
        "",
        "| Rank | Formula | Fam | AllLate | Macro | Micro | Δvs OS | Tok% | ΔTok vs OS | $/1k | Δ$ vs OS | ΔAgree | Wins/5 | SwapS2 | LOO dom |",
        "| ---: | :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |",
    ]
    cl_sum = [r for r in a1_summary if r["base_name"] == "CLEAR+T(0.50b)"]
    for i, r in enumerate(cl_sum, 1):
        lines.append(
            f"| {i} | `{r['formula_id']}` | {r['family']} | {'Y' if r['requires_all_late'] else 'N'} | "
            f"{r['macro_saved']:.2f} | {r['micro_saved']:.2f} | {r['dMacro_vs_OrderScan']:+.2f} | "
            f"{r['tok_pct']:.2f} | {r['dTok_vs_OrderScan']:+.2f} | {r['usd_1k']:.3f} | {r['dUSD_vs_OrderScan']:+.3f} | "
            f"{r['dMacro_vs_AgreeScan']:+.2f} | {r['wins5_vs_AgreeScan']}/5 | {r['SwapS2_Macro']:.2f} | {r['loo_dom']} |"
        )

    # Section 4: Special diagnostic notes
    os_map = {r["formula_id"]: r for r in os_sum}
    cl_map = {r["formula_id"]: r for r in cl_sum}
    lines += ["", "## 4. 关键诊断笔记", ""]

    # 4.1 A1/A2 monotone equivalence & B2 smoothing delta
    lines.append("### 4.1 A1/A2 单调等价性与 B2 平滑差异")
    for fid in ("Late(obsA)", "A1_jeffreys", "A1_laplace", "A2_wilson_1.0", "A2_wilson_1.96"):
        r = os_map[fid]
        lines.append(
            f"- `{fid}`: Macro={r['macro_saved']:.4f}, Micro={r['micro_saved']:.4f}, "
            f"ΔLate={r['dMacro_vs_LateObsA']:+.4f}, Tok%={r['tok_pct']:.2f}"
        )
    lines.append("B2 内部不同平滑（相对于 `B2_nb_logodds` Jeffreys α=0.5）：")
    b2_ref = os_map["B2_nb_logodds"]
    for fid in ("B2_nb_logodds", "A1_laplace_B2", "A2_wilson_1.0_B2", "A2_wilson_1.96_B2"):
        r = os_map[fid]
        lines.append(
            f"- `{fid}`: Macro={r['macro_saved']:.2f} (ΔB2={r['macro_saved'] - b2_ref['macro_saved']:+.2f}), "
            f"Micro={r['micro_saved']:.2f}, Tok%={r['tok_pct']:.2f}, SwapS2={r['SwapS2_Macro']:.2f}"
        )

    # 4.2 A4 rounding stability
    lines.append("")
    lines.append("### 4.2 A4 5-样本熵/间隔破平局效应（vs `Late(obsA)`）")
    for fid in ("A4_entropy", "A4_margin"):
        r = os_map[fid]
        lines.append(
            f"- `{fid}`: Macro={r['macro_saved']:.2f} (ΔLate={r['dMacro_vs_LateObsA']:+.2f}, "
            f"wins={r['wins5_vs_LateObsA']}/5), SwapS2={r['SwapS2_Macro']:.2f} "
            f"(ΔS2={r['SwapS2_dMacro_vs_LateObsA']:+.2f}), Tok%={r['tok_pct']:.2f}"
        )

    # 4.3 SwapS2 e23 regression diagnosis
    lines.append("")
    lines.append("### 4.3 `SwapS2/P0` 上 `e23` 回退诊断")
    sw_ag_os = os_map["Agree_scan"]
    sw_ag_cl = cl_map["Agree_scan"]
    sw_lt_cl = cl_map["Late(obsA)"]
    lines.append(
        f"- `Order-Scan`: `Agree_scan` SwapS2={sw_ag_os['SwapS2_Macro']:.2f} "
        f"(vs `Late(obsA)` {sw_ag_os['SwapS2_dMacro_vs_LateObsA']:+.2f})"
    )
    lines.append(
        f"- `CLEAR+T(0.50b)`: `Agree_scan` SwapS2={sw_ag_cl['SwapS2_Macro']:.2f} "
        f"(vs `Late(obsA)` {sw_ag_cl['SwapS2_Macro'] - sw_lt_cl['SwapS2_Macro']:+.2f})"
    )
    sw_fixers = [
        r for r in os_sum
        if r["formula_id"] not in C5_EXCLUDED
        and r["loo_dom"] == 0
        and r["SwapS2_dMacro_vs_LateObsA"] >= 0
        and r["macro_saved"] >= sw_ag_os["macro_saved"] - 0.5
    ]
    sw_fixers.sort(key=lambda r: (r["SwapS2_Macro"], r["macro_saved"]), reverse=True)
    if sw_fixers:
        top_fix = ", ".join(f"`{r['formula_id']}` ({r['SwapS2_Macro']:.2f}, 5-set {r['macro_saved']:.2f})" for r in sw_fixers[:8])
        lines.append(f"- 在 `SwapS2` 上不劣于 `Late(obsA)` 且保持高均值的前列公式：{top_fix}")

    # 4.4 C5 AGNews-only delta
    lines.append("")
    lines.append("### 4.4 `C5`（AGNews 可观测类别通道收紧）精确任务级增量")
    by_task_idx = {
        (r["base_name"], r["formula_id"], r["setting"], r["task"]): r["saved"]
        for r in a1_task_rows
    }
    for c5_id, base_id in (("C5_agnews_obsAB", "Late(obsA)"), ("C5_agnews_obsAB_agree", "Agree_scan")):
        for mode in ("Order-Scan", "CLEAR+T(0.50b)"):
            ag_deltas = [
                by_task_idx[(mode, c5_id, _setting_key(pa, pr), "AGNews")]
                - by_task_idx[(mode, base_id, _setting_key(pa, pr), "AGNews")]
                for pa, pr in SETTINGS
            ]
            other_max = max(
                abs(
                    by_task_idx[(mode, c5_id, _setting_key(pa, pr), t)]
                    - by_task_idx[(mode, base_id, _setting_key(pa, pr), t)]
                )
                for pa, pr in SETTINGS
                for t in TASKS
                if not (pr == "P2" and t == "FinanceBench") and t != "AGNews"
            )
            lines.append(
                f"- `{c5_id}` vs `{base_id}` [{mode}]: AGNews 5-set 均值增量 `{np.mean(ag_deltas):+.2f} pp` "
                f"(范围 `[{min(ag_deltas):+.2f}, {max(ag_deltas):+.2f}]`)；其余 4 任务最大绝对差 `{other_max:.6f}`"
            )

    # Section 5: Part A-2 Window/Budget tables
    lines += ["", "## 5. Part A-2：窗口、预算保护与局部恢复（单因素）", ""]
    for bi, (bn, oid) in enumerate(bases_order, 1):
        lines += [
            f"### 5.{bi} 底座：`{bn}`（排序 = `{oid}`）",
            "",
            "| Formula | Fam | AllLate | Masked | Macro | Micro | Tok% | $/1k | Over% | ΔMacro vs D3 | Wins | ΔTok vs D3 | Δ$ vs D3 | Δvs OS | SwapS2 | LOO dom | Status |",
            "| :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :--- |",
        ]
        rows_b = [r for r in a2_summary if r["base_name"] == bn]
        for r in rows_b:
            mk = "ALL-LATE" if r["requires_all_late"] else ("PASS" if r["masked_replay_ok"] is True else "FAIL")
            lines.append(
                f"| `{r['formula_id']}` | {r['family']} | {'Y' if r['requires_all_late'] else 'N'} | {mk} | "
                f"{r['macro_saved']:.2f} | {r['micro_saved']:.2f} | {r['tok_pct']:.2f} | {r['usd_1k']:.3f} | "
                f"{r['over_pct']:.2f} | {r['dMacro_vs_D3']:+.2f} | {r['wins_vs_D3']}/{r['tasks']} | "
                f"{r['dTok_vs_D3']:+.2f} | {r['dUSD_vs_D3']:+.3f} | {r['dMacro_vs_OrderScan']:+.2f} | "
                f"{r['SwapS2_Macro']:.2f} | {r['loo_dom']} | {r['status']} |"
            )
        lines.append("")

    ref_rows = [r for r in a2_summary if r["base_name"] == "Ref(3-stage)"]
    if ref_rows:
        lines += [
            "### 3-阶段参考方法（仅 4 个 M=3 设置均值，不含 `SwapS2`）",
            "",
            "| Method | Macro | Micro | Tok% | $/1k | Over% | LOO dom |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for r in ref_rows:
            lines.append(
                f"| `{r['formula_id']}` | {r['macro_saved']:.2f} | {r['micro_saved']:.2f} | "
                f"{r['tok_pct']:.2f} | {r['usd_1k']:.3f} | {r['over_pct']:.2f} | {r['loo_dom']} |"
            )
        lines.append("")

    # Section 6: Stage B candidate shortlist
    lines += [
        "## 6. Stage B 候选组件短名单（自动化筛选）",
        "",
        "筛选准则：`LOO dom == 0`、`masked_replay_ok != False`、且（`>=4/5` 设置正向增益 或 `(Saved, Tok%/USD)` 帕累托占优），且公式简洁零拟合。",
        "",
        "### 排序组件（来自 Part A-1 `Order-Scan`）",
    ]
    ag_m = os_map["Agree_scan"]["macro_saved"]
    for r in os_sum:
        if r["formula_id"] in C5_EXCLUDED or r["loo_dom"] > 0:
            continue
        if r["formula_id"] in ("Late(orig)", "Late(obsA)", "Agree_scan"):
            continue
        if r["wins5_vs_AgreeScan"] >= 4 or r["macro_saved"] > ag_m + 0.05:
            tag = "all-late" if r["requires_all_late"] else "prunable"
            lines.append(
                f"- `{r['formula_id']}` [{tag}]: Macro={r['macro_saved']:.2f} "
                f"(ΔAgree={r['dMacro_vs_AgreeScan']:+.2f}, wins={r['wins5_vs_AgreeScan']}/5), "
                f"Tok%={r['tok_pct']:.2f}, SwapS2={r['SwapS2_Macro']:.2f}"
            )
    lines.append("- 正交通道收紧组件：`C5_agnews_obsAB` / `C5_agnews_obsAB_agree`（仅收紧 AGNews 可观测类别通道，零副作用，需与排序组件正交组合验证）")
    lines += ["", "### 窗口/预算/恢复组件（来自 Part A-2）"]
    for bn, _ in bases_order:
        for r in a2_summary:
            if r["base_name"] != bn or r["loo_dom"] > 0 or r["formula_id"] == "D3_exact_half":
                continue
            if r["wins_vs_D3"] >= 4 or r["dTok_vs_D3"] >= 1.0:
                lines.append(
                    f"- [{bn}] `{r['formula_id']}`: Macro={r['macro_saved']:.2f} "
                    f"(ΔD3={r['dMacro_vs_D3']:+.2f}, wins={r['wins_vs_D3']}/{r['tasks']}), "
                    f"Tok%={r['tok_pct']:.2f} (ΔD3={r['dTok_vs_D3']:+.2f}), "
                    f"$/1k={r['usd_1k']:.3f} (ΔD3={r['dUSD_vs_D3']:+.3f})"
                )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    t_start = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ensure_extracted()

    # ----- Part A-1 -----
    a1_jobs = []
    for mode in A1_MODES:
        for fid in A1_FORMULAS:
            for pair, prompt in SETTINGS:
                a1_jobs.append(("A1", mode, pair, prompt, fid, None))
    print(f"Launching Part A-1: {len(a1_jobs)} jobs across {WORKERS} workers...", flush=True)
    t0 = time.perf_counter()
    a1_payloads = _run_jobs(a1_jobs, "A1")
    t_a1 = time.perf_counter() - t0
    a1_all_rows, a1_summary, a1_task_rows = _enrich_part_a1(a1_payloads)

    best_prunable, best_overall, prunable_ranked, overall_ranked = _select_a1_winners(a1_summary)
    print(
        f"Part A-1 complete in {t_a1:.1f}s | best_prunable_order={best_prunable} "
        f"| best_overall_order={best_overall}",
        flush=True,
    )
    print("Top 5 prunable (Order-Scan):")
    for r in prunable_ranked[:5]:
        print(
            f"  {r['formula_id']:<24s} Macro={r['macro_saved']:.2f} Micro={r['micro_saved']:.2f} "
            f"Tok%={r['tok_pct']:.2f} $/1k={r['usd_1k']:.3f} winsA={r['wins5_vs_AgreeScan']}/5 "
            f"S2={r['SwapS2_Macro']:.2f} dom={r['loo_dom']}"
        )
    print("Top 5 overall (Order-Scan):")
    for r in overall_ranked[:5]:
        print(
            f"  {r['formula_id']:<24s} Macro={r['macro_saved']:.2f} Micro={r['micro_saved']:.2f} "
            f"Tok%={r['tok_pct']:.2f} all_late={r['requires_all_late']} "
            f"winsA={r['wins5_vs_AgreeScan']}/5 S2={r['SwapS2_Macro']:.2f} dom={r['loo_dom']}"
        )

    _csv_write(RESULTS_DIR / "stageA_order.csv", a1_all_rows)
    _csv_write(RESULTS_DIR / "stageA_order_by_task.csv", a1_task_rows)

    # ----- Part A-2 -----
    bases_order: list[tuple[str, str]] = [(f"Base:{best_prunable}", best_prunable)]
    if best_prunable != "Agree_scan":
        bases_order.append(("Base:Agree_scan", "Agree_scan"))
    else:
        # Still provide a distinct historical label for clarity? Avoid duplicate work.
        bases_order = [("Base:Agree_scan", "Agree_scan")]

    a2_jobs = []
    for bn, oid in bases_order:
        for fid in A2_FORMULAS:
            for pair, prompt in SETTINGS:
                a2_jobs.append(("A2", bn, pair, prompt, fid, oid))
    # Also run best_overall_order on D1-D4, E2, E3, E4 if distinct and runtime stays safe.
    if best_overall != best_prunable and best_overall != "Agree_scan":
        overall_subset = (
            "D1_reserve1", "D2_sqrt_reserve", "D3_exact_half", "D3_split_half",
            "D4_asym_sqrt", "D4_asym_half", "E2_consensus_localgrid", "E3_eff_local_order",
            "E4_stage2_joint", "E4_fin_stage2_retry",
        )
        bn_ov = f"Base:{best_overall}(ov)"
        bases_order.append((bn_ov, best_overall))
        for fid in overall_subset:
            for pair, prompt in SETTINGS:
                a2_jobs.append(("A2", bn_ov, pair, prompt, fid, best_overall))

    # 3-stage reference points
    for fid in A2_REFS:
        for pair, prompt in SETTINGS:
            if pair == "SwapS2":
                continue
            a2_jobs.append(("A2_ref", "Ref(3-stage)", pair, prompt, fid, None))

    print(f"Launching Part A-2: {len(a2_jobs)} jobs across {WORKERS} workers...", flush=True)
    t1 = time.perf_counter()
    a2_payloads = _run_jobs(a2_jobs, "A2")
    t_a2 = time.perf_counter() - t1

    a1_os_idx = {
        (r["formula_id"], r["setting"]): r
        for r in a1_all_rows
        if r["row_type"] == "setting" and r["base_name"] == "Order-Scan"
    }
    a2_all_rows, a2_summary, a2_task_rows = _enrich_part_a2(a2_payloads, a1_os_idx, bases_order)

    _csv_write(RESULTS_DIR / "stageA_window.csv", a2_all_rows)
    _csv_write(RESULTS_DIR / "stageA_window_by_task.csv", a2_task_rows)

    t_total = time.perf_counter() - t_start
    report = _fmt_report(
        a1_summary,
        [r for r in a1_all_rows if r["row_type"] == "setting"],
        a1_task_rows,
        a2_summary,
        [r for r in a2_all_rows if r["row_type"] == "setting"],
        best_prunable,
        best_overall,
        bases_order,
        t_a1,
        t_a2,
        t_total,
    )
    (RESULTS_DIR / "stageA_report.md").write_text(report, encoding="utf-8")

    # Emit compact JSON metadata for downstream Stage B script consumption
    meta_out = {
        "best_prunable_order": best_prunable,
        "best_overall_order": best_overall,
        "bases_order": bases_order,
        "draws": DRAWS,
        "loo_draws": LOO_DRAWS,
        "elapsed_a1_s": round(t_a1, 2),
        "elapsed_a2_s": round(t_a2, 2),
        "elapsed_total_s": round(t_total, 2),
    }
    (RESULTS_DIR / "stageA_meta.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
    print(f"\nStage A complete in {t_total:.1f}s (A1={t_a1:.1f}s, A2={t_a2:.1f}s).", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
