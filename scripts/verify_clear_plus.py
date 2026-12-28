"""Verification suite for production ``src.clear_plus`` and ``src.core.route``.

Checks:
1. Exact reproduction vs ``code/results/formula_search/stageC/summary_500.csv``
   (and ``by_task_500.csv``) on ``seed=2027, 500 draws`` for ``Primary/P0`` and
   ``SwapS2/P0`` (``|dSaved%| < 1e-4``, ``|dTok%| < 1e-4``, ``|d$/1k| < 1e-4``)
   with ``sample_stats`` loaded.
2. Legacy regression check: ``route(x, S, "CLEAR")``, ``route(x, S, "Rank-Balance")``,
   ``route(x, S, "Balance scan")``, and ``monotone("Late scan", x, S)`` (plus
   ``route(x, S, "Late scan lazy")``) are 100% unchanged, and ``route()`` matches
   ``ClearPlusRouter(..., sample_margin=None)`` for all 8 unified methods.
3. Full safety suite on all 5 locked methods across ``Primary/P0`` (5 tasks) and
   ``SwapS2/P0`` (FinQA, AGNews), both WITH ``sample_margin`` and WITH
   ``sample_margin=None`` (1-draw sanity check when ``None``):
   - Independent LOO (``dom=0``, ``budget_exceed=0``, ``p1_revised=0``, 10 draws/task)
   - Label-Blindness (flip unaudited ``gold``, ``loss[:,:,0]``, ``loss[:,:,2]``;
     and ``loss[:,:,1]`` on non-FIN tasks)
   - Masked-Replay Honesty (``hide(audit, audit) -> plan``, ``hide(audit, plan) -> blind``)
   - Permutation-Invariance (``max_diff < 1e-10``)
"""
from __future__ import annotations

import csv
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
import time

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import numpy as np

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from src.baselines import monotone  # noqa: E402
from src.clear_plus import (  # noqa: E402
    LOCKED_METHODS,
    METHODS,
    SPECS,
    ClearPlusRouter,
    ConflictFreeLocalGrid,
    compute_cap1,
    compute_rank_keys,
    sym_skew_guard,
)
from src.core import Batch, CAPS, Decision, Grid, Window, budget, membership, route, tie_keys  # noqa: E402
from src.recovery import Router  # noqa: E402
from src.scoring import FIN, TASKS  # noqa: E402
from tools.cache import load as cache_load  # noqa: E402

CLEAN_CACHE = CODE_DIR / "results" / "crc_fixed" / "original" / "data" / "cascades"
SAMPLE_STATS_DIR = CODE_DIR / "results" / "formula_search" / "sample_stats"
STAGEC_SUMMARY = CODE_DIR / "results" / "formula_search" / "stageC" / "summary_500.csv"
STAGEC_BY_TASK = CODE_DIR / "results" / "formula_search" / "stageC" / "by_task_500.csv"

BLIND_SEED = 2027
DRAWS = 500
LOO_DRAWS = 10
TOL_METRIC = 1e-4
TOL_PERM = 1e-10
TASK_ORDER = tuple(TASKS.keys())
SAFETY_KEYS = (
    ("Primary/P0", "FinQA"),
    ("Primary/P0", "FinanceBench"),
    ("Primary/P0", "HotpotQA"),
    ("Primary/P0", "SST-2"),
    ("Primary/P0", "AGNews"),
    ("SwapS2/P0", "FinQA"),
    ("SwapS2/P0", "AGNews"),
)


# ---------------------------------------------------------------------------
# Local data loaders (zero dependency on experiments_zero_fit)
# ---------------------------------------------------------------------------

def _load_setting_data(pair: str, prompt: str) -> dict[str, tuple[Batch, np.ndarray, np.ndarray, np.ndarray]]:
    """Return {task: (x, main_tok, usd_per_item, margin)} for (pair, prompt)."""
    meta = json.loads((CLEAN_CACHE / "pricing_and_meta.json").read_text(encoding="utf-8"))
    role = "swap" if pair == "SwapS1" else "terra"
    price = meta["prices_per_million"][role]
    rate_vec = np.array([price["in"], price["out"]], dtype=np.float64)
    out: dict[str, tuple[Batch, np.ndarray, np.ndarray, np.ndarray]] = {}
    for task in TASK_ORDER:
        x = cache_load(CLEAN_CACHE, task, pair, prompt)
        main_tok = x.tok[:, -1].sum(axis=1)
        samp = np.array(meta["sampling"][f"{task}/{role}"], dtype=np.float64)
        usage = x.tok[:, -1].astype(np.float64) + samp
        usd_per_item = (usage @ rate_vec) / 1000.0
        st_path = SAMPLE_STATS_DIR / f"{task}__{pair}__{prompt}.npz"
        with np.load(st_path, allow_pickle=False) as st:
            ids = st["ids"]
            margin = st["margin"]
        if not np.array_equal(ids, x.ids.astype(str)):
            id_map = {str(uid): i for i, uid in enumerate(ids)}
            idx = np.array([id_map[str(uid)] for uid in x.ids], dtype=int)
            margin = margin[idx]
        out[task] = (x, main_tok, usd_per_item, margin)
    return out


def _blind_audits(N: int, n: int, draws: int, seed: int = BLIND_SEED) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [rng.permutation(N)[:n] for _ in range(draws)]


# ---------------------------------------------------------------------------
# Independent safety helpers
# ---------------------------------------------------------------------------

def _flip_unaudited(x: Batch, audit: np.ndarray) -> Batch:
    I = ~audit
    gold = x.gold.copy()
    loss = x.loss.copy()
    gold[I] = None
    loss[I, :, 0] = 1 - loss[I, :, 0]
    loss[I, :, 2] = 1 - loss[I, :, 2]
    if x.task not in FIN:
        loss[I, :, 1] = 1 - loss[I, :, 1]
    return replace(x, gold=gold, loss=loss)


def _hide_batch_and_margin(
    x: Batch, margin: np.ndarray | None, audit: np.ndarray, visible: np.ndarray
) -> tuple[Batch, np.ndarray | None]:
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
    if margin is None:
        return y, None
    mg = margin.copy()
    mg[~visible, -1] = 0.0
    return y, mg


def _verify_loo_independent(
    router: ClearPlusRouter,
    S: np.ndarray,
    b: np.ndarray,
    dec: Decision,
    *,
    counts: np.ndarray | None = None,
) -> dict[str, int]:
    """Independent vectorized augmented-audit LOO verifier."""
    x = router.x
    audit = membership(x.N, S)
    assert not (dec.action[S] != 0).any(), f"{router.method}/{x.task}: admitted audited item"
    assert dec.called[S].all(), f"{router.method}/{x.task}: skipped audited item"
    assert not ((dec.action == x.M) & ~dec.called).any(), f"{router.method}/{x.task}: late action without call"
    p1_revised = int(((dec.p1 != 0) & (dec.action != dec.p1)).any()) if dec.p1 is not None else 0

    I = np.flatnonzero(~audit)
    V = np.column_stack((np.broadcast_to(S, (len(I), len(S))), I))
    b_arr = np.asarray(b, dtype=np.int64)
    row = np.arange(len(I))

    if router.grid is None:
        a = np.zeros(V.shape, dtype=np.int8)
        balance = np.broadcast_to(b_arr, (len(I), len(b_arr))).copy()
    else:
        cap1_arr = np.asarray(router._get_cap1(b_arr), dtype=np.int64)
        C_S = router.grid.counts(S) if counts is None else counts
        if cap1_arr.ndim == 2:
            F = np.flatnonzero((C_S <= cap1_arr).all(axis=1))
            actions_I = router.grid.actions(F[:, None], I)
            fits = (C_S[F, None] + x.loss[I, actions_I] <= cap1_arr[F, None]).all(axis=2)
            assert fits.any(axis=0).all(), "No feasible Pass-1 policy in augmented audit (2D)"
            k_star = F[fits.argmax(axis=0)]
            a = router.grid.actions(k_star[:, None], V)
            balance = (
                b_arr - x.loss[V, a].sum(axis=1)
                if router.spec.shared_res
                else np.broadcast_to(np.maximum(0, b_arr - cap1_arr[k_star]), (len(I), len(b_arr))).copy()
            )
        else:
            F = np.flatnonzero((C_S <= cap1_arr).all(axis=1))
            actions_I = router.grid.actions(F[:, None], I)
            fits = (C_S[F, None] + x.loss[I, actions_I] <= cap1_arr).all(axis=2)
            assert fits.any(axis=0).all(), "No feasible Pass-1 policy in augmented audit (1D)"
            k_star = F[fits.argmax(axis=0)]
            a = router.grid.actions(k_star[:, None], V)
            balance = (
                b_arr - x.loss[V, a].sum(axis=1)
                if router.spec.shared_res
                else np.broadcast_to(np.maximum(0, b_arr - cap1_arr), (len(I), len(b_arr))).copy()
            )

    budget_exceed = int((balance < 0).any())
    if router.gr_passes_cfg is not None:
        for p in router.gr_passes_cfg:
            for col in np.argsort(p["rank"][V], axis=1).T:
                h = V[row, col]
                take = (a[row, col] == 0) & p["elig"][h] & (balance >= p["need"][h]).all(axis=1)
                a[take, col[take]] = p["q"]
                balance[take] -= x.loss[h[take], p["q"]]
            budget_exceed += int((balance < 0).any())
    else:
        for col in np.argsort(router.rank[V], axis=1).T:
            h = V[row, col]
            take = (a[row, col] == 0) & router.valid_mask[h] & (balance >= router.need[h]).all(axis=1)
            a[take, col[take]] = x.M
            balance[take] -= x.loss[h[take], x.M]
        budget_exceed += int((balance < 0).any())

    loss_dec = x.loss[I, dec.action[I]]
    loss_ref = x.loss[I, a[:, -1]]
    dom = int((loss_dec > loss_ref).any(axis=1).sum())
    return {
        "dom": dom,
        "total": int(len(I)),
        "budget_exceed": budget_exceed,
        "p1_revised": p1_revised,
    }


# ---------------------------------------------------------------------------
# Verification phases
# ---------------------------------------------------------------------------

def check_reproduction(data_by_setting: dict) -> dict:
    print("[1/3] Exact Stage C reproduction (seed=2027, 500 draws, Primary/P0 & SwapS2/P0)...")
    with STAGEC_SUMMARY.open("r", encoding="utf-8") as f:
        sum_ref = {r["method"]: r for r in csv.DictReader(f)}
    with STAGEC_BY_TASK.open("r", encoding="utf-8") as f:
        bt_ref = {(r["setting"], r["task"], r["method"]): r for r in csv.DictReader(f)}

    max_d_saved = 0.0
    max_d_tok = 0.0
    max_d_usd = 0.0
    rows_out = []

    for setting in ("Primary/P0", "SwapS2/P0"):
        sdata = data_by_setting[setting]
        # Precompute audits & grid counts once per task
        audits_by_task = {t: _blind_audits(sdata[t][0].N, TASKS[t][1], DRAWS, BLIND_SEED) for t in TASK_ORDER}
        routers_by_task = {
            t: {m: ClearPlusRouter(sdata[t][0], m, sample_margin=sdata[t][3]) for m in METHODS}
            for t in TASK_ORDER
        }
        # Precompute counts per unique (grid_kind, skew_guard_z)
        counts_by_task: dict[str, dict[tuple, list[np.ndarray]]] = {t: {} for t in TASK_ORDER}
        for t in TASK_ORDER:
            for m in METHODS:
                r = routers_by_task[t][m]
                if r.grid is not None:
                    gk = (r.spec.grid_kind, r.spec.skew_guard_z)
                    if gk not in counts_by_task[t]:
                        counts_by_task[t][gk] = [r.grid.counts(S) for S in audits_by_task[t]]

        for m in METHODS:
            sp = SPECS[m]
            sc_name = sp.stage_c_name
            saved_tasks = []
            tok_tasks = []
            usd_tasks = []
            for t in TASK_ORDER:
                x, main_tok, usd_item, _ = sdata[t]
                tok_total = float(main_tok.sum())
                b = budget(TASKS[t][1])
                r = routers_by_task[t][m]
                c_list = counts_by_task[t][(sp.grid_kind, sp.skew_guard_z)] if r.grid is not None else None
                sv = np.empty(DRAWS, dtype=np.float64)
                tk = np.empty(DRAWS, dtype=np.float64)
                us = np.empty(DRAWS, dtype=np.float64)
                for idx, S in enumerate(audits_by_task[t]):
                    dec = r.run(S, b, counts=(c_list[idx] if c_list is not None else None))
                    sv[idx] = 100.0 * (dec.action > 0).mean()
                    tk[idx] = 100.0 * float(main_tok[~dec.called].sum()) / tok_total
                    us[idx] = float(usd_item[dec.called].sum()) / float(x.N)
                sv_m, tk_m, us_m = float(sv.mean()), float(tk.mean()), float(us.mean())
                saved_tasks.append(sv_m)
                tok_tasks.append(tk_m)
                usd_tasks.append(us_m)

                ref_t = bt_ref[(setting, t, sc_name)]
                ds = abs(sv_m - float(ref_t["saved"]))
                dt = abs(tk_m - float(ref_t["tok"]))
                du = abs(us_m - float(ref_t["usd_1k"]))
                max_d_saved = max(max_d_saved, ds)
                max_d_tok = max(max_d_tok, dt)
                max_d_usd = max(max_d_usd, du)
                assert ds < TOL_METRIC and dt < TOL_METRIC and du < TOL_METRIC, (
                    f"Task mismatch {setting}/{t}/{m}: dS={ds:.3e}, dT={dt:.3e}, dU={du:.3e}"
                )

            mac_s, mac_t, mac_u = float(np.mean(saved_tasks)), float(np.mean(tok_tasks)), float(np.mean(usd_tasks))
            ref_s = sum_ref[sc_name]
            if setting == "Primary/P0":
                ds_sum = abs(mac_s - float(ref_s["P0"]))
                dt_sum = abs(mac_t - float(ref_s["P0_tok"]))
                du_sum = abs(mac_u - float(ref_s["P0_usd"]))
                max_d_saved = max(max_d_saved, ds_sum)
                max_d_tok = max(max_d_tok, dt_sum)
                max_d_usd = max(max_d_usd, du_sum)
                assert ds_sum < TOL_METRIC and dt_sum < TOL_METRIC and du_sum < TOL_METRIC, (
                    f"Summary mismatch Primary/P0/{m}: dS={ds_sum:.3e}, dT={dt_sum:.3e}, dU={du_sum:.3e}"
                )
            else:
                ds_sum = abs(mac_s - float(ref_s["S2"]))
                max_d_saved = max(max_d_saved, ds_sum)
                assert ds_sum < TOL_METRIC, f"Summary mismatch SwapS2/P0/{m}: dS={ds_sum:.3e}"

            rows_out.append((setting, m, mac_s, mac_t, mac_u, ds_sum))
            print(
                f"  [OK] {setting:<10s} {m:<15s} Saved={mac_s:6.3f}%  Tok={mac_t:6.3f}%  "
                f"$/1k={mac_u:6.3f}  |dSumSaved|={ds_sum:.2e}"
            )

    print(
        f"  => Reproduction PASS (16 setting-method + 80 task-method rows): "
        f"max|dSaved|={max_d_saved:.2e}, max|dTok|={max_d_tok:.2e}, max|d$/1k|={max_d_usd:.2e}"
    )
    return {
        "max_d_saved": max_d_saved,
        "max_d_tok": max_d_tok,
        "max_d_usd": max_d_usd,
        "rows": rows_out,
    }


def check_legacy_regression(data_by_setting: dict) -> dict:
    print("[2/3] Legacy regression check & route() dispatcher check...")
    passed = 0
    sdata = data_by_setting["Primary/P0"]
    for t in TASK_ORDER:
        x, _, _, _ = sdata[t]
        S = _blind_audits(x.N, TASKS[t][1], 1, BLIND_SEED)[0]
        b = budget(TASKS[t][1])

        # CLEAR
        d_route = route(x, S, "CLEAR")
        d_ref = Window(Grid(x), S, b).pass2()
        assert np.array_equal(d_route.action, d_ref.action) and np.array_equal(d_route.called, d_ref.called)
        passed += 1

        # Rank-Balance
        d_route = route(x, S, "Rank-Balance")
        d_ref = Router(x, "Rank-Balance").run(S, b)
        assert np.array_equal(d_route.action, d_ref.action) and np.array_equal(d_route.called, d_ref.called)
        passed += 1

        # Balance scan
        d_route = route(x, S, "Balance scan")
        d_ref = Router(x, "Balance scan").run(S, b)
        assert np.array_equal(d_route.action, d_ref.action) and np.array_equal(d_route.called, d_ref.called)
        passed += 1

        # Late scan (baselines.monotone) & Late scan lazy (recovery.Router)
        d_late = monotone("Late scan", x, S)
        d_lazy = route(x, S, "Late scan lazy")
        assert np.array_equal(d_late.action, d_lazy.action), f"Late scan mismatch on {t}"
        passed += 1

        # Default route(x, S, None) remains Rank-Balance for M=3
        d_def = route(x, S)
        d_rb = Router(x, "Rank-Balance").run(S, b)
        assert np.array_equal(d_def.action, d_rb.action) and np.array_equal(d_def.called, d_rb.called)
        passed += 1

    # Also verify full 500-draw Primary/P0 means for legacy CLEAR, Rank-Balance, Balance scan, Late scan lazy
    with STAGEC_SUMMARY.open("r", encoding="utf-8") as f:
        sum_ref = {r["method"]: r for r in csv.DictReader(f)}
    legacy_checks = (
        ("CLEAR", "CLEAR(orig)"),
        ("Rank-Balance", "Rank-Balance"),
        ("Balance scan", "Balance scan"),
        ("Late scan lazy", "Late(orig)"),
    )
    for route_name, ref_name in legacy_checks:
        sv_tasks = []
        for t in TASK_ORDER:
            x, _, _, _ = sdata[t]
            b = budget(TASKS[t][1])
            audits = _blind_audits(x.N, TASKS[t][1], DRAWS, BLIND_SEED)
            if route_name == "CLEAR":
                g = Grid(x)
                cs = [g.counts(S) for S in audits]
                sv = [100.0 * (Window(g, S, b, counts=c).pass2().action > 0).mean() for S, c in zip(audits, cs)]
            else:
                rt = Router(x, route_name)
                sv = [100.0 * (rt.run(S, b).action > 0).mean() for S in audits]
            sv_tasks.append(float(np.mean(sv)))
        mac = float(np.mean(sv_tasks))
        ref_val = float(sum_ref[ref_name]["P0"])
        diff = abs(mac - ref_val)
        assert diff < TOL_METRIC, f"Legacy 500-draw mismatch {route_name}: got={mac}, ref={ref_val}, diff={diff}"
        print(f"  [OK] Legacy 500-draw {route_name:<15s} P0={mac:6.3f}%  ref={ref_val:6.3f}%  |d|={diff:.2e}")
        passed += 1

    # Verify route(x, S, m) matches ClearPlusRouter(x, m, sample_margin=None) for all 8 unified methods
    for setting in ("Primary/P0", "SwapS2/P0"):
        x, _, _, _ = data_by_setting[setting]["FinQA" if setting == "Primary/P0" else "AGNews"]
        S = _blind_audits(x.N, TASKS[x.task][1], 1, BLIND_SEED)[0]
        b = budget(TASKS[x.task][1])
        for m in METHODS:
            d_route = route(x, S, m)
            d_cls = ClearPlusRouter(x, m, sample_margin=None).run(S, b)
            assert np.array_equal(d_route.action, d_cls.action) and np.array_equal(d_route.called, d_cls.called)
            passed += 1

    print(f"  => Legacy & route() regression PASS: {passed}/{passed}")
    return {"passed": passed}


def _run_safety_mode(data_by_setting: dict, *, use_margin: bool, loo_draws: int) -> dict:
    mode_tag = "WITH_MARGIN" if use_margin else "MARGIN_NONE"
    loo_dom = loo_total = budget_exceed = p1_revised = 0
    lb_pass = mr_pass = perm_pass = 0
    max_perm_diff = 0.0

    # 1. LOO + 2. Label-Blindness + 3. Masked-Replay Honesty across SAFETY_KEYS x LOCKED_METHODS
    for setting, task in SAFETY_KEYS:
        x, _, _, margin_full = data_by_setting[setting][task]
        margin = margin_full if use_margin else None
        n = TASKS[task][1]
        b = budget(n)
        audits = _blind_audits(x.N, n, loo_draws, BLIND_SEED)

        # Precompute counts once per unique skew_guard_z
        counts_map: dict[float | None, list[np.ndarray]] = {}
        for m in LOCKED_METHODS:
            rt = ClearPlusRouter(x, m, sample_margin=margin)
            if rt.grid is not None:
                sk = rt.spec.skew_guard_z
                if sk not in counts_map:
                    counts_map[sk] = [rt.grid.counts(S) for S in audits]
            for d_idx, S in enumerate(audits):
                c_arg = counts_map[rt.spec.skew_guard_z][d_idx] if rt.grid is not None else None
                dec = rt.run(S, b, counts=c_arg)
                v = _verify_loo_independent(rt, S, b, dec, counts=c_arg)
                loo_dom += v["dom"]
                loo_total += v["total"]
                budget_exceed += v["budget_exceed"]
                p1_revised += v["p1_revised"]
                assert v["dom"] == 0 and v["budget_exceed"] == 0 and v["p1_revised"] == 0, (
                    f"LOO FAIL [{mode_tag}] {setting}/{task}/{m}/d{d_idx}: {v}"
                )

            # Label-Blindness (draw 0)
            S0 = audits[0]
            audit_mask = membership(x.N, S0)
            x_flip = _flip_unaudited(x, audit_mask)
            rt_f = ClearPlusRouter(x_flip, m, sample_margin=margin)
            d_orig = rt.run(S0, b)
            d_flip = rt_f.run(S0, b)
            assert (
                np.array_equal(d_orig.action, d_flip.action)
                and np.array_equal(d_orig.called, d_flip.called)
                and np.array_equal(rt.rank, rt_f.rank)
            ), f"LB FAIL [{mode_tag}] {setting}/{task}/{m}"
            lb_pass += 1

            # Masked-Replay Honesty (draw 0)
            x_aud, mg_aud = _hide_batch_and_margin(x, margin, audit_mask, audit_mask)
            plan = ClearPlusRouter(x_aud, m, sample_margin=mg_aud).run(S0, b).called
            x_bl, mg_bl = _hide_batch_and_margin(x, margin, audit_mask, plan)
            d_bl = ClearPlusRouter(x_bl, m, sample_margin=mg_bl).run(S0, b)
            assert (
                np.array_equal(plan, d_orig.called)
                and np.array_equal(plan, d_bl.called)
                and np.array_equal(d_bl.action, d_orig.action)
            ), f"MR FAIL [{mode_tag}] {setting}/{task}/{m}"
            mr_pass += 1

    # 4. Permutation-Invariance (Primary/P0 FinQA & AGNews, SwapS2/P0 FinQA)
    perm_keys = (("Primary/P0", "FinQA"), ("Primary/P0", "AGNews"), ("SwapS2/P0", "FinQA"))
    rng = np.random.default_rng(12345)
    for setting, task in perm_keys:
        x, _, _, margin_full = data_by_setting[setting][task]
        margin = margin_full if use_margin else np.zeros((x.N, x.M), dtype=np.float64)
        b = budget(TASKS[task][1])
        perm = rng.permutation(x.N)
        inv = np.argsort(perm)
        px = x.subset(perm)
        pmg = margin[perm]
        tie = tie_keys(x.N)
        ptie = tie[perm]

        for m in LOCKED_METHODS:
            sp = SPECS[m]
            ka = compute_rank_keys(x, sp, tie, margin)[0]
            kb = compute_rank_keys(px, sp, ptie, pmg)[0]
            d_rk = max(float(np.max(np.abs(a - b_arr[inv]))) for a, b_arr in zip(ka, kb, strict=True))
            max_perm_diff = max(max_perm_diff, d_rk)
            assert d_rk < TOL_PERM, f"PERM rank FAIL [{mode_tag}] {setting}/{task}/{m}: {d_rk:.3e}"
            perm_pass += 1

            if sp.kind == "clear":
                ga = ConflictFreeLocalGrid(x, skew_guard_z=sp.skew_guard_z, tie=tie)
                gb = ConflictFreeLocalGrid(px, skew_guard_z=sp.skew_guard_z, tie=ptie)
                ca = compute_cap1(x, b, sp, ga).astype(np.float64)
                cb = compute_cap1(px, b, sp, gb).astype(np.float64)
                assert ca.shape == cb.shape and ga.table.shape == gb.table.shape
                d_cap = float(np.max(np.abs(ca - cb)))
                d_tbl = float(np.max(np.abs(ga.table.astype(float) - gb.table[:, inv].astype(float))))
                mx = max(d_cap, d_tbl)
                max_perm_diff = max(max_perm_diff, mx)
                assert mx < TOL_PERM, f"PERM grid/cap FAIL [{mode_tag}] {setting}/{task}/{m}: {mx:.3e}"
                perm_pass += 1

        # SymSkewGuard(z=2.0) directly
        ma, ta = sym_skew_guard(x, z=2.0)
        mb, tb = sym_skew_guard(px, z=2.0)
        d_sk = float(np.max(np.abs(ma.astype(float) - mb[inv].astype(float))))
        max_perm_diff = max(max_perm_diff, d_sk)
        assert d_sk < TOL_PERM and ta == tb, f"PERM SymSkewGuard FAIL [{mode_tag}] {setting}/{task}"
        perm_pass += 1

    print(
        f"  [OK] {mode_tag:<11s} | LOO dom={loo_dom}/{loo_total:,} (bExc={budget_exceed}, p1Rev={p1_revised}) | "
        f"LB={lb_pass}/{lb_pass} | MR={mr_pass}/{mr_pass} | PERM={perm_pass}/{perm_pass} (max={max_perm_diff:.2e})"
    )
    return {
        "mode": mode_tag,
        "loo_dom": loo_dom,
        "loo_total": loo_total,
        "budget_exceed": budget_exceed,
        "p1_revised": p1_revised,
        "lb_pass": lb_pass,
        "mr_pass": mr_pass,
        "perm_pass": perm_pass,
        "max_perm_diff": max_perm_diff,
    }


def main() -> int:
    t0 = time.perf_counter()
    data_by_setting = {
        "Primary/P0": _load_setting_data("Primary", "P0"),
        "SwapS2/P0": _load_setting_data("SwapS2", "P0"),
    }

    check_reproduction(data_by_setting)
    check_legacy_regression(data_by_setting)

    print("[3/3] Full safety suite (5 locked methods x 7 (setting, task) pairs)...")
    _run_safety_mode(data_by_setting, use_margin=True, loo_draws=LOO_DRAWS)
    _run_safety_mode(data_by_setting, use_margin=False, loo_draws=1)

    elapsed = time.perf_counter() - t0
    print(f"\nALL CLEAR+ VERIFICATION CHECKS PASSED in {elapsed:.1f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
