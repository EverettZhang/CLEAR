"""Automated safety audits: label blindness, permutation invariance, masked replay, budget."""
from __future__ import annotations

from dataclasses import replace
from decimal import Decimal
from pathlib import Path
import sys
import traceback

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
CODE_DIR = THIS_DIR.parent
for p in (str(THIS_DIR), str(CODE_DIR), str(CODE_DIR / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from data_utils import (  # noqa: E402
    CLEAN_CACHE,
    EXTRACTED_DIR,
    ensure_extracted,
    load_sample_stats,
    load_setting,
    make_context,
)
from formulas import ALL_SPECS, FormulaSpec, PreparedRunner  # noqa: E402
from src.core import CAPS, budget, membership  # noqa: E402
from src.scoring import FIN, TASKS  # noqa: E402


def hide_context(ctx, audit: np.ndarray, visible: np.ndarray):
    """Hide gold, unrequested late responses, and unrequested late A4 sample stats."""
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


def flip_unaudited_labels(ctx, audit: np.ndarray):
    """Flip gold and label-dependent loss columns on unaudited rows I."""
    x = ctx.x
    I = ~audit
    gold = x.gold.copy()
    loss = x.loss.copy()
    gold[I] = None
    loss[I, :, 0] = 1 - loss[I, :, 0]
    loss[I, :, 2] = 1 - loss[I, :, 2]
    if x.task not in FIN:
        # On non-FIN tasks, channel A (index 1) is also label-dependent.
        loss[I, :, 1] = 1 - loss[I, :, 1]
    # On FIN tasks, loss[:, :, 1] is the observable arithmetic trace and stays intact.
    return replace(ctx, x=replace(x, gold=gold, loss=loss))


def permute_context(ctx, perm: np.ndarray):
    x = ctx.x
    px = x.subset(perm)
    return replace(
        ctx,
        x=px,
        tie=ctx.tie[perm],
        norm_ent=ctx.norm_ent[perm],
        margin=ctx.margin[perm],
        sample_fail=ctx.sample_fail[perm],
        valid_5=ctx.valid_5[perm],
        usd_per_item=ctx.usd_per_item[perm] if ctx.usd_per_item is not None else None,
        main_tok=ctx.main_tok[perm] if ctx.main_tok is not None else None,
    )


def _first_draw(N: int, n: int) -> np.ndarray:
    return np.random.default_rng(2026).permutation(N)[:n]


def run_budget_audit() -> tuple[int, int, list[str]]:
    passed = failed = 0
    errors = []
    for n in (38, 87, 100, 114, 150, 200):
        got = budget(n, CAPS, pad=1)
        exp = np.array([int(Decimal(str(v)) * (n + 1)) for v in CAPS])
        if np.array_equal(got, exp):
            passed += 1
        else:
            failed += 1
            errors.append(f"Budget mismatch for n={n}: got={got}, exp={exp}")
    return passed, failed, errors


def _active_specs() -> list[FormulaSpec]:
    return [
        s for s in ALL_SPECS.values()
        if s.kind != "recovery" and not (s.experimental and s.name == "F1a_conflict_reuse")
    ]


def run_label_blindness_audit(contexts: dict[tuple[str, str], object]) -> tuple[int, int, list[str]]:
    passed = failed = 0
    errors = []
    specs = _active_specs()
    # Test across ALL 5 tasks on Primary/P0 and SwapS2/P0 (all 5 tasks for M=2 too)
    for (setting, task), ctx in contexts.items():
        n = TASKS[task][1]
        S = _first_draw(ctx.x.N, n)
        b = budget(n)
        audit = membership(ctx.x.N, S)
        flipped = flip_unaudited_labels(ctx, audit)
        cache_a: dict = {}
        cache_b: dict = {}
        for spec in specs:
            try:
                ra = PreparedRunner(ctx, spec, cache_a)
                rb = PreparedRunner(flipped, spec, cache_b)
                da = ra.run(S, b)
                db = rb.run(S, b)
                ok = (
                    np.array_equal(da.action, db.action)
                    and np.array_equal(da.called, db.called)
                    and np.array_equal(ra.rank, rb.rank)
                )
                if ok:
                    passed += 1
                else:
                    failed += 1
                    errors.append(f"Label-blind FAIL {setting}/{task}/{spec.name}")
            except Exception as exc:
                failed += 1
                errors.append(f"Label-blind EXC {setting}/{task}/{spec.name}: {exc}\n{traceback.format_exc(limit=2)}")
    return passed, failed, errors


def run_permutation_audit(contexts: dict[tuple[str, str], object]) -> tuple[int, int, list[str]]:
    """Test permutation invariance of full-batch formulas B5, B6, C2, C4, E1."""
    passed = failed = 0
    errors = []
    targets = ["B5_dawid_skene", "B6_tri_consistency", "C2_sparsity_shadow", "C4_borda", "C4_rrf", "E1_tok_cost_grid"]
    rng = np.random.default_rng(12345)
    subset_keys = [("Primary/P0", "FinQA"), ("Primary/P0", "AGNews"), ("SwapS2/P0", "FinQA")]
    for key in subset_keys:
        ctx = contexts[key]
        perm = rng.permutation(ctx.x.N)
        inv = np.argsort(perm)
        pctx = permute_context(ctx, perm)
        for name in targets:
            spec = ALL_SPECS[name]
            try:
                if name == "E1_tok_cost_grid":
                    ra = PreparedRunner(ctx, spec)
                    rb = PreparedRunner(pctx, spec)
                    ca, cb = ra.grid.cuts, rb.grid.cuts
                    same_inf = np.array_equal(np.isinf(ca), np.isinf(cb))
                    fin = np.isfinite(ca) & np.isfinite(cb)
                    diff = float(np.max(np.abs(ca[fin] - cb[fin]))) if fin.any() else 0.0
                    if same_inf and diff < 1e-10:
                        passed += 1
                    else:
                        failed += 1
                        errors.append(f"Perm FAIL {key}/{name}: same_inf={same_inf}, max_abs_diff={diff:.3e}")
                elif name in ("B5_dawid_skene", "B6_tri_consistency"):
                    from formulas import dawid_skene_post, tri_consistency_score
                    fn = dawid_skene_post if name == "B5_dawid_skene" else tri_consistency_score
                    sa = fn(ctx.x)
                    sb = fn(pctx.x)[inv]
                    diff = float(np.max(np.abs(sa - sb)))
                    if diff < 1e-10:
                        passed += 1
                    else:
                        failed += 1
                        errors.append(f"Perm FAIL {key}/{name}: max_abs_diff={diff:.3e}")
                else:
                    from formulas import compute_rank_keys
                    ka = compute_rank_keys(ctx, spec)[0][1]
                    kb = compute_rank_keys(pctx, spec)[0][1][inv]
                    diff = float(np.max(np.abs(ka - kb)))
                    if diff < 1e-10:
                        passed += 1
                    else:
                        failed += 1
                        errors.append(f"Perm FAIL {key}/{name}: max_abs_diff={diff:.3e}")
            except Exception as exc:
                failed += 1
                errors.append(f"Perm EXC {key}/{name}: {exc}")
    return passed, failed, errors


def run_masked_replay_audit(contexts: dict[tuple[str, str], object]) -> tuple[int, int, list[str]]:
    """For every requires_all_late=False formula, verify hide(audit, audit)->plan->blind==full."""
    passed = failed = 0
    errors = []
    specs = [s for s in _active_specs() if not s.requires_all_late]
    # All 5 tasks on Primary/P0 + FinQA & AGNews on SwapS2/P0
    check_keys = [
        ("Primary/P0", "FinQA"),
        ("Primary/P0", "FinanceBench"),
        ("Primary/P0", "HotpotQA"),
        ("Primary/P0", "SST-2"),
        ("Primary/P0", "AGNews"),
        ("SwapS2/P0", "FinQA"),
        ("SwapS2/P0", "AGNews"),
    ]
    for key in check_keys:
        ctx = contexts[key]
        n = TASKS[key[1]][1]
        S = _first_draw(ctx.x.N, n)
        b = budget(n)
        audit = membership(ctx.x.N, S)
        ctx_audit = hide_context(ctx, audit, audit)
        cache_full: dict = {}
        cache_plan: dict = {}
        for spec in specs:
            try:
                rf = PreparedRunner(ctx, spec, cache_full)
                full = rf.run(S, b)
                rp = PreparedRunner(ctx_audit, spec, cache_plan)
                plan = rp.run(S, b).called
                ctx_blind = hide_context(ctx, audit, plan)
                rb = PreparedRunner(ctx_blind, spec)
                blind = rb.run(S, b)
                ok = (
                    np.array_equal(plan, full.called)
                    and np.array_equal(plan, blind.called)
                    and np.array_equal(blind.action, full.action)
                )
                if ok:
                    passed += 1
                else:
                    failed += 1
                    diffs_plan = int((plan != full.called).sum())
                    diffs_act = int((blind.action != full.action).sum())
                    errors.append(
                        f"MaskedReplay FAIL {key}/{spec.name}: "
                        f"plan_diff={diffs_plan}, act_diff={diffs_act}"
                    )
            except Exception as exc:
                failed += 1
                errors.append(f"MaskedReplay EXC {key}/{spec.name}: {exc}\n{traceback.format_exc(limit=2)}")
    return passed, failed, errors


def run_f1_expected_behavior(contexts: dict[tuple[str, str], object]) -> tuple[int, int, list[str]]:
    """Sanity-check F1a (expected dom > 0 on at least one draw) and F1b (must have dom == 0)."""
    passed = failed = 0
    errors = []
    # Check F1a over first 10 draws of Primary/P0 FinQA/SST-2/AGNews
    f1a_dom = 0
    f1a_spec = ALL_SPECS["F1a_conflict_reuse"]
    for task in ("FinQA", "FinanceBench", "HotpotQA", "SST-2", "AGNews"):
        ctx = contexts[("Primary/P0", task)]
        n = TASKS[task][1]
        b = budget(n)
        rf = PreparedRunner(ctx, f1a_spec)
        rng = np.random.default_rng(2026)
        for d_idx in range(10):
            S = rng.permutation(ctx.x.N)[:n]
            dec = rf.run(S, b)
            v = rf.verify(S, b, dec, draw_idx=d_idx)
            f1a_dom += v["dom"]
    print(f"[INFO] F1a_conflict_reuse 10-draw Primary/P0 total LOO dom={f1a_dom} (expected >0 -> eliminated)")
    # F1b must have 0 dom on all 5 tasks
    f1b_spec = ALL_SPECS["F1b_alltask_stage2_reuse"]
    f1b_dom = 0
    for task in ("FinQA", "FinanceBench", "HotpotQA", "SST-2", "AGNews"):
        ctx = contexts[("Primary/P0", task)]
        n = TASKS[task][1]
        b = budget(n)
        rf = PreparedRunner(ctx, f1b_spec)
        rng = np.random.default_rng(2026)
        for d_idx in range(10):
            S = rng.permutation(ctx.x.N)[:n]
            dec = rf.run(S, b)
            v = rf.verify(S, b, dec, draw_idx=d_idx)
            f1b_dom += v["dom"]
            if v["dom"] or v["budget_exceed"] or v["p1_revised"]:
                errors.append(f"F1b VIOLATION {task} draw {d_idx}: {v}")
    if f1b_dom == 0 and not errors:
        passed += 1
    else:
        failed += 1
    return passed, failed, errors


def main() -> int:
    ensure_extracted()
    contexts = {}
    for pair in ("Primary", "SwapS2"):
        batches, _, costs = load_setting(CLEAN_CACHE, pair, "P0")
        for task, x in batches.items():
            st = load_sample_stats(EXTRACTED_DIR, task, pair, "P0", ids=x.ids)
            contexts[(f"{pair}/P0", task)] = make_context(x, pair, "P0", st, costs[task])

    b_p, b_f, b_e = run_budget_audit()
    l_p, l_f, l_e = run_label_blindness_audit(contexts)
    p_p, p_f, p_e = run_permutation_audit(contexts)
    m_p, m_f, m_e = run_masked_replay_audit(contexts)
    f_p, f_f, f_e = run_f1_expected_behavior(contexts)

    rows = [
        ("Budget Function Audit", b_p, b_f),
        ("Label-Blindness Audit", l_p, l_f),
        ("Permutation-Invariance Audit", p_p, p_f),
        ("Masked-Replay Honesty Audit", m_p, m_f),
        ("F1b LOO Sanity (10 draws x 5 tasks)", f_p, f_f),
    ]
    print("\n=== Safety Audit Summary ===")
    for label, p, f in rows:
        status = "PASS" if f == 0 else "FAIL"
        print(f"  {label:<38s}  PASS={p:<4d}  FAIL={f:<4d}  [{status}]")

    all_errors = b_e + l_e + p_e + m_e + f_e
    if all_errors:
        print("\n=== Failures ===")
        for e in all_errors[:40]:
            print("  -", e)
        return 1
    print("\nAll mandatory safety audits PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
