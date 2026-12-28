"""Stage 0: Historical alignment on replay cache + clean baseline backfill on crc_fixed."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import csv
import io
import json
import os
from pathlib import Path
import sys
import time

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
    REPLAY_CACHE,
    RESULTS_DIR,
    SETTINGS,
    ensure_extracted,
    load_sample_stats,
    load_setting,
    make_context,
    summarize_a4_coverage,
)
from formulas import ALL_SPECS, PreparedRunner  # noqa: E402
from src.core import CAPS, Grid, budget  # noqa: E402
from src.scoring import TASKS  # noqa: E402
from suites import audits  # noqa: E402

DRAWS = 200
LOO_DRAWS = 10
WORKERS = 10

REPLAY_METHODS = (
    "Late(orig)",
    "Late(obsA)",
    "CLEAR(orig)",
    "CLEAR+T+obsA(0.50b)",
    "CLEAR+T+obsA+e23(0.50b)",
    "Agree_scan",
)

CLEAN_METHODS = (
    "Late(orig)",
    "Late(obsA)",
    "Agree_scan",
    "CLEAR(orig)",
    "CLEAR+T+obsA(0.50b)",
    "CLEAR+T+obsA+e23(0.50b)",
    "Rank-Balance",
    "Balance scan",
)

# Historical reference targets (Macro, Micro) from prior replay runs
HISTORICAL_TARGETS = {
    ("Primary/P0", "Late(orig)"): (53.52, 59.76),
    ("Primary/P0", "Late(obsA)"): (55.42, 60.57),
    ("Primary/P0", "CLEAR(orig)"): (48.45, 55.36),
    ("Primary/P0", "CLEAR+T+obsA+e23(0.50b)"): (56.79, 61.98),
    ("Primary/P0", "Agree_scan"): (57.43, 62.69),
    ("SwapS1/P0", "Late(orig)"): (53.50, 59.06),
    ("SwapS1/P0", "Late(obsA)"): (55.52, 59.89),
    ("SwapS1/P0", "CLEAR+T+obsA+e23(0.50b)"): (55.94, 60.37),
    ("SwapS1/P0", "Agree_scan"): (56.31, 60.66),
    ("SwapS2/P0", "Late(orig)"): (53.52, 59.76),
    ("SwapS2/P0", "Late(obsA)"): (55.42, 60.57),
    ("SwapS2/P0", "CLEAR+T+obsA(0.50b)"): (55.38, 60.56),
    ("SwapS2/P0", "CLEAR+T+obsA+e23(0.50b)"): (54.98, 60.65),
    ("Primary/P1", "Late(orig)"): (50.44, 56.58),
    ("Primary/P1", "Late(obsA)"): (55.09, 59.97),
    ("Primary/P1", "CLEAR+T+obsA+e23(0.50b)"): (56.20, 62.15),
    ("Primary/P1", "Agree_scan"): (56.85, 62.83),
    ("Primary/P2", "Late(orig)"): (62.13, 60.58),
    ("Primary/P2", "Late(obsA)"): (63.76, 62.45),
    ("Primary/P2", "CLEAR+T+obsA+e23(0.50b)"): (65.28, 64.19),
    ("Primary/P2", "Agree_scan"): (65.63, 64.50),
}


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


def _eval_task_job(args: tuple) -> dict:
    cache_kind, cache_dir_str, pair, prompt, task, methods, draws, loo_draws = args
    t0 = time.perf_counter()
    cache_dir = Path(cache_dir_str)
    batches, _, task_costs = load_setting(cache_dir, pair, prompt)
    x = batches[task]
    cost = task_costs[task]
    main_tok = cost["main_tok"]
    usd_item = cost["usd_per_item"]
    tok_total = float(main_tok.sum())
    ctx = make_context(x, pair, prompt, None, cost)
    n = TASKS[task][1]
    b = budget(n)
    caps = np.asarray(CAPS)

    shared_cache: dict = {}
    runners: dict[str, PreparedRunner] = {}
    active_methods = []
    for m in methods:
        r = PreparedRunner(ctx, ALL_SPECS[m], shared_cache)
        if r.skip_reason is None:
            runners[m] = r
            active_methods.append(m)

    # Precompute standard Grid counts once per draw for CLEAR methods.
    std_grid = shared_cache.get(("grid", "standard"))
    if std_grid is None and any(ALL_SPECS[m].kind == "clear" for m in active_methods):
        std_grid = Grid(x)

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
            "ms": 0.0,
        }
        for m in active_methods
    }

    for draw, S in enumerate(audits(x.N, n, "C", draws)):
        C_std = std_grid.counts(S) if std_grid is not None else None
        for m in active_methods:
            r = runners[m]
            use_C = C_std if (r.spec.kind == "clear" and r.spec.grid_kind == "standard") else None
            ts = time.perf_counter()
            dec = r.run(S, b, counts=use_C)
            acc[m]["ms"] += 1000.0 * (time.perf_counter() - ts)
            a = dec.action
            risk = x.loss[np.arange(x.N), a].sum(axis=0) / float(x.N - n)
            acc[m]["saved"][draw] = 100.0 * (a > 0).mean()
            acc[m]["calls"][draw] = 100.0 * dec.called.mean()
            acc[m]["tok"][draw] = 100.0 * float(main_tok[~dec.called].sum()) / tok_total
            acc[m]["usd"][draw] = float(usd_item[dec.called].sum()) / float(x.N)
            acc[m]["E"][draw] = 100.0 * risk[0]
            acc[m]["A"][draw] = 100.0 * risk[1]
            acc[m]["B"][draw] = 100.0 * risk[2]
            acc[m]["over"][draw] = 100.0 * float((risk > caps + 1e-12).any())
            if draw < loo_draws:
                v = r.verify(S, b, dec, counts=use_C, draw_idx=draw)
                acc[m]["dom"] += v["dom"]
                acc[m]["loo_total"] += v["total"]
                acc[m]["budget_exceed"] += v["budget_exceed"]
                acc[m]["p1_revised"] += v["p1_revised"]

    task_rows = []
    for m in active_methods:
        st = acc[m]
        task_rows.append(
            {
                "cache": cache_kind,
                "setting": f"{pair}/{prompt}",
                "task": task,
                "N": x.N,
                "n": n,
                "method": m,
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
                "ms_per_draw": float(st["ms"] / draws),
            }
        )
    return {
        "rows": task_rows,
        "elapsed_s": time.perf_counter() - t0,
        "label": f"{cache_kind}/{pair}/{prompt}/{task}",
    }


def _aggregate_summary(by_task_rows: list[dict], methods_order: tuple[str, ...]) -> list[dict]:
    summary = []
    for cache_kind in ("replay", "crc_fixed"):
        for pair, prompt in SETTINGS:
            setting = f"{pair}/{prompt}"
            for m in methods_order:
                grp = [
                    r for r in by_task_rows
                    if r["cache"] == cache_kind and r["setting"] == setting and r["method"] == m
                ]
                if not grp:
                    continue
                weights = np.array([r["N"] for r in grp], dtype=np.float64)
                saved = np.array([r["saved"] for r in grp], dtype=np.float64)
                row = {
                    "cache": cache_kind,
                    "setting": setting,
                    "method": m,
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
                    "ms_per_batch": float(sum(r["ms_per_draw"] for r in grp)),
                }
                tgt = HISTORICAL_TARGETS.get((setting, m))
                if cache_kind == "replay" and tgt is not None:
                    row["hist_macro"] = tgt[0]
                    row["hist_micro"] = tgt[1]
                    row["diff_macro"] = round(row["macro_saved"] - tgt[0], 4)
                    row["diff_micro"] = round(row["micro_saved"] - tgt[1], 4)
                    row["flag_gt_002"] = bool(
                        abs(row["diff_macro"]) > 0.02 or abs(row["diff_micro"]) > 0.02
                    )
                summary.append(row)
    return summary


def _fmt_md_report(
    summary: list[dict],
    by_task: list[dict],
    a4_rows: list[dict],
    elapsed_replay: float,
    elapsed_clean: float,
    total_elapsed: float,
) -> str:
    lines = [
        "# Stage 0 历史回填与基线对齐报告",
        "",
        f"- 参数：`seed=2026`, `draws={DRAWS}`, `LOO 验证={LOO_DRAWS} draws/task`, `workers={WORKERS}`",
        f"- 运行耗时：`replay` {elapsed_replay:.1f}s，`crc_fixed` {elapsed_clean:.1f}s，总计 {total_elapsed:.1f}s",
        "- 说明：`SwapS1` 使用 `swap`（DeepSeek-V4.1-Flash）定价，`Primary` 与 `SwapS2` 使用 `terra`（GPT-6.1-Terra）定价；`Tok%` 与 `$/1k` 按精确惰性调用 `called` 计算。`Rank-Balance` 与 `Balance scan` 仅在 3 阶段设置运行（`SwapS2` 跳过）。",
        "",
        "## 1. Part 0a：历史缓存 `replay` 对齐校验",
        "",
        "| Setting | Method | Macro | Hist | ΔMacro | Micro | Hist | ΔMicro | Flag |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    flagged = 0
    for r in summary:
        if r["cache"] != "replay" or "hist_macro" not in r:
            continue
        flag = "FLAG" if r["flag_gt_002"] else "OK"
        if r["flag_gt_002"]:
            flagged += 1
        lines.append(
            f"| {r['setting']} | {r['method']} | {r['macro_saved']:.2f} | {r['hist_macro']:.2f} | "
            f"{r['diff_macro']:+.2f} | {r['micro_saved']:.2f} | {r['hist_micro']:.2f} | "
            f"{r['diff_micro']:+.2f} | {flag} |"
        )
    lines += [
        "",
        f"偏差超过 `0.02 pp` 项数：**{flagged}**",
        "",
        "## 2. Part 0b：统一评分缓存 `crc_fixed` 基线汇总",
        "",
        "| Setting | Method | Macro | Micro | Tok% | $/1k | Calls% | E/A/B | Over% | LOO dom | ms/batch |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |",
    ]
    for r in summary:
        if r["cache"] != "crc_fixed":
            continue
        lines.append(
            f"| {r['setting']} | {r['method']} | {r['macro_saved']:.2f} | {r['micro_saved']:.2f} | "
            f"{r['tok_pct']:.2f} | {r['usd_1k']:.3f} | {r['calls_pct']:.2f} | "
            f"{r['E']:.2f}/{r['A']:.2f}/{r['B']:.2f} | {r['over_pct']:.2f} | "
            f"{r['loo_dom']} | {r['ms_per_batch']:.2f} |"
        )

    lines += [
        "",
        "## 3. `crc_fixed` 相对 `replay` 差异（共有基线）",
        "",
        "| Setting | Method | ΔMacro (clean-replay) | ΔMicro (clean-replay) |",
        "| :--- | :--- | ---: | ---: |",
    ]
    rep_map = {(r["setting"], r["method"]): r for r in summary if r["cache"] == "replay"}
    for r in summary:
        if r["cache"] != "crc_fixed":
            continue
        rr = rep_map.get((r["setting"], r["method"]))
        if rr is None:
            continue
        dm = r["macro_saved"] - rr["macro_saved"]
        di = r["micro_saved"] - rr["micro_saved"]
        lines.append(f"| {r['setting']} | {r['method']} | {dm:+.2f} | {di:+.2f} |")

    lines += [
        "",
        "## 4. A4（5 样本一致性分布）提取覆盖率",
        "",
        "| Setting | Task | N | M | All5 | Refused(cells/late) | LateFailRows | MeanNormEnt | MeanMargin |",
        "| :--- | :--- | ---: | ---: | :---: | :---: | ---: | ---: | ---: |",
    ]
    for r in a4_rows:
        lines.append(
            f"| {r['setting']} | {r['task']} | {r['N']} | {r['M']} | "
            f"{'YES' if r['all_5_present'] else 'PAD'} | {r['refused_total_cells']}/{r['refused_late_rows']} | "
            f"{r['late_rows_with_sample_fail']} | {r['late_mean_norm_ent']:.4f} | {r['late_mean_margin']:.4f} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    t_start = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ensure_extracted()
    a4_rows = summarize_a4_coverage(EXTRACTED_DIR, CLEAN_CACHE)
    print(f"A4 coverage extracted for {len(a4_rows)} (setting, task) pairs.", flush=True)

    replay_jobs = []
    clean_jobs = []
    for pair, prompt in SETTINGS:
        tasks = [t for t in TASKS if not (prompt == "P2" and t == "FinanceBench")]
        for task in tasks:
            replay_jobs.append(("replay", str(REPLAY_CACHE), pair, prompt, task, REPLAY_METHODS, DRAWS, 0))
            clean_jobs.append(("crc_fixed", str(CLEAN_CACHE), pair, prompt, task, CLEAN_METHODS, DRAWS, LOO_DRAWS))

    all_by_task: list[dict] = []
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for res in pool.map(_eval_task_job, replay_jobs):
            all_by_task.extend(res["rows"])
            print(f"[DONE] {res['label']} in {res['elapsed_s']:.2f}s", flush=True)
    elapsed_replay = time.perf_counter() - t0

    t1 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for res in pool.map(_eval_task_job, clean_jobs):
            all_by_task.extend(res["rows"])
            print(f"[DONE] {res['label']} in {res['elapsed_s']:.2f}s", flush=True)
    elapsed_clean = time.perf_counter() - t1

    total_elapsed = time.perf_counter() - t_start
    summary = _aggregate_summary(all_by_task, CLEAN_METHODS)

    _csv_write(RESULTS_DIR / "stage0_summary.csv", summary)
    _csv_write(RESULTS_DIR / "stage0_by_task.csv", all_by_task)
    report = _fmt_md_report(summary, all_by_task, a4_rows, elapsed_replay, elapsed_clean, total_elapsed)
    (RESULTS_DIR / "stage0_report.md").write_text(report, encoding="utf-8")

    # Quick console summary
    flagged = [r for r in summary if r.get("flag_gt_002")]
    print(f"\nStage 0 complete in {total_elapsed:.1f}s. Replay flags (>0.02pp): {len(flagged)}")
    for r in flagged:
        print(
            f"  FLAG {r['setting']} {r['method']}: "
            f"got=({r['macro_saved']:.2f}, {r['micro_saved']:.2f}) "
            f"hist=({r['hist_macro']:.2f}, {r['hist_micro']:.2f})"
        )
    viol = [r for r in summary if r["cache"] == "crc_fixed" and (r["loo_dom"] or r["budget_exceed"] or r["p1_revised"])]
    print(f"Clean LOO/budget/p1 violations: {len(viol)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
