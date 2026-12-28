"""Additional offline diagnostics on the DIR-fixed seed=2027 caches (zero LLM calls).

Computes:
1. Per-setting CLEAR-Pro vs Relay-Scan token/review gap & SST-2 share (plus Drop-SST-2).
2. Per-setting Signed-Lex vs Agree scan task breakdown (P0, S1, S2, P1, P2).
3. Per-task exceedance (Over%) for all 5 locked rules.
4. End-to-end token counts (local 4B/27B main+5 samples vs late API main+5 samples).
5. External non-monotone baselines (Aldirawi-Grid, Envelope CRC) on seed=2027 (500 draws x 5 settings).
6. Question-level (item-heterogeneity) bootstrap check on P0 & 5-set for CLEAR-Pro vs Agree/Clipped/Relay.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import sys
import numpy as np

CODE_DIR = Path(__file__).resolve().parents[1]
EXP_DIR = Path(__file__).resolve().parent
for _p in (str(CODE_DIR), str(EXP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from data_utils import CLEAN_CACHE, EXTRACTED_DIR, RESULTS_DIR, SETTINGS, load_meta, load_sample_stats, load_setting, make_context, tasks_for_setting  # noqa: E402
from src.baselines import grid_rule  # noqa: E402
from src.core import CAPS, Grid, budget  # noqa: E402
from src.scoring import TASKS  # noqa: E402
from stageB_combos import SB_MAP, SBRunner  # noqa: E402
import stageC_final_blind as sc  # noqa: E402

OUT_PATH = RESULTS_DIR / "stageC_v3" / "extra_diagnostics_2027.json"
BLIND_SEED = 2027
DRAWS = 500


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _part1_to_3_from_csv() -> dict:
    bt = _read_csv(RESULTS_DIR / "stageC" / "by_task_500.csv")
    ab_bt = _read_csv(RESULTS_DIR / "stageC_v3" / "ablation_2027_by_task.csv")
    bt_m = {(r["setting"], r["task"], r["method"]): r for r in bt}
    ab_m = {(r["setting"], r["task"], r["method"]): r for r in ab_bt}

    pro_key, rel_key = "Pro_sM_W1f_g0.5_s0", "Scan_S5clip_GR"
    sst2_tok_decomp = {}
    all_tok_diffs, all_sav_diffs = [], []
    drop_sst2_pro_s, drop_sst2_rel_s = [], []
    drop_sst2_pro_t, drop_sst2_rel_t = [], []
    for pair, prompt in SETTINGS:
        st = f"{pair}/{prompt}"
        ts = tasks_for_setting(prompt)
        k = len(ts)
        per_task = {}
        tot_dt = 0.0
        tot_ds = 0.0
        for t in ts:
            rp, rr = bt_m[(st, t, pro_key)], bt_m[(st, t, rel_key)]
            ds = float(rp["saved"]) - float(rr["saved"])
            dt = float(rp["tok"]) - float(rr["tok"])
            per_task[t] = {"dSaved": round(ds, 4), "dTok": round(dt, 4), "pro_tok": round(float(rp["tok"]), 2), "rel_tok": round(float(rr["tok"]), 2)}
            tot_ds += ds / k
            tot_dt += dt / k
        sst_contrib = per_task["SST-2"]["dTok"] / k
        sst2_tok_decomp[st] = {
            "mean_dSaved": round(tot_ds, 4),
            "mean_dTok": round(tot_dt, 4),
            "sst2_contrib_dTok": round(sst_contrib, 4),
            "sst2_share_pct": round(100.0 * sst_contrib / tot_dt, 2) if abs(tot_dt) > 1e-9 else None,
            "per_task": per_task,
        }
        all_sav_diffs.append(tot_ds)
        all_tok_diffs.append(tot_dt)
        non_sst = [t for t in ts if t != "SST-2"]
        drop_sst2_pro_s.append(float(np.mean([float(bt_m[(st, t, pro_key)]["saved"]) for t in non_sst])))
        drop_sst2_rel_s.append(float(np.mean([float(bt_m[(st, t, rel_key)]["saved"]) for t in non_sst])))
        drop_sst2_pro_t.append(float(np.mean([float(bt_m[(st, t, pro_key)]["tok"]) for t in non_sst])))
        drop_sst2_rel_t.append(float(np.mean([float(bt_m[(st, t, rel_key)]["tok"]) for t in non_sst])))

    sst2_tok_decomp["5-set_mean"] = {
        "mean_dSaved": round(float(np.mean(all_sav_diffs)), 4),
        "mean_dTok": round(float(np.mean(all_tok_diffs)), 4),
        "sst2_contrib_dTok": round(float(np.mean([sst2_tok_decomp[f"{p}/{pr}"]["sst2_contrib_dTok"] for p, pr in SETTINGS])), 4),
        "drop_sst2_pro_saved": round(float(np.mean(drop_sst2_pro_s)), 4),
        "drop_sst2_rel_saved": round(float(np.mean(drop_sst2_rel_s)), 4),
        "drop_sst2_dSaved": round(float(np.mean(drop_sst2_pro_s) - np.mean(drop_sst2_rel_s)), 4),
        "drop_sst2_pro_tok": round(float(np.mean(drop_sst2_pro_t)), 4),
        "drop_sst2_rel_tok": round(float(np.mean(drop_sst2_rel_t)), 4),
        "drop_sst2_dTok": round(float(np.mean(drop_sst2_pro_t) - np.mean(drop_sst2_rel_t)), 4),
    }

    slex_by_setting = {}
    for pair, prompt in SETTINGS:
        st = f"{pair}/{prompt}"
        ts = tasks_for_setting(prompt)
        slex_by_setting[st] = {
            t: round(float(ab_m[(st, t, "Scan_S5zero")]["saved"]) - float(ab_m[(st, t, "Agree_scan")]["saved"]), 3)
            for t in ts
        }

    locked = ["Scan_S5clip_GR", "Pro_sM_W1f_g0.5_s0", "Pro_W1f_g0.75_s0", "CLEAR_Zero_W4g1_tP1", "Eco_W1f_skew_0.75b"]
    over_by_task = {}
    for m in locked:
        over_by_task[m] = {}
        for t in ("FinQA", "FinanceBench", "HotpotQA", "SST-2", "AGNews"):
            vals = [float(bt_m[(f"{p}/{pr}", t, m)]["over"]) for p, pr in SETTINGS if (f"{p}/{pr}", t, m) in bt_m]
            over_by_task[m][t] = round(float(np.mean(vals)), 2)

    return {
        "pro_vs_relay_tok_decomp": sst2_tok_decomp,
        "signed_lex_vs_agree_by_setting": slex_by_setting,
        "locked_over_by_task": over_by_task,
    }


def _part4_end_to_end_tokens() -> dict:
    """Summarize local (4B, 27B) and late (API) mean tokens per item (main + 5 samples)."""
    out = {}
    for pair, prompt in (("Primary", "P0"), ("SwapS1", "P0"), ("SwapS2", "P0")):
        meta = load_meta(CLEAN_CACHE, prompt)
        batches, _, _ = load_setting(CLEAN_CACHE, pair, prompt)
        task_stats = {}
        for t, x in batches.items():
            roles = ("qwen", "terra") if pair == "SwapS2" else (("qwen", "qwen27", "swap") if pair == "SwapS1" else ("qwen", "qwen27", "terra"))
            st_d = {}
            for j, role in enumerate(roles):
                main_in = float(x.tok[:, j, 0].mean())
                main_out = float(x.tok[:, j, 1].mean())
                samp = np.array(meta["sampling"][f"{t}/{role}"], dtype=np.float64)
                samp_in = float(samp[:, 0].mean())
                samp_out = float(samp[:, 1].mean())
                st_d[role] = {
                    "main_in": round(main_in, 1),
                    "main_out": round(main_out, 1),
                    "samp_in": round(samp_in, 1),
                    "samp_out": round(samp_out, 1),
                    "total": round(main_in + main_out + samp_in + samp_out, 1),
                }
            task_stats[t] = st_d
        # Equal task mean across 5 tasks
        agg = {}
        for role in next(iter(task_stats.values())).keys():
            agg[role] = {k: round(float(np.mean([task_stats[t][role][k] for t in task_stats])), 1) for k in ("main_in", "main_out", "samp_in", "samp_out", "total")}
        out[f"{pair}/{prompt}"] = {"mean_per_item": agg, "by_task": task_stats}
    return out


def _eval_ext_job(args: tuple[str, str, str]) -> list[dict]:
    pair, prompt, task = args
    batches, _, costs = load_setting(CLEAN_CACHE, pair, prompt)
    x = batches[task]
    grid = Grid(x)
    n = TASKS[task][1]
    caps = np.asarray(CAPS)
    main_tok = costs[task]["main_tok"]
    tok_tot = float(main_tok.sum())
    usd_item = costs[task]["usd_per_item"]
    rng = np.random.default_rng(BLIND_SEED)
    audits = [rng.permutation(x.N)[:n] for _ in range(DRAWS)]
    rows = []
    for name in ("Aldirawi-Grid", "Envelope CRC"):
        sv = np.empty(DRAWS); tk = np.empty(DRAWS); us = np.empty(DRAWS); ov = np.empty(DRAWS)
        es = np.empty((DRAWS, 3))
        for d, S in enumerate(audits):
            cnts = grid.counts(S)
            dec = grid_rule(name, grid, S, cnts, CAPS)
            act = dec.action
            risk = x.loss[np.arange(x.N), act].sum(axis=0) / float(x.N - n)
            sv[d] = 100.0 * (act > 0).mean()
            tk[d] = 100.0 * float(main_tok[~dec.called].sum()) / tok_tot
            us[d] = float(usd_item[dec.called].sum()) / float(x.N)
            es[d] = 100.0 * risk
            ov[d] = 100.0 * float((risk > caps + 1e-12).any())
        rows.append({
            "setting": f"{pair}/{prompt}", "task": task, "method": name,
            "saved": float(sv.mean()), "tok": float(tk.mean()), "usd_1k": float(us.mean()),
            "E": float(es[:, 0].mean()), "A": float(es[:, 1].mean()), "B": float(es[:, 2].mean()),
            "over": float(ov.mean()),
        })
    return rows


def _part5_external_baselines() -> dict:
    jobs = [(p, pr, t) for p, pr in SETTINGS for t in tasks_for_setting(pr)]
    rows = []
    with ProcessPoolExecutor(max_workers=8) as pool:
        for res in pool.map(_eval_ext_job, jobs):
            rows.extend(res)
    summary = {}
    for name in ("Aldirawi-Grid", "Envelope CRC"):
        by_st = {}
        for p, pr in SETTINGS:
            st = f"{p}/{pr}"
            sub = [r for r in rows if r["method"] == name and r["setting"] == st]
            by_st[st] = {k: float(np.mean([r[k] for r in sub])) for k in ("saved", "tok", "usd_1k", "E", "A", "B", "over")}
        summary[name] = {
            "5-set": {k: round(float(np.mean([by_st[st][k] for st in by_st])), 2) for k in ("saved", "tok", "usd_1k", "E", "A", "B", "over")},
            "by_setting": {st: {k: round(v, 2) for k, v in d.items()} for st, d in by_st.items()},
        }
    return summary


def _item_boot_job(args: tuple[str, str, str]) -> dict:
    """Compute mean release indicator per item across 500 draws for item-level bootstrap."""
    pair, prompt, task = args
    locked, _ = sc.load_locked_recipes()
    entry_map = {e["method"]: e for e in locked["recipes"]}
    ctx = sc._load_ctx_from_cache(CLEAN_CACHE, pair, prompt, task, recompute_stats=False)
    x = ctx.x
    n = TASKS[task][1]
    b = budget(n)
    audits = sc.blind_audits(x.N, n, DRAWS, seed=BLIND_SEED)
    shared = {}
    from stageC_unified_abl_and_fin import _reconstruct_spec
    specs = [
        ("Agree_scan", SB_MAP["Agree_scan"]),
        ("Scan_S5clip", SB_MAP["Scan_S5clip"]),
        ("Scan_S5clip_GR", _reconstruct_spec(entry_map["Scan_S5clip_GR"]["spec"])),
        ("Pro_sM_W1f_g0.5_s0", _reconstruct_spec(entry_map["Pro_sM_W1f_g0.5_s0"]["spec"])),
    ]
    runners = [(m, sc._make_runner(ctx, sp, b, shared)) for m, sp in specs]
    grid_map = {id(r.grid): r.grid for _, r in runners if getattr(r, "grid", None) is not None}
    C_by_grid = {gid: [g.counts(S) for S in audits] for gid, g in grid_map.items()}
    rel_sum = {m: np.zeros(x.N, dtype=np.float64) for m, _ in runners}
    for d, S in enumerate(audits):
        for m, r in runners:
            use_C = C_by_grid[id(r.grid)][d] if getattr(r, "grid", None) is not None else None
            dec = r.run(S, b, counts=use_C)
            rel_sum[m] += (dec.action > 0).astype(np.float64)
    return {
        "setting": f"{pair}/{prompt}", "task": task, "N": x.N,
        "item_rates": {m: (rel_sum[m] / float(DRAWS)) for m in rel_sum},
    }


def _part6_item_bootstrap() -> dict:
    jobs = [(p, pr, t) for p, pr in SETTINGS for t in tasks_for_setting(pr)]
    data = {}
    with ProcessPoolExecutor(max_workers=8) as pool:
        for res in pool.map(_item_boot_job, jobs):
            data[(res["setting"], res["task"])] = res["item_rates"]
    rng = np.random.default_rng(2027999)
    reps = 2000
    pairs = [
        ("Pro_sM_W1f_g0.5_s0", "Agree_scan"),
        ("Pro_sM_W1f_g0.5_s0", "Scan_S5clip"),
        ("Pro_sM_W1f_g0.5_s0", "Scan_S5clip_GR"),
        ("Scan_S5clip_GR", "Scan_S5clip"),
    ]
    out = {}
    for m, ref in pairs:
        # Stratified item bootstrap across questions within each task (coupling settings on the same task IDs!)
        task_names = ("FinQA", "FinanceBench", "HotpotQA", "SST-2", "AGNews")
        boot_vals = np.zeros(reps, dtype=np.float64)
        point_val = 0.0
        for t in task_names:
            sts = [f"{p}/{pr}" for p, pr in SETTINGS if (f"{p}/{pr}", t) in data]
            ws = np.array([1.0 / (5.0 * len(tasks_for_setting(st.split("/")[1]))) for st in sts], dtype=np.float64)
            diffs_by_st = np.stack([100.0 * (data[(st, t)][m] - data[(st, t)][ref]) for st in sts], axis=0)
            weighted_item = (ws[:, None] * diffs_by_st).sum(axis=0)  # (N_t,)
            point_val += float(weighted_item.mean())
            N_t = len(weighted_item)
            idx = rng.integers(0, N_t, size=(reps, N_t))
            boot_vals += weighted_item[idx].mean(axis=1)
        lo, hi = np.quantile(boot_vals, [0.025, 0.975])
        out[f"{m} - {ref}"] = {
            "mean_pp": round(point_val, 3),
            "item_ci_lo": round(float(lo), 3),
            "item_ci_hi": round(float(hi), 3),
        }
    return out


def main() -> int:
    res = _part1_to_3_from_csv()
    print("[Extra] CSV decompositions done", flush=True)
    res["end_to_end_tokens"] = _part4_end_to_end_tokens()
    print("[Extra] End-to-end tokens done", flush=True)
    res["external_baselines_2027"] = _part5_external_baselines()
    print("[Extra] External baselines done:", json.dumps(res["external_baselines_2027"]), flush=True)
    res["item_bootstrap_5set"] = _part6_item_bootstrap()
    print("[Extra] Item bootstrap done:", json.dumps(res["item_bootstrap_5set"]), flush=True)
    OUT_PATH.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Extra] Saved -> {OUT_PATH}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
