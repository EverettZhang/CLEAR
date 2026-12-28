"""Four-factor single-change ablation from Agree_scan to Signed-Lex (Scan_S5zero) on seed=2027."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import csv
import io
import os
from pathlib import Path
import sys

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import numpy as np

CODE_DIR = Path(__file__).resolve().parents[1]
EXP_DIR = Path(__file__).resolve().parent
for _p in (str(CODE_DIR), str(EXP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from data_utils import CLEAN_CACHE, SETTINGS, make_context, tasks_for_setting, load_setting  # noqa: E402
from src.core import CAPS, budget  # noqa: E402
from src.scoring import TASKS  # noqa: E402
from stageB_combos import SBRunner, SBSpec  # noqa: E402
from tools.cache import load as cache_load  # noqa: E402

RESULTS_DIR = CODE_DIR / "results" / "formula_search"
SAMPLE_STATS_DIR = RESULTS_DIR / "sample_stats"
OUT_DIR = RESULTS_DIR / "stageC_v3"
BLIND_SEED = 2027
LOO_DRAWS = 10
SETTING_NAMES = tuple(f"{p}/{pr}" for p, pr in SETTINGS)
TASK_ORDER = ("FinQA", "FinanceBench", "HotpotQA", "SST-2", "AGNews")


def _variants() -> list[tuple[str, str, SBSpec]]:
    def mk(name: str, order_kind: str, filter_invalid: bool, margin_tie: bool, use_obsAB_ag: bool) -> SBSpec:
        return SBSpec(
            name=name,
            group="Abl_SignedLex",
            kind="scan",
            use_obsA_fin=True,
            use_obsAB_ag=use_obsAB_ag,
            filter_invalid=filter_invalid,
            order_kind=order_kind,
            clip_neg_logit=False,
            margin_tie=margin_tie,
        )

    return [
        ("Agree_scan", "Agree scan", mk("Agree_scan", "agree", False, False, False)),
        ("Agree+signfix", "Agree + signfix", mk("Agree+signfix", "s5_signfix_lex", False, False, False)),
        ("Agree+filter", "Agree + filter", mk("Agree+filter", "agree", True, False, False)),
        ("Agree+margin", "Agree + margin", mk("Agree+margin", "agree", False, True, False)),
        ("Agree+obsAB", "Agree + obsAB", mk("Agree+obsAB", "agree", False, False, True)),
        ("SLex-signfix", "Signed-Lex - signfix", mk("SLex-signfix", "agree", True, True, True)),
        ("SLex-filter", "Signed-Lex - filter", mk("SLex-filter", "s5_signfix_lex", False, True, True)),
        ("SLex-margin", "Signed-Lex - margin", mk("SLex-margin", "s5_signfix_lex", True, False, True)),
        ("SLex-obsAB", "Signed-Lex - obsAB", mk("SLex-obsAB", "s5_signfix_lex", True, True, False)),
        ("Scan_S5zero", "Signed-Lex", mk("Scan_S5zero", "s5_signfix_lex", True, True, True)),
    ]


def _load_ctx(pair: str, prompt: str, task: str):
    batches, _, costs = load_setting(CLEAN_CACHE, pair, prompt)
    x = batches[task]
    with np.load(SAMPLE_STATS_DIR / f"{task}__{pair}__{prompt}.npz", allow_pickle=False) as stats:
        st = {k: stats[k] for k in stats.files}
    if not np.array_equal(st["ids"], x.ids.astype(str)):
        id_map = {str(uid): i for i, uid in enumerate(st["ids"])}
        idx = np.array([id_map[str(uid)] for uid in x.ids], dtype=int)
        st = {k: v[idx] for k, v in st.items()}
    return make_context(x, pair, prompt, st, costs[task])


def _run_job(args: tuple[str, str, str, int, int]) -> list[dict]:
    pair, prompt, task, draws, loo_draws = args
    ctx = _load_ctx(pair, prompt, task)
    x = ctx.x
    main_tok = ctx.main_tok
    tok_total = float(main_tok.sum())
    usd_item = ctx.usd_per_item
    n = TASKS[task][1]
    b = budget(n)
    caps = np.asarray(CAPS)
    rng = np.random.default_rng(BLIND_SEED)
    audits = [rng.permutation(x.N)[:n] for _ in range(draws)]
    shared_cache: dict = {}
    out_rows = []
    for name, label, sp in _variants():
        runner = SBRunner(ctx, sp, b, shared_cache)
        saved = np.empty(draws, dtype=np.float64)
        tok = np.empty(draws, dtype=np.float64)
        usd = np.empty(draws, dtype=np.float64)
        over = np.empty(draws, dtype=np.float64)
        dom = loo_total = bud_exc = 0
        for draw, S in enumerate(audits):
            dec = runner.run(S, b, counts=None)
            act = dec.action
            risk = x.loss[np.arange(x.N), act].sum(axis=0) / float(x.N - n)
            saved[draw] = 100.0 * (act > 0).mean()
            tok[draw] = 100.0 * float(main_tok[~dec.called].sum()) / tok_total
            usd[draw] = float(usd_item[dec.called].sum()) / float(x.N)
            over[draw] = 100.0 * float((risk > caps + 1e-12).any())
            if draw < loo_draws:
                v = runner.verify(S, b, dec, counts=None, draw_idx=draw)
                dom += int(v["dom"])
                loo_total += int(v["total"])
                bud_exc += int(v["budget_exceed"])
        out_rows.append({
            "setting": f"{pair}/{prompt}",
            "task": task,
            "N": x.N,
            "n": n,
            "method": name,
            "label": label,
            "draws": draws,
            "saved": float(saved.mean()),
            "tok": float(tok.mean()),
            "usd_1k": float(usd.mean()),
            "over": float(over.mean()),
            "loo_dom": dom,
            "loo_total": loo_total,
            "budget_exceed": bud_exc,
        })
    return out_rows


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0].keys()), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    path.write_text(buf.getvalue(), encoding="utf-8", newline="")


def _aggregate(by_task: list[dict]) -> list[dict]:
    by_st: dict[tuple[str, str], dict] = {}
    for st in SETTING_NAMES:
        for name, label, _ in _variants():
            grp = [r for r in by_task if r["setting"] == st and r["method"] == name]
            by_st[(st, name)] = {
                "saved": float(np.mean([r["saved"] for r in grp])),
                "tok": float(np.mean([r["tok"] for r in grp])),
                "usd_1k": float(np.mean([r["usd_1k"] for r in grp])),
                "over": float(np.mean([r["over"] for r in grp])),
            }
    agr_mean = float(np.mean([by_st[(st, "Agree_scan")]["saved"] for st in SETTING_NAMES]))
    slex_mean = float(np.mean([by_st[(st, "Scan_S5zero")]["saved"] for st in SETTING_NAMES]))
    summary = []
    for name, label, _ in _variants():
        mean_saved = float(np.mean([by_st[(st, name)]["saved"] for st in SETTING_NAMES]))
        s2_saved = by_st[("SwapS2/P0", name)]["saved"]
        tok_pct = float(np.mean([by_st[(st, name)]["tok"] for st in SETTING_NAMES]))
        over_pct = float(np.mean([by_st[(st, name)]["over"] for st in SETTING_NAMES]))
        task_means = {}
        for t in TASK_ORDER:
            t_rows = [r for r in by_task if r["method"] == name and r["task"] == t]
            task_means[t] = float(np.mean([r["saved"] for r in t_rows]))
        t_all = [r for r in by_task if r["method"] == name]
        summary.append({
            "method": name,
            "label": label,
            "FinQA": task_means["FinQA"],
            "FinanceBench": task_means["FinanceBench"],
            "HotpotQA": task_means["HotpotQA"],
            "SST-2": task_means["SST-2"],
            "AGNews": task_means["AGNews"],
            "mean_saved": mean_saved,
            "d_vs_agree": mean_saved - agr_mean,
            "d_vs_slex": mean_saved - slex_mean,
            "S2": s2_saved,
            "tok_pct": tok_pct,
            "over_pct": over_pct,
            "loo_dom": int(sum(r["loo_dom"] for r in t_all)),
            "loo_total": int(sum(r["loo_total"] for r in t_all)),
            "budget_exceed": int(sum(r["budget_exceed"] for r in t_all)),
        })
    return summary


def main() -> None:
    smoke = "--smoke" in sys.argv
    draws = 2 if smoke else 500
    loo_draws = 2 if smoke else LOO_DRAWS
    jobs = [
        (pair, prompt, task, draws, loo_draws)
        for pair, prompt in SETTINGS
        for task in tasks_for_setting(prompt)
    ]
    by_task: list[dict] = []
    with ProcessPoolExecutor(max_workers=8) as pool:
        for rows in pool.map(_run_job, jobs):
            by_task.extend(rows)
            print(f"{rows[0]['setting']} {rows[0]['task']} done", flush=True)
    summary = _aggregate(by_task)
    print("=== SUMMARY ===")
    for r in summary:
        print(
            f"{r['method']:15s} FinQA={r['FinQA']:6.3f} FB={r['FinanceBench']:6.3f} "
            f"Hotp={r['HotpotQA']:6.3f} SST2={r['SST-2']:6.3f} AGN={r['AGNews']:6.3f} "
            f"Mean={r['mean_saved']:6.3f} dAgr={r['d_vs_agree']:+.3f} dSL={r['d_vs_slex']:+.3f} "
            f"S2={r['S2']:6.3f} Tok={r['tok_pct']:5.2f} Over={r['over_pct']:5.2f} "
            f"dom={r['loo_dom']}/{r['loo_total']}"
        )
    if not smoke:
        _write_csv(OUT_DIR / "signed_lex_ablation_by_task.csv", by_task)
        _write_csv(OUT_DIR / "signed_lex_ablation.csv", summary)
        # Strict parity check against ablation_2027_500.csv
        ref = {
            r["method"]: float(r["mean_saved"])
            for r in csv.DictReader((OUT_DIR / "ablation_2027_500.csv").open(encoding="utf-8"))
        }
        for r in summary:
            if r["method"] in ref:
                diff = abs(r["mean_saved"] - ref[r["method"]])
                print(f"PARITY {r['method']}: diff={diff:.3e}")
                assert diff < 1e-9, f"Parity mismatch for {r['method']}: {diff}"
        assert all(r["loo_dom"] == 0 for r in summary), "LOO violation detected!"


if __name__ == "__main__":
    main()
