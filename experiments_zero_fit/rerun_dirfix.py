"""Re-run Stage C main evaluation & bootstrap after fixing DIR_SUFFIX_RE in src/scoring.py.

Preserves stageC/dir_sensitivity.csv (the pre-fix vs post-fix audit table).
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import sys
import time

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import numpy as np  # noqa: E402
import stageC_final_blind as sc  # noqa: E402


def main() -> int:
    t0 = time.perf_counter()
    sc.ensure_extracted()
    locked, locked_recipes = sc.load_locked_recipes()
    locked_names = [e["method"] for e in locked["recipes"]]
    locked_entries = locked["recipes"]

    jobs = [
        (str(sc.CKPT_DIR / f"{pair}__{prompt}__{task}.json"), pair, prompt, task, sc.DRAWS, sc.LOO_DRAWS, locked_entries)
        for pair, prompt in sc.SETTINGS
        for task in sc.tasks_for_setting(prompt)
    ]
    by_task = []
    series_map = {}
    loo_errors = []
    with ProcessPoolExecutor(max_workers=sc.WORKERS) as pool:
        for res in pool.map(sc._eval_main_job, jobs):
            by_task.extend(res["rows"])
            loo_errors.extend(res["loo_errors"])
            pair, prompt, task = res["label"].split("/")
            st = f"{pair}/{prompt}"
            with np.load(res["npz_path"], allow_pickle=False) as data:
                for k in data.files:
                    series_map[(st, task, k)] = data[k]
            tag = "CKPT" if res.get("from_ckpt") else f"{res['elapsed_s']:.1f}s"
            print(f"  [DONE] {res['label']:<28s} ({tag})", flush=True)

    assert not loo_errors, f"LOO errors: {loo_errors[:5]}"
    safety = sc.run_blind_safety_audits(locked_recipes, by_task)
    # Preserve pre-fix dir_fixed_rebuild metadata & dir_sensitivity.csv!
    old_safety = json.loads((Path(sc.CODE_DIR) / "results" / "_pre_dirfix_backup" / "stageC" / "safety_500.json").read_text("utf-8"))
    for k in ("dir_fixed_rebuild", "dir_fixed_loo_dom", "dir_fixed_loo_total", "dir_fixed_budget_exceed", "dir_fixed_p1_revised"):
        if k in old_safety:
            safety[k] = old_safety[k]
    safety["scoring_dir_suffix_fixed_in_primary"] = True

    method_order = [*sc.BASE_METHODS, *sc.CONTROL_METHODS, *locked_names]
    _, summary, drop_rows = sc._aggregate_summary(by_task, method_order)
    ci_rows = sc.compute_paired_bootstrap(series_map, locked_names)

    sc._csv_write(sc.OUT_DIR / "summary_500.csv", summary)
    sc._csv_write(sc.OUT_DIR / "by_task_500.csv", by_task)
    sc._csv_write(sc.OUT_DIR / "ci_bootstrap.csv", ci_rows)
    sc._csv_write(sc.OUT_DIR / "drop_agnews.csv", drop_rows)
    (sc.OUT_DIR / "safety_500.json").write_text(json.dumps(safety, indent=2, ensure_ascii=False), encoding="utf-8")

    b2_rows = list(csv.DictReader((sc.OUT_DIR / "stageB2_summary.csv").open("r", encoding="utf-8")))
    raw_dir_sens = list(csv.DictReader((sc.OUT_DIR / "dir_sensitivity.csv").open("r", encoding="utf-8")))
    dir_sens = [
        {
            k: (v if k in ("scope", "method") else (int(v) if k == "dir_fin_loo_dom" else float(v)))
            for k, v in r.items()
        }
        for r in raw_dir_sens
    ]
    sc._write_report(
        total_elapsed=time.perf_counter() - t0,
        locked=locked,
        b2_rows=b2_rows,
        summary=summary,
        drop_rows=drop_rows,
        ci_rows=ci_rows,
        by_task=by_task,
        safety=safety,
        dir_rebuild=old_safety["dir_fixed_rebuild"],
        dir_sens=dir_sens,
    )
    print(
        f"[StageC dirfix] DONE in {time.perf_counter() - t0:.1f}s | all_passed={safety['all_passed']} | "
        f"LOO dom={safety['loo']['dom']}/{safety['loo']['total_checks']:,} | "
        f"LB={safety['label_blindness']['pass_count']}/{safety['label_blindness']['fail_count']} | "
        f"MR={safety['masked_replay']['pass_count']}/{safety['masked_replay']['fail_count']}",
        flush=True,
    )
    return 0 if safety["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
