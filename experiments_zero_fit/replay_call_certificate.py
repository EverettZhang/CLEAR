"""Compare first-gate call plans and eager Joint with the deployed local windows."""
from concurrent.futures import ProcessPoolExecutor
from copy import copy
import csv
import os
from pathlib import Path
import sys

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from src.clear_plus import ClearPlusRouter, LOCKED_METHODS
from tools.cache import load

BASE = CODE / "results" / "formula_search"
DATA = CODE / "results" / "crc_fixed" / "original" / "data" / "cascades"


def replay(job):
    path, draws = job
    task, pair, prompt = path.stem.split("__")
    x = load(DATA, task, pair, prompt)
    with np.load(BASE / "sample_stats" / (path.stem + ".npz")) as stats:
        pos = {uid: i for i, uid in enumerate(stats["ids"])}
        margin = stats["margin"][[pos[str(uid)] for uid in x.ids]]
    n = 38 if task == "FinanceBench" else x.N // 10
    rng = np.random.default_rng(2027)
    audits = [rng.permutation(x.N)[:n] for _ in range(draws)]
    rows = []
    for name in LOCKED_METHODS[1:]:
        free = ClearPlusRouter(x, name, sample_margin=margin)
        first, eager = copy(free), copy(free)
        first.gr_passes_cfg = free.gr_passes_cfg[:1]
        # Every queued item passes the call filter. Actual admission requirements
        # and all priorities are unchanged. Joint now sees every remaining item.
        eager.gr_passes_cfg = [
            dict(p, best_need=np.zeros_like(p["best_need"])) for p in free.gr_passes_cfg
        ]
        bad_plan = bad_action = skipped = joint = local = released = 0
        risks = []
        for audit in audits:
            counts = free.grid.counts(audit)
            actual = free.run(audit, counts=counts)
            plan = first.run(audit, counts=counts)
            full = eager.run(audit, counts=counts)
            bad_plan += int(np.count_nonzero(plan.called != actual.called))
            bad_action += int(np.count_nonzero(full.action != actual.action))
            skipped += int(np.count_nonzero(full.called & ~actual.called))
            risks.append(100 * x.loss[np.arange(x.N), actual.action].sum(axis=0) / (x.N - n))
            joint += actual.info["joint_rec"]
            local += int(np.count_nonzero(actual.p1))
            released += int(np.count_nonzero(actual.action))
        summary = {}
        for metric, values in zip("EAB", np.asarray(risks).T):
            summary[metric] = values.mean()
            summary[metric + "_se"] = values.std(ddof=1) / np.sqrt(draws)
        rows.append(dict(setting=pair+"/"+prompt, task=task, method=free.spec.stage_c_name,
                         draws=draws, queries=(x.N-n)*draws, pass1=local, pruned=skipped,
                         joint=joint, released=released, call_mismatch=bad_plan,
                         action_mismatch=bad_action, **summary))
    return rows


if __name__ == "__main__":
    smoke = "--smoke" in sys.argv
    files = sorted(DATA.glob("*__*__P?.jsonl"))
    jobs = [(p, 2 if smoke else 500) for p in files]
    with ProcessPoolExecutor(max_workers=8) as pool:
        results = []
        for rows in pool.map(replay, jobs):
            results.extend(rows)
            print(rows[0]["setting"], rows[0]["task"], "done", flush=True)
    for k in ("queries", "pass1", "pruned", "joint", "released", "call_mismatch", "action_mismatch"):
        print(k, sum(r[k] for r in results))
    if not smoke:
        with (BASE / "stageC_v3" / "call_certificate.csv").open("w", newline="", encoding="utf8") as f:
            out = csv.DictWriter(f, fieldnames=list(results[0]))
            out.writeheader()
            out.writerows(results)
