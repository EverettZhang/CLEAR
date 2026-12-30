"""Reproduce the seed-2029 main comparison separately from the seed-2027 analyses."""
import _env
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from time import perf_counter
import numpy as np
from src import report
from src.replay import JOBS, PAPER, TASKS, evaluate

DEST = PAPER.parent / "rq1_2029"


def job(setting, task, suite, draws):
    rng = np.random.default_rng(2029)
    perms = [rng.permutation(TASKS[task][0]) for _ in range(draws)]
    data = evaluate(setting, task, suite, perms)
    if draws == 500:
        np.savez_compressed(DEST / "draws" / f"{suite}__{setting}__{task}.npz", **data)
    return setting, task, suite


if __name__ == "__main__":
    if "--smoke" in sys.argv:
        for suite in ("main", "controls"):
            print(job("S2", "HotpotQA", suite, 2))
    else:
        if "--summarize-only" not in sys.argv:
            (DEST / "draws").mkdir(parents=True, exist_ok=True)
            start = perf_counter()
            jobs = [(s, t, suite, 500) for s, t in JOBS for suite in ("main", "controls")]
            with ProcessPoolExecutor(9) as pool, (DEST / "replay.log").open("w") as log:
                for i, f in enumerate(as_completed([pool.submit(job, *j) for j in jobs]), 1):
                    print(f"{i}/{len(jobs)}", *f.result(), f"{perf_counter()-start:.1f}s", file=log, flush=True)
        import diagnostics
        report.PAPER = DEST
        diagnostics.diagnostics(main_only=True)
