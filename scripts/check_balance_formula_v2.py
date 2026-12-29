"""Paired development replay of the current and unsmoothed, length-free L0 gates."""
import argparse
from collections import Counter
import numpy as np

import run_clear_v2_eval as ev
from src.clear_cost import CostRouter
from src.clear_objectives import BalanceRouter
from src.core import budget
from src.scoring import SAMPLES


class PureBalanceRouter(CostRouter):
    """Candidate formula with no length heuristic or smoothing pseudocount."""

    def __init__(self, x, margin, audit_size, *, all_exposed=False):
        super().__init__(x, margin)
        early = self.gr_passes_cfg[0]
        K = SAMPLES
        disagreement = np.rint(K * (1 - x.s[:, :-1])).sum(1)
        q = disagreement / (K * (x.M - 1))
        exposure = 1 + audit_size * (x.g.sum(0) - x.g) / (x.N - 1)
        if all_exposed:
            exposure = audit_size + 1
        h = early["need"].astype(np.int64)
        units = np.ceil(exposure * q[:, None]).astype(np.int64)
        early["need"] = h * np.maximum(1, units)


def gate_counts(x, n, b, current, pure, totals):
    early = current.gr_passes_cfg[0]
    eligible = early["elig"]
    dissent = np.rint(SAMPLES * (1 - x.s[:, :-1])).sum(1).astype(int)
    length = x.tok[:, -2, 0]
    total = int(length.sum())
    gsum = x.g.sum(0)
    # Compare the exact rational inequality with the implemented integer threshold.
    # Equal minimum balances imply equal decisions at every possible integer balance.
    for i in np.flatnonzero(eligible):
        for r in np.flatnonzero(current.gr_passes_cfg[2]["need"][i]):
            assert x.g[i, r] == 1
            top = (int(dissent[i]) + 1) * (x.N - 1 + n * (int(gsum[r]) - 1)) * total
            bottom = (SAMPLES * (x.M - 1) + 1) * (x.N - 1) * (total + int(length[i]) * x.N)
            assert (top + bottom - 1) // bottom == early["need"][i, r]
            totals["coordinates"] += 1
    passing = eligible & (early["need"] <= b).all(1)
    simple = eligible & (pure.gr_passes_cfg[0]["need"] <= b).all(1)
    assert np.array_equal(simple, eligible & (dissent == 0))
    totals["eligible"] += int(eligible.sum())
    totals["dissent"] += int((eligible & (dissent > 0)).sum())
    totals["current_unanimous"] += int((passing & (dissent == 0)).sum())
    totals["current_dissent"] += int((passing & (dissent > 0)).sum())
    totals["pure"] += int(simple.sum())
    return int(eligible.sum()), int((eligible & (dissent > 0)).sum()), [int(passing.sum()), int(simple.sum())]


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corrected", required=True, choices=["original", "reviewed"])
    protocol = parser.parse_args().corrected
    out = ev.CODE_DIR / "results/clear_objectives_pure/dev" / protocol
    seed, draws = 2026, 200
    metrics = "saved tok calls active errors E A B".split()
    rows, totals = [], Counter()
    for pair, prompt in ev.SETTINGS:
        for task in ev.tasks_for(prompt):
            x, tok, _, margin = ev.load_task_data(protocol, pair, prompt, task)
            n = ev.TASKS[task][1]
            b = budget(n)
            models = [BalanceRouter(x, margin, n), PureBalanceRouter(x, margin, n)]
            eligible, dissent, passing = gate_counts(x, n, b, *models, totals)
            rng = np.random.default_rng(seed)
            values = np.empty((2, draws, len(metrics)))
            for d in range(draws):
                S = rng.permutation(x.N)[:n]
                counts = models[0].grid.counts(S)
                for j, model in enumerate(models):
                    dec = model.run(S, b, counts=counts)
                    active = dec.action != 0
                    err = x.loss[np.arange(x.N), dec.action].sum(0)
                    risk = err / (x.N - n)
                    values[j, d] = (100 * active.mean(), 100 * tok[~dec.called].sum() / tok.sum(),
                                    100 * dec.called.mean(), active.sum(), err[0], *(100 * risk))
                    if d == 0:
                        check = ev._verify_loo_independent(model, S, b, dec, counts=counts)
                        assert not any(check[k] for k in ("dom", "budget_exceed", "p1_revised"))
                        totals["loo"] += check["total"]
            for j, name in enumerate(("current", "pure")):
                m = dict(zip(metrics, values[j].mean(0)))
                rows.append(dict(setting=f"{pair}/{prompt}", task=task, method=name, seed=seed, draws=draws,
                                 eligible=eligible, eligible_dissent=dissent, eligible_passing_full_budget=passing[j],
                                 **m, accuracy=100 * (1 - m["errors"] / m["active"])))
            print(pair, prompt, task, eligible, dissent, passing, flush=True)
    ev._write_csv(out / "paired_balance.csv", rows)
    print(dict(totals))
    for name in ("current", "pure"):
        keys = metrics + ["accuracy"]
        by_setting = [np.mean([[r[k] for k in keys] for r in rows
                               if r["setting"] == s and r["method"] == name], axis=0) for s in ev.SETTING_NAMES]
        print(name, *(f"{k}={v:.6f}" for k, v in zip(keys, np.mean(by_setting, axis=0))))


if __name__ == "__main__":
    run()
