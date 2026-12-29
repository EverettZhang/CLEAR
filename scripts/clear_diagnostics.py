"""Post-hoc checks. For rebuilt inputs use the same --corrected protocol as the evaluation."""
from run_clear_v2_eval import (
    CODE_DIR, SETTINGS, TASK_ORDER, DRAWS, BOOT_SEED, BOOT_REPS, STAGEC_CKPT,
    CORRECTED, MAIN_PROTOCOL, OUT_DIR,
    _boot_ci, _write_csv, load_task_data, tasks_for, ClearPlusRouter, budget, TASKS, BLIND_SEED,
)
from src.core import Grid
from concurrent.futures import ProcessPoolExecutor
import numpy as np

OUT = OUT_DIR if CORRECTED else CODE_DIR / "results" / "clear_replay"
PRO, CLIP, RELAY = "CLEAR-Pro", "Scan-S5clip", "Relay-Scan"


def sweep():
    """Keep coverage fixed at one. Include the disabled early and middle exits."""
    rows = []
    for task in TASK_ORDER:
        x = load_task_data(MAIN_PROTOCOL, "Primary", "P0", task)[0]
        grid = Grid(x)
        for middle in np.unique(grid.cuts[:, 1]):
            ks = np.flatnonzero((grid.cuts[:, 1] == middle) & (grid.u == 0))
            ks = ks[np.argsort(-grid.t[ks])]
            actions = grid.actions(ks[:, None], np.arange(x.N))
            losses = x.loss[np.arange(x.N), actions].astype(int)
            changes = np.diff(losses[:, :, 2], axis=0, prepend=losses[:1, :, 2])
            for k, a, loss, delta in zip(ks, actions, losses, changes):
                e, trace, b = loss.sum(axis=0)
                rows.append(dict(task=task, t1=grid.t[k], t2=middle, t3=0,
                                 releases=(a > 0).sum(), early=(a == 1).sum(),
                                 E=e, A=trace, B=b, new_B=(delta > 0).sum(),
                                 corrected_B=(delta < 0).sum()))
    _write_csv(OUT / "fixed_coverage.csv", rows)
    print("FinQA with middle disabled", [r["B"] for r in rows
                                         if r["task"] == "FinQA" and np.isinf(r["t2"])])


def estimates(out=OUT, controls=STAGEC_CKPT):
    data = {}
    for p, pr in SETTINGS:
        for t in tasks_for(pr):
            suffix = f"{p}__{pr}__{t}.npz"
            with np.load(out / "ckpt" / ("orig__" + suffix)) as z:
                data[p, pr, t] = dict(z)
            with np.load(controls / suffix) as z:
                for name in ("CLEAR(orig)", "Agree_scan", "Late(orig)", "CompCRC"):
                    for j, metric in enumerate(("saved", "tok")):
                        data[p, pr, t][name + "__" + metric] = z[name][j]

    idx = np.random.default_rng(BOOT_SEED).integers(0, DRAWS, size=(BOOT_REPS, DRAWS))
    rows, cost_rows = [], []
    for scope, tasks in [("All", TASK_ORDER), *((t, [t]) for t in TASK_ORDER),
                         ("No SST-2", [t for t in TASK_ORDER if t != "SST-2"]),
                         ("QA only", TASK_ORDER[:3]), ("Finance", TASK_ORDER[:2])]:
        def mean(method, metric):
            settings = []
            for p, pr in SETTINGS:
                active = [t for t in tasks_for(pr) if t in tasks]
                if active:
                    settings.append(np.mean([data[p, pr, t][method + "__" + metric]
                                             for t in active], axis=0))
            return np.mean(settings, axis=0)

        pairs = [(PRO, CLIP), (PRO, RELAY), (PRO, "CLEAR(orig)"), (PRO, "Late(orig)"),
                 (PRO, "CompCRC"), (CLIP, "Scan-S5zero"), (RELAY, CLIP),
                 ("Pro-noJoint", RELAY), (PRO, "Pro-noJoint"), (CLIP, "Agree_scan")]
        for child, parent in pairs:
            row = dict(scope=scope, child=child, parent=parent)
            for m in ("saved", "tok"):
                vals = _boot_ci(mean(child, m) - mean(parent, m), idx)
                row.update(zip((m, m+"_lo", m+"_hi"), vals))
            rows.append(row)
            if scope == "All" or parent == CLIP and child == PRO:
                print(scope, child, parent, *(round(v, 4) for v in list(row.values())[3:]))

        direct = mean(PRO, "pass1_tok")
        skipped = mean(PRO, "tok") - direct
        print(scope, "token split", direct.mean(), skipped.mean())
        cost = dict(scope=scope, direct=direct.mean(), skipped=skipped.mean(),
                    clip=mean(CLIP, "tok").mean(), over=mean(PRO, "over").mean())
        for metric in "EAB":
            cost.update(zip((metric, metric+"_lo", metric+"_hi"), _boot_ci(mean(PRO, metric), idx)))
        cost_rows.append(cost)
    _write_csv(out / "paired.csv", rows)
    _write_csv(out / "token_risk.csv", cost_rows)


def hotpot(setting, draws=20000):
    # Continue beyond the reported 500, preserving shared permutations across settings.
    p, pr = setting
    x, _, _, margin = load_task_data(MAIN_PROTOCOL, p, pr, "HotpotQA")
    router = ClearPlusRouter(x, PRO, sample_margin=margin)
    n = TASKS[x.task][1]
    b = budget(n)
    rng = np.random.default_rng(BLIND_SEED)
    errors = np.empty(draws)
    for j in range(DRAWS):
        rng.permutation(x.N)
    for j in range(draws):
        dec = router.run(rng.permutation(x.N)[:n], b)
        errors[j] = 100 * x.loss[np.arange(x.N), dec.action, 2].sum() / (x.N - n)
        if (j + 1) % 5000 == 0:
            print(f"{MAIN_PROTOCOL} {p}/{pr} {j+1}/{draws}", flush=True)
    return errors


if __name__ == "__main__":
    sweep()
    if not CORRECTED:  # corrected evaluations already write paired.csv and token_risk.csv
        estimates()
    with ProcessPoolExecutor(max_workers=5) as pool:
        samples = list(pool.map(hotpot, SETTINGS))
    samples.append(np.mean(samples, axis=0))
    idx = np.random.default_rng(BOOT_SEED).integers(0, 20000, size=(BOOT_REPS, 20000))
    results = []
    for name, a in zip([f"{p}/{pr}" for p, pr in SETTINGS] + ["Mean"], samples):
        mu, lo, hi = _boot_ci(a, idx)
        print(name, mu, lo, hi)
        results.append(dict(setting=name, draws=len(a), B=mu, lower=lo, upper=hi))
    _write_csv(OUT / "hotpot_followup.csv", results)
