"""Replay cached predictions. Rerun the command to continue an interrupted suite."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import _env
from src.scoring import FIN, TASKS
from tools.cache import PAIRS, path_for, save
from suites import SUITES, run


def encode(value):
    if isinstance(value, Path):
        return str(value.resolve())
    return value.item()


def execute(job):
    cfg, suite, task, pair = job
    name = "__".join((suite, task, pair))
    cfg.work = cfg.out/"checkpoints"/name
    result = run(job)
    save(cfg.out/"runs"/(name+".json"), json.dumps(result, default=encode, allow_nan=False))
    print("Saved", name, flush=True)


def jobs(cfg):
    suites = list(SUITES) if "all" in cfg.suites else cfg.suites
    for suite in dict.fromkeys(suites):
        if suite == "synthetic":
            yield cfg, suite, "Synthetic", "Primary"
            continue
        if suite == "baseline" and "main" in suites:
            continue
        for task in cfg.tasks:
            if ((suite == "compute" and task != "AGNews") or
                    (suite == "finance" and task not in FIN) or
                    (suite == "transfer" and task != "FinQA") or
                    (suite == "batch" and task not in ("FinQA", "AGNews"))):
                continue
            pairs = {"backbone": cfg.pairs, "frontier": cfg.pairs,
                     "prompt": ["P1", "P2"]}.get(suite, ["Primary"])
            for pair in pairs:
                if suite == "prompt":
                    folder = getattr(cfg, pair.lower()) or cfg.data_dir
                    exists = folder and path_for(folder, task, "Primary", pair).exists()
                else:
                    exists = path_for(cfg.data_dir, task, pair).exists()
                if suite == "transfer":
                    exists = exists and path_for(cfg.data_dir, "FinanceBench").exists()
                    if not exists and "all" in cfg.suites:
                        print("Skipping transfer: needs FinQA and FinanceBench")
                        continue
                if not exists:
                    if pair == "Primary" or "all" not in cfg.suites:
                        raise FileNotFoundError(f"{task}/{pair} missing")
                    print("TBD", suite, task, pair, flush=True)
                    continue
                yield cfg, suite, task, pair


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=Path("data/cascades"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--suites", nargs="+", choices=(*SUITES, "all"), default=["main"])
    ap.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    ap.add_argument("--pairs", nargs="+", choices=PAIRS, default=list(PAIRS))
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--boot-crc", type=int, default=200)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--numeric-gold", type=Path, help="Reference-only FinanceBench scalar overrides for finance")
    for name in ("l0", "external", "p1", "p2"):
        ap.add_argument("--"+name, type=Path)
    args = ap.parse_args()
    if min(args.draws, args.boot_crc, args.workers) < 1:
        ap.error("Positive counts required")
    if not args.l0 and (args.data_dir.parent/"l0_datasets").is_dir():
        args.l0 = args.data_dir.parent/"l0_datasets"
    tasks = list(jobs(args))
    save(args.out/"settings.json", json.dumps(vars(args), default=encode, indent=2))
    if args.workers == 1:
        for task in tasks:
            execute(task)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(execute, tasks))


if __name__ == "__main__":
    main()
