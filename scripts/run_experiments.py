"""Run read-only CPU experiments into a new, separately named output tree."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import platform
import _env
import numpy as np
import scipy
from src.scoring import TASKS
from src.cache import check_manifest, manifest, path_for, pin
from suites import SUITES, run


def encode(v):
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, Path):
        return str(v.resolve())
    raise TypeError(str(type(v)))


def save(path, obj):
    pin(path, json.dumps(obj, ensure_ascii=False, allow_nan=False, default=encode, sort_keys=True))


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
                    (suite == "transfer" and task != "FinQA") or
                    (suite == "batch" and task not in ("FinQA", "AGNews")) or
                    (suite == "m3" and task not in ("FinQA", "SST-2"))):
                continue
            pairs = {"backbone": cfg.pairs, "frontier": cfg.pairs,
                     "m3": ["M3"], "prompt": ["P1", "P2"]}.get(suite, ["Primary"])
            for pair in pairs:
                if suite == "prompt":
                    folder = getattr(cfg, pair.lower())
                    exists = folder and path_for(folder, task, "Primary", pair).exists()
                else:
                    name = "Middle" if pair == "M3" else pair
                    exists = path_for(cfg.data_dir, task, name).exists()
                if not exists:
                    if pair == "Primary" or "all" not in cfg.suites:
                        raise FileNotFoundError(f"{task}/{pair} missing")
                    print("TBD", suite, task, pair, flush=True)
                    continue
                yield cfg, suite, task, pair


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--suites", nargs="+", choices=(*SUITES, "all"), default=["main"])
    ap.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    ap.add_argument("--pairs", nargs="+", choices=("Primary", "SwapS1", "SwapS2"),
                    default=["Primary", "SwapS1", "SwapS2"])
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--boot-crc", type=int, default=200)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    for name in ("l0", "external", "p1", "p2"):
        ap.add_argument("--"+name, type=Path)
    args = ap.parse_args()
    if min(args.draws, args.boot_crc, args.workers) < 1:
        ap.error("Positive counts required")
    if set(args.suites) != {"synthetic"} and not args.data_dir:
        ap.error("Need --data-dir for real tasks")
    inputs = {}
    for key in ("data_dir", "p1", "p2", "l0", "external"):
        p = getattr(args, key)
        if p:
            if args.out.resolve().is_relative_to(p.resolve()):
                ap.error("Write results outside the data directory")
            if key in ("data_dir", "p1", "p2"):
                check_manifest(p)
            inputs[key] = manifest(p)
    tasks = list(jobs(args))
    from src.cache import sha
    code = {p.name: sha(p) for d in ("scripts", "src")
            for p in (Path(__file__).resolve().parents[1]/d).glob("*.py")}
    save(args.out/"settings.json", dict(vars(args), inputs=inputs, python=platform.python_version(),
        numpy=np.__version__, scipy=scipy.__version__, code=code))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = {}
        for job in tasks:
            path = args.out/"runs"/("__".join(job[1:])+".json")
            if not path.exists():
                pending[pool.submit(run, job)] = path
        for f in as_completed(pending):
            path = pending[f]
            save(path, f.result())
            print("Saved", path.name, flush=True)


if __name__ == "__main__":
    main()
