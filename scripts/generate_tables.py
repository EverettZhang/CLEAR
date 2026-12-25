"""Validate/fingerprint the L2 snapshot, or export an existing CPU run."""
import argparse
from pathlib import Path
import _env
from src.cache import (PAIRS, TASKS, check, check_manifest, manifest, path_for, pin, read)
from src.baselines import power
from report import Report, csv_string


def validate(folder, require, full):
    count = 0
    identities = {}
    for task in TASKS:
        for pair in PAIRS:
            for variant in ("P0", "P1", "P2"):
                p = path_for(folder, task, pair, variant)
                if not p.is_file():
                    continue
                rows = read(p)
                check(task, rows)
                ids = [(r["id"], r["y_true"], r["mask_A"], r["mask_B"]) for r in rows]
                if identities.setdefault(task, ids) != ids:
                    raise ValueError(f"Unaligned IDs, masks or gold: {p}")
                count += 1
                print("Checked", p.name, len(rows))
    if not count:
        raise FileNotFoundError("No recognized L2 JSONL under "+str(folder))
    if full:
        for task in TASKS:
            primary = read(path_for(folder, task))
            for pair, same in (("SwapS1", "2"), ("SwapS2", "1"), ("Middle", "1")):
                if pair == "Middle" and task not in ("FinQA", "SST-2"):
                    continue
                other = read(path_for(folder, task, pair))
                fields = [k+same for k in ("pred_", "score_", "tok_in_", "tok_out_", "E", "A", "B")]
                if any(a[k] != b[k] for a, b in zip(primary, other, strict=True) for k in fields):
                    raise ValueError(f"{task}/{pair} does not reuse the untouched route")
    if require or full:
        variants = [v for v in ("P0", "P1", "P2")
                    if all(path_for(folder, t, "Primary", v).exists() for t in TASKS)]
        if not variants:
            raise ValueError("Need a complete five-task Primary snapshot for one prompt")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path)
    ap.add_argument("--require-data", action="store_true")
    ap.add_argument("--require-full", action="store_true", help="All 17 P0 files and reused routes")
    ap.add_argument("--latency", type=Path, help="Measured per-method latency arrays in ms")
    ap.add_argument("--emit-manifest", type=Path)
    ap.add_argument("--runs", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--human", type=Path)
    ap.add_argument("--power", action="store_true")
    ap.add_argument("--bootstrap", type=int, default=10_000)
    args = ap.parse_args()
    if args.power:
        print(csv_string([dict(Task=t, **power(N, n)) for t, (N, n) in TASKS.items()]))
    if args.data_dir:
        validate(args.data_dir, args.require_data, args.require_full)
        if args.emit_manifest:
            pin(args.emit_manifest, manifest(args.data_dir))
            check_manifest(args.data_dir, args.emit_manifest)
        elif (args.data_dir/"SHA256SUMS").exists():
            check_manifest(args.data_dir)
    elif args.emit_manifest or args.require_data or args.require_full:
        ap.error("--data-dir required")
    if args.runs:
        if args.bootstrap < 1:
            ap.error("Positive bootstrap count required")
        report = Report(args.runs, args.bootstrap)
        if report.data:
            data = args.data_dir or Path(report.data)
            if manifest(data) != report.settings["inputs"]["data_dir"]:
                raise ValueError("Different frozen data from the original run")
            report.data = data
        report.export(args.out or args.runs/"results", args.human, args.latency)
    elif not args.data_dir and not args.power:
        ap.error("Supply --data-dir, --runs or --power")


if __name__ == "__main__":
    main()
