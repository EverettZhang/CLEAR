"""Rebuild L1 cache JSONL files offline from *.parts.jsonl using updated src.scoring."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path.cwd()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.scoring import SAMPLES, TASKS, l1_record
from tools.cache import l1_path, read, resume, save, write

MODELS = {"qwen": "Qwen/Qwen3.5-4B", "qwen27": "Qwen/Qwen3.5-27B",
          "terra": "gpt-6.1-terra", "swap": "deepseek-v4.1-flash"}


def rescore_file(root, task, role, model_name, prompt_var):
    stage = 1 if role == "qwen" else 2
    path = l1_path(root, task, role, model_name, prompt_var)
    journal = path.with_suffix(".parts.jsonl")
    if not journal.exists():
        return None
    rows = read(root / "data/l0_datasets" / f"{task}.jsonl")
    parts = {}
    for p in resume(journal):
        parts[(p["id"], p["part"])] = p["response"]
    count = 1 + SAMPLES
    out_rows = []
    stats = dict(total=len(rows), ok=0, missing=0, main_trunc=0, parse_failed=0,
                 sample_fail=0, E=0, A=0, B=0)
    for r in rows:
        uid = r["id"]
        if not all((uid, k) in parts for k in range(count)):
            stats["missing"] += 1
            continue
        raw_parts = [parts[(uid, k)] for k in range(count)]
        rec = l1_record(task, r, stage, raw_parts[0], raw_parts[1:], allow_malformed=True)
        rec["serial"] = False
        out_rows.append(rec)
        stats["ok"] += 1
        stats["main_trunc"] += int(rec.get("main_trunc", False))
        stats["parse_failed"] += int(rec.get("parse_failed", False))
        stats["sample_fail"] += int(rec.get("sample_fail", 0))
        stats["E"] += rec["E"]
        stats["A"] += rec["A"]
        stats["B"] += rec["B"]
    write(path, out_rows)
    n = max(1, stats["ok"])
    stats.update(acc=round(1 - stats["E"] / n, 4),
                 rate_A=round(stats["A"] / n, 4),
                 rate_B=round(stats["B"] / n, 4))
    save(path.with_suffix(".stats.json"), json.dumps(stats, indent=2) + "\n")
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--roles", nargs="+", choices=list(MODELS), default=["qwen", "qwen27"])
    ap.add_argument("--prompts", nargs="+", choices=["P0", "P1", "P2"], default=["P0", "P1", "P2"])
    ap.add_argument("--tasks", nargs="+", choices=list(TASKS), default=list(TASKS))
    args = ap.parse_args()
    for role in args.roles:
        for pv in args.prompts:
            for task in args.tasks:
                s = rescore_file(args.root, task, role, MODELS[role], pv)
                if s is not None:
                    print(f"{role:6s} {pv} {task:12s} ok={s['ok']:4d}/{s['total']:4d} miss={s['missing']:3d} "
                          f"acc={s['acc']:.3f} A={s['rate_A']:.3f} B={s['rate_B']:.3f} "
                          f"m_pf={s['parse_failed']:3d} s_fail={s['sample_fail']:3d}")


if __name__ == "__main__":
    main()
