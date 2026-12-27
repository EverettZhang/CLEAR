"""Decode one model at a time, then combine predictions for offline audits."""
import argparse
import json
from pathlib import Path

import _env
import numpy as np
from src.core import membership, route
from src.scoring import CLASSES, JOINT_TASKS, SAMPLES, TASKS, extract, l1_record
from tools.cache import PAIRS, append, assemble, batch, dumps, index, l1_path, path_for, read, resume, save, write
from tools.prompts import prompt

MODELS = {"qwen": "Qwen/Qwen3.5-4B", "qwen27": "Qwen/Qwen3.5-27B",
          "terra": "gpt-6.1-terra", "swap": "deepseek-v4.1-flash"}


def cache_path(args, task, role):
    return l1_path(args.root, task, role, getattr(args, role), args.prompt)


def engine(args):
    model = getattr(args, args.role)
    if args.backend == "vllm":
        from tools.vllm_infer import VLLM
        return VLLM(model, args.tp, args.context)
    from tools.api import API
    provider = args.provider or ("deepseek" if args.role == "swap" else "openai")
    effort = args.effort
    if effort is None:
        effort = {"terra": "xhigh", "swap": "high"}.get(args.role)
    return API(model, provider, None if effort == "off" else effort,
               args.workers, args.max_tokens)


def validate_complete_records(task, data, path):
    """Reject incomplete or internally inconsistent QA cache rows before freeze."""
    if task in CLASSES:
        return
    for uid, record in data.items():
        if record.get("parse_failed"):
            if record.get("pred") != "" or record.get("E") != 1 or record.get("score") != 0.0:
                raise ValueError(f"{path}: malformed parse_failed record for id {uid}")
            continue
        try:
            extracted = extract(task, record.get("raw_output", ""))
        except ValueError as exc:
            raise ValueError(f"{path}: invalid answer tag/prediction for id {uid}") from exc
        if extracted != record.get("pred"):
            raise ValueError(f"{path}: invalid answer tag/prediction for id {uid}")


def validate_cache_alignment(cache_rows, rows, path):
    """Reject duplicate, missing, extra, or reference-mismatched cache rows."""
    data = index(cache_rows)
    if len(data) != len(cache_rows):
        raise ValueError(f"{path}: duplicate cache IDs")
    expected = {row["id"]: row for row in rows}
    if set(data) != set(expected):
        missing = sorted(set(expected)-set(data))[:3]
        extra = sorted(set(data)-set(expected))[:3]
        raise ValueError(f"{path}: cache ID mismatch, missing={missing}, extra={extra}")
    for uid, row in expected.items():
        if data[uid].get("y_true") != row["y_true"]:
            raise ValueError(f"{path}: reference mismatch for id {uid}")
    return data


def infer(args, task, rows, model=None, wanted=None):
    """Decode only missing responses. Reuse the loaded model across tasks."""
    stage = 1 if args.role == "qwen" else 2
    path = cache_path(args, task, args.role)
    journal = path.with_suffix(".parts.jsonl")
    done = index(resume(path))
    ids = range(len(rows)) if wanted is None else np.flatnonzero(wanted)
    todo = [int(i) for i in ids if rows[i]["id"] not in done]
    cached = len(ids) - len(todo)
    print(task, args.role, "cached", cached, "/", len(ids), flush=True)
    if not todo:
        return model, done

    examples = read(args.root/"data/l0_datasets"/f"{task}.examples.jsonl")
    parts = {(p["id"], p["part"]): p["response"] for p in resume(journal)
             if p["id"] not in done}
    count = 1 + SAMPLES
    serial = args.batch_size == 1 and args.backend == "api" and args.workers == 1
    with path.open("a", encoding="utf-8") as output, journal.open("a", encoding="utf-8") as log:
        for start in range(0, len(todo), args.batch_size):
            group = todo[start:start+args.batch_size]
            requests = []
            for i in group:
                uid = rows[i]["id"]
                msg = prompt(rows[i], task, stage, args.prompt, examples)
                requests.extend((uid, k, msg, 2026+count*i+k) for k in range(count)
                                if (uid, k) not in parts)
            if requests:
                model = model or engine(args)
                for uid, part, response in model.generate(task, requests):
                    append(log, dict(id=uid, part=part, response=response))
                    parts[uid, part] = response
            for i in group:
                uid = rows[i]["id"]
                main, *samples = [parts.pop((uid, k)) for k in range(count)]
                record = l1_record(task, rows[i], stage, main, samples)
                record["serial"] = serial
                append(output, record)
                done[uid] = record
            print(task, args.role, cached+start+len(group), "/", len(ids), flush=True)
    return model, done


def lazy(args, task, rows):
    S = np.random.default_rng(2026).permutation(len(rows))[:TASKS[task][1]]
    audit = membership(len(rows), S)
    early = index(read(cache_path(args, task, "qwen")))
    stages = [early]
    grid = args.route not in ("CLEAR-Phased", "CLEAR-CB", "CLEAR-Q")
    if grid and not args.drop_middle:
        stages.append(index(read(cache_path(args, task, "qwen27"))))

    def decide(late):
        # Unvisited rows need placeholders only until the route requests them.
        x = batch(task, assemble(task, rows, *stages, early | late))
        return x, route(x, S, args.route)

    # Grid search needs audited answers first. Phased methods start with early scores.
    model, observed = infer(args, task, rows, wanted=audit) if grid else (None, {})
    _, plan = decide(observed)
    _, observed = infer(args, task, rows, model, plan.called)
    x, d = decide(observed)
    if any(rows[i]["id"] not in observed for i in np.flatnonzero(d.called)):
        raise RuntimeError("Missing a requested late answer")

    depth = 2 if args.drop_middle else 3
    path = (args.out or args.root/"results")/f"{task}__{args.role}__M{depth}__{args.prompt}__{args.route}.jsonl"
    write(path, [dict(id=r["id"], audited=bool(audit[i]), called=bool(d.called[i]),
                      action=depth if a == x.M else int(a), answer=x.pred[i, a-1] if a else None)
                 for i, (r, a) in enumerate(zip(rows, d.action))])
    print(path, "late calls", d.called.sum(), "saved", (d.action > 0).mean())


def freeze(args):
    folder = args.out or args.root/"data/cascades"
    meta_path = folder/"pricing_and_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {
        "sampling": {}, "serial_ms": {}, "models": {}}
    if args.prices:
        meta["prices_per_million"] = json.loads(args.prices.read_text(encoding="utf-8"))
    roles = dict.fromkeys(role for pair in args.pairs for role in PAIRS[pair])
    for task in args.tasks:
        rows = read(args.root/"data/l0_datasets"/f"{task}.jsonl")
        stages = {}
        for role in roles:
            path = cache_path(args, task, role)
            data = validate_cache_alignment(read(path), rows, path)
            if len(data) != len(rows):
                raise ValueError(f"{path}: {len(data)}/{len(rows)} rows. Resume {role} first.")
            validate_complete_records(task, data, path)
            stages[role] = data
            if args.prompt == "P0":
                key = task+"/"+role
                meta["models"][key] = getattr(args, role)
                meta["sampling"][key] = [[data[r["id"]][k] for k in
                    ("sampling_in", "sampling_out")] for r in rows]
                meta["serial_ms"][key] = [v["latency_ms"] for v in data.values() if v.get("serial")]
        for pair in args.pairs:
            path = path_for(folder, task, pair, args.prompt)
            write(path, assemble(task, rows, *(stages[role] for role in PAIRS[pair])))
            print(path, len(rows))
    save(meta_path, dumps(meta))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=[*MODELS, "freeze"])
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    p.add_argument("--prompt", choices=["P0", "P1", "P2"], default="P0")
    for role, default in MODELS.items():
        p.add_argument("--"+role, default=default)
    p.add_argument("--backend", choices=["api", "vllm"])
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--limit", type=int, help="First K examples per task for inference")
    p.add_argument("--route", choices=["CLEAR", "CLEAR-1", "CLEAR+Joint", "Tight",
                                       "CLEAR-Phased", "CLEAR-CB", "CLEAR-Q"],
                   help="Run a single lazy audit after caching qwen")
    p.add_argument("--drop-middle", action="store_true", help="Two-stage lazy ablation")
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--context", type=int, help="vLLM max_model_len")
    p.add_argument("--provider", choices=["openai", "deepseek"])
    p.add_argument("--effort", help="API reasoning effort or off")
    p.add_argument("--max-tokens", type=int, default=16384)
    p.add_argument("--workers", type=int, default=8, help="Concurrent API requests")
    p.add_argument("--pairs", nargs="+", choices=PAIRS, default=["Primary"])
    p.add_argument("--prices", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.role == "freeze":
        return freeze(args)
    if not args.backend:
        args.backend = "vllm" if args.role in ("qwen", "qwen27") else "api"
    if args.route:
        if len(args.tasks) != 1 or args.role not in ("terra", "swap") or args.limit:
            p.error("--route needs one task, terra or swap, and no --limit")
        if args.route in ("Tight", "CLEAR+Joint") and args.tasks[0] not in JOINT_TASKS:
            p.error("Joint and Tight need financial QA or classification")
    model = None
    for task in args.tasks:
        rows = read(args.root/"data/l0_datasets"/f"{task}.jsonl")[:args.limit]
        if args.route:
            return lazy(args, task, rows)
        model, _ = infer(args, task, rows, model)


if __name__ == "__main__":
    main()
