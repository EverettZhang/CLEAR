"""Collect response journals for one route. Use run.py rebuild for reviewed scores."""
import argparse
from pathlib import Path

import _env  # noqa: F401
from src.scoring import SAMPLES, TASKS, l1_record
from tools.cache import append, index, l1_path, read, resume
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


def infer(args, task, rows, model=None):
    """Decode only missing responses. Reuse the loaded model across tasks."""
    stage = 1 if args.role == "qwen" else 2
    path = cache_path(args, task, args.role)
    journal = path.with_suffix(".parts.jsonl")
    done = index(resume(path))
    ids = range(len(rows))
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
                record = l1_record(task, rows[i], stage, main, samples, allow_malformed=True)
                record["serial"] = serial
                append(output, record)
                done[uid] = record
            print(task, args.role, cached+start+len(group), "/", len(ids), flush=True)
    return model, done


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=list(MODELS))
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    p.add_argument("--prompt", choices=["P0", "P1", "P2"], default="P0")
    for role, default in MODELS.items():
        p.add_argument("--"+role, default=default)
    p.add_argument("--backend", choices=["api", "vllm"])
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--limit", type=int, help="First K examples per task for inference")
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--context", type=int, help="vLLM max_model_len")
    p.add_argument("--provider", choices=["openai", "deepseek"])
    p.add_argument("--effort", help="API reasoning effort or off")
    p.add_argument("--max-tokens", type=int, default=16384)
    p.add_argument("--workers", type=int, default=8, help="Concurrent API requests")
    args = p.parse_args()
    if not args.backend:
        args.backend = "vllm" if args.role in ("qwen", "qwen27") else "api"
    model = None
    for task in args.tasks:
        rows = read(args.root/"data/l0_datasets"/f"{task}.jsonl")[:args.limit]
        model, _ = infer(args, task, rows, model)


if __name__ == "__main__":
    main()
