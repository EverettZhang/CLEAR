"""Non-destructive full-cache collector & truncation repair for vLLM roles.

Preserves exact prompts, sampling parameters, and seeds. Uses tools.prompts.max_tokens
and src.scoring.l1_record.
- Normal mode: collects missing items; with --allow-malformed, records truncated or
  unparseable responses deterministically (main: pred="", E=1, score=0; sample: 0
  agreement) instead of dropping rows or crashing.
- Repair mode (--repair-truncated): keeps all non-truncated responses in *.parts.jsonl,
  re-generates ONLY (id, part) entries whose finish_reason=="length" and
  tok_out < max_tokens(task), appends them to *.parts.jsonl, and rebuilds *.jsonl in
  canonical row order.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path.cwd()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from vllm import LLM, SamplingParams
from vllm.sampling_params import StructuredOutputsParams

from src.scoring import CLASSES, SAMPLES, TASKS, l1_record, schema
from tools.cache import append, dumps, index, l1_path, read, resume, save, write
from tools.prompts import max_tokens, prompt

MODELS = {
    "qwen": "Qwen/Qwen3.5-4B",
    "qwen27": "Qwen/Qwen3.5-27B",
}


class SafeVLLM:
    def __init__(self, model, tp, context, gpu_mem=0.90):
        self.llm = LLM(
            model=model,
            tensor_parallel_size=tp,
            max_model_len=context,
            seed=2026,
            enable_prefix_caching=True,
            generation_config="vllm",
            gpu_memory_utilization=gpu_mem,
        )
        self.tokenizer = self.llm.get_tokenizer()

    def generate(self, task, requests):
        extra = {}
        if task in CLASSES:
            extra = dict(structured_outputs=StructuredOutputsParams(json=schema(task)))
        prompts, params = [], []
        for _, part, messages, seed in requests:
            prompts.append(
                self.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            )
            params.append(
                SamplingParams(
                    temperature=0.7 if part else 0.0,
                    seed=seed,
                    max_tokens=max_tokens(task),
                    **extra,
                )
            )
        start = time.perf_counter()
        outputs = self.llm.generate(prompts, params, use_tqdm=False)
        ms = (time.perf_counter() - start) * 1000 / len(outputs)
        for (uid, part, _, _), result in zip(requests, outputs, strict=True):
            out = result.outputs[0]
            yield uid, part, dict(
                texts=[out.text],
                finish_reason=out.finish_reason,
                latency_ms=ms,
                tok_in=len(result.prompt_token_ids),
                tok_out=len(out.token_ids),
            )


def load_latest_parts(journal):
    parts = {}
    for p in resume(journal):
        parts[(p["id"], p["part"])] = p["response"]
    return parts


def rebuild_jsonl(task, rows, stage, parts, out_path, allow_malformed=True):
    count = 1 + SAMPLES
    records = []
    stats = dict(total=len(rows), ok=0, missing_parts=0, main_trunc=0, parse_failed=0,
                 sample_fail=0, E=0, A=0, B=0)
    for r in rows:
        uid = r["id"]
        if not all((uid, k) in parts for k in range(count)):
            stats["missing_parts"] += 1
            continue
        raw_parts = [parts[(uid, k)] for k in range(count)]
        rec = l1_record(task, r, stage, raw_parts[0], raw_parts[1:],
                        allow_malformed=allow_malformed)
        rec["serial"] = False
        records.append(rec)
        stats["ok"] += 1
        stats["main_trunc"] += int(rec.get("main_trunc", False))
        stats["parse_failed"] += int(rec.get("parse_failed", False))
        stats["sample_fail"] += int(rec.get("sample_fail", 0))
        stats["E"] += rec["E"]
        stats["A"] += rec["A"]
        stats["B"] += rec["B"]
    write(out_path, records)
    stats_path = out_path.with_suffix(".stats.json")
    n = max(1, stats["ok"])
    stats.update(
        acc=round(1 - stats["E"] / n, 4),
        rate_A=round(stats["A"] / n, 4),
        rate_B=round(stats["B"] / n, 4),
        max_tokens=max_tokens(task),
    )
    save(stats_path, json.dumps(stats, indent=2) + "\n")
    return stats


def collect_task(args, task, rows, model):
    stage = 1 if args.role == "qwen" else 2
    model_path = getattr(args, args.role)
    path = l1_path(args.root, task, args.role, model_path, args.prompt)
    journal = path.with_suffix(".parts.jsonl")
    fail_path = path.with_suffix(".failures.jsonl")
    count = 1 + SAMPLES
    limit_tok = max_tokens(task)

    path.parent.mkdir(parents=True, exist_ok=True)
    parts = load_latest_parts(journal)
    examples = read(args.root / "data/l0_datasets" / f"{task}.examples.jsonl")

    if args.repair_truncated:
        req_all = []
        for i, r in enumerate(rows):
            uid = r["id"]
            msg = None
            for k in range(count):
                rp = parts.get((uid, k))
                needs = rp is None or (
                    rp.get("finish_reason") == "length" and (rp.get("tok_out") or 0) < limit_tok
                )
                if needs:
                    if msg is None:
                        msg = prompt(r, task, stage, args.prompt, examples)
                    req_all.append((uid, k, msg, 2026 + count * i + k))
        print(
            f"[REPAIR {task} {args.role} {args.prompt}] max_tokens={limit_tok} "
            f"parts_to_gen={len(req_all)}/{len(rows)*count}",
            flush=True,
        )
        t_task = time.perf_counter()
        if req_all:
            if model is None:
                model = SafeVLLM(model_path, args.tp, args.context, args.gpu_mem)
            step = max(1, args.batch_size * count)
            with journal.open("a", encoding="utf-8") as log:
                for start in range(0, len(req_all), step):
                    chunk = req_all[start : start + step]
                    for uid, part, response in model.generate(task, chunk):
                        append(log, dict(id=uid, part=part, response=response))
                        parts[(uid, part)] = response
                    done_n = min(len(req_all), start + len(chunk))
                    elapsed = time.perf_counter() - t_task
                    rate = done_n / max(elapsed, 1e-6)
                    eta = (len(req_all) - done_n) / max(rate, 1e-6)
                    print(
                        f"[REPAIR {task} {args.role} {args.prompt}] "
                        f"{done_n}/{len(req_all)} parts ({rate:.2f} part/s, ETA {eta:.0f}s)",
                        flush=True,
                    )
        stats = rebuild_jsonl(task, rows, stage, parts, path, allow_malformed=True)
        print(f"[REPAIR DONE {task} {args.role} {args.prompt}] {stats}", flush=True)
        return model, stats["ok"], stats["parse_failed"]

    done = index(resume(path))
    prev_fails = {} if (args.retry_failed or args.allow_malformed) else index(resume(fail_path))
    skip_ids = set(done) | set(prev_fails)
    todo = [i for i in range(len(rows)) if rows[i]["id"] not in skip_ids]
    print(
        f"[{task} {args.role} {args.prompt}] total={len(rows)} cached_ok={len(done)} "
        f"prev_fail={len(prev_fails)} todo={len(todo)} max_tokens={limit_tok} "
        f"allow_malformed={args.allow_malformed}",
        flush=True,
    )
    if not todo:
        return model, len(done), len(prev_fails)

    t_task = time.perf_counter()
    with path.open("a", encoding="utf-8") as output, \
         journal.open("a", encoding="utf-8") as log, \
         fail_path.open("a", encoding="utf-8") as flog:
        for start in range(0, len(todo), args.batch_size):
            group = todo[start : start + args.batch_size]
            requests = []
            for i in group:
                uid = rows[i]["id"]
                msg = prompt(rows[i], task, stage, args.prompt, examples)
                requests.extend(
                    (uid, k, msg, 2026 + count * i + k)
                    for k in range(count)
                    if (uid, k) not in parts
                )
            if requests:
                if model is None:
                    model = SafeVLLM(model_path, args.tp, args.context, args.gpu_mem)
                for uid, part, response in model.generate(task, requests):
                    append(log, dict(id=uid, part=part, response=response))
                    parts[(uid, part)] = response

            for i in group:
                uid = rows[i]["id"]
                raw_parts = [parts[(uid, k)] for k in range(count)]
                main, *samples = raw_parts
                if args.allow_malformed:
                    record = l1_record(task, rows[i], stage, main, samples, allow_malformed=True)
                    record["serial"] = False
                    append(output, record)
                    done[uid] = record
                    if record.get("parse_failed") or record.get("sample_fail"):
                        append(
                            flog,
                            dict(
                                id=uid, task=task, role=args.role, prompt=args.prompt,
                                row_index=i, main_trunc=record.get("main_trunc"),
                                parse_failed=record.get("parse_failed"),
                                sample_fail=record.get("sample_fail"),
                                finish_reasons=[rp.get("finish_reason") for rp in raw_parts],
                                tok_out=[rp.get("tok_out") for rp in raw_parts],
                            ),
                        )
                        prev_fails[uid] = True
                else:
                    reasons = [
                        f"part{k}:length({rp.get('tok_out')})"
                        for k, rp in enumerate(raw_parts)
                        if rp.get("finish_reason") == "length"
                    ]
                    record = None
                    if not reasons:
                        try:
                            record = l1_record(task, rows[i], stage, main, samples)
                        except Exception as exc:
                            reasons.append(f"parse_error:{type(exc).__name__}:{exc}")
                    if record is not None:
                        record["serial"] = False
                        append(output, record)
                        done[uid] = record
                    else:
                        append(
                            flog,
                            dict(
                                id=uid, task=task, role=args.role, prompt=args.prompt,
                                row_index=i, reasons=reasons, tok_in=main.get("tok_in"),
                                tok_out=[rp.get("tok_out") for rp in raw_parts],
                                finish_reasons=[rp.get("finish_reason") for rp in raw_parts],
                            ),
                        )
                        prev_fails[uid] = True

            elapsed = time.perf_counter() - t_task
            processed = start + len(group)
            rate = processed / max(elapsed, 1e-6)
            eta = (len(todo) - processed) / max(rate, 1e-6)
            print(
                f"[{task} {args.role} {args.prompt}] {len(done)} ok, {len(prev_fails)} flagged "
                f"({processed}/{len(todo)} todo, {rate:.2f} item/s, ETA {eta:.0f}s)",
                flush=True,
            )
    if args.allow_malformed:
        # Rewrite cleanly in canonical row order with updated stats.
        stats = rebuild_jsonl(task, rows, stage, parts, path, allow_malformed=True)
        print(f"[STATS {task} {args.role} {args.prompt}] {stats}", flush=True)
    return model, len(done), len(prev_fails)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("role", choices=list(MODELS))
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    ap.add_argument("--prompt", choices=["P0", "P1", "P2"], default="P0")
    ap.add_argument("--qwen", default=MODELS["qwen"])
    ap.add_argument("--qwen27", default=MODELS["qwen27"])
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--context", type=int, default=8192)
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--allow-malformed", action="store_true", default=True)
    ap.add_argument("--strict", action="store_true", help="Disable --allow-malformed")
    ap.add_argument("--repair-truncated", action="store_true")
    args = ap.parse_args()
    if args.strict:
        args.allow_malformed = False

    model = None
    t0 = time.perf_counter()
    summary = []
    for task in args.tasks:
        rows = read(args.root / "data/l0_datasets" / f"{task}.jsonl")[: args.limit]
        model, n_ok, n_fail = collect_task(args, task, rows, model)
        summary.append((task, n_ok, n_fail, len(rows)))

    print(f"=== SUMMARY ({args.role} {args.prompt}, {time.perf_counter()-t0:.1f}s) ===", flush=True)
    for task, n_ok, n_fail, total in summary:
        print(f"  {task:12s} ok={n_ok}/{total} flagged={n_fail}", flush=True)

    # Optional in-job hook so a live Slurm job (23897) can repair P0 truncated parts
    # at the new max_tokens right after finishing P2 without releasing its 7g.80gb slot.
    flag = args.root / "logs" / f"repair_p0_after_p2_{args.role}.flag"
    if args.prompt == "P2" and not args.repair_truncated and flag.exists():
        print(f"=== POST-P2 HOOK TRIGGERED: {flag} ===", flush=True)
        flag.unlink()
        repair_args = argparse.Namespace(**vars(args))
        repair_args.prompt = "P0"
        repair_args.repair_truncated = True
        repair_args.allow_malformed = True
        for task in ("HotpotQA", "FinanceBench", "FinQA"):
            rows = read(repair_args.root / "data/l0_datasets" / f"{task}.jsonl")
            model, n_ok, n_fail = collect_task(repair_args, task, rows, model)
            print(f"  [POST-P2 REPAIR] {task:12s} ok={n_ok}/{len(rows)} parse_fail={n_fail}", flush=True)


if __name__ == "__main__":
    main()
