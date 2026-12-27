"""Non-destructive, retry-capable full-cache collector for API roles (terra / swap).

Preserves exact prompts, response_format, temperature, reasoning_effort, max_tokens,
and l1_record semantics from tools/api.py and scripts/build_cache.py.
Adds:
  - Bounded exponential backoff ONLY on transient errors (429, 5xx, timeout, conn).
  - Safe error reporting (status code + exception class, never keys/headers).
  - Failure isolation to *.failures.jsonl while keeping every returned response in
    *.parts.jsonl and every protocol-valid assembled row in *.jsonl.
  - Per-batch throughput, cache-hit rate, and ETA logging.
"""
import argparse
import os
import random
import sys
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

ROOT = Path.cwd()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    OpenAI,
    RateLimitError,
)

from src.scoring import CLASSES, SAMPLES, TASKS, l1_record, schema
from tools.cache import append, index, l1_path, read, resume
from tools.prompts import prompt

MODELS = {"terra": "gpt-6.1-terra", "swap": "deepseek-v4.1-pro"}
TRANSIENT_STATUS = {408, 409, 429, 500, 502, 503, 504}


class SafeAPI:
    def __init__(self, model, provider, effort, workers, max_tokens, retries=4, service_tier=None):
        prefix = provider.upper()
        self.client = OpenAI(
            api_key=os.environ[prefix + "_API_KEY"].strip(),
            base_url=os.getenv(
                prefix + "_BASE_URL",
                "https://api.deepseek.com" if provider == "deepseek" else None,
            ),
            max_retries=0,
            timeout=600,
        )
        self.model = model
        self.provider = provider
        self.effort = effort
        self.workers = workers
        self.max_tokens = max_tokens
        self.retries = retries
        self.service_tier = service_tier
        self.stop_file = None

    def call(self, task, messages, sample):
        kw = dict(model=self.model, messages=messages, temperature=0.7 if sample else 0.0)
        if self.provider == "deepseek":
            kw.update(
                max_tokens=self.max_tokens,
                extra_body={"thinking": {"type": "enabled" if self.effort else "disabled"}},
            )
            if self.service_tier:
                kw["service_tier"] = self.service_tier
        else:
            kw["max_completion_tokens"] = self.max_tokens
            if self.effort:
                kw["reasoning_effort"] = self.effort
            if self.service_tier:
                kw["service_tier"] = self.service_tier
        if task in CLASSES:
            fmt = {
                "type": "json_schema",
                "json_schema": {"name": "label", "strict": True, "schema": schema(task)},
            }
            if self.provider == "deepseek":
                fmt = {"type": "json_object"}
            kw["response_format"] = fmt

        last_err = None
        for attempt in range(self.retries + 1):
            if self.stop_file and self.stop_file.exists():
                raise InterruptedError("quota stop")
            try:
                start = time.perf_counter()
                res = self.client.chat.completions.create(**kw)
                ms = (time.perf_counter() - start) * 1000
                choice = res.choices[0]
                usage = getattr(res, "usage", None)
                details = getattr(usage, "prompt_tokens_details", None) if usage else None
                cdetails = getattr(usage, "completion_tokens_details", None) if usage else None
                return dict(
                    texts=[choice.message.content or ""],
                    finish_reason=choice.finish_reason,
                    latency_ms=ms,
                    tok_in=getattr(usage, "prompt_tokens", 0) if usage else 0,
                    tok_out=getattr(usage, "completion_tokens", 0) if usage else 0,
                    cached_in=getattr(details, "cached_tokens", None),
                    cache_write=getattr(details, "cache_write_tokens", None),
                    reasoning_tokens=getattr(cdetails, "reasoning_tokens", None),
                    model=getattr(res, "model", self.model),
                    requested_effort=self.effort,
                )
            except (RateLimitError, APIConnectionError, APITimeoutError) as exc:
                last_err = exc
            except APIStatusError as exc:
                last_err = exc
                if exc.status_code == 402 and self.stop_file:
                    self.stop_file.touch()
                    print(f"  [api_err] {task} status=402, draining active calls", flush=True)
                if exc.status_code not in TRANSIENT_STATUS:
                    raise
            if attempt < self.retries:
                delay = min(30.0, (2 ** attempt) * 1.0) + random.uniform(0, 0.5)
                time.sleep(delay)
        raise last_err

    def generate(self, task, requests):
        # Warm prefix with primary request before fanning out T=0.7 samples.
        waiting = {}
        if (self.model.startswith("gpt-6") or self.provider == "deepseek") and self.workers > 1:
            waiting = {uid: [] for uid, part, _, _ in requests if part == 0}
        pending = {}
        ready = deque()
        errors = []
        cached = measured = 0
        with ThreadPoolExecutor(self.workers) as pool:
            def enqueue(uid, part, msg):
                if self.stop_file and part:
                    ready.appendleft((uid, part, msg))
                else:
                    ready.append((uid, part, msg))

            for uid, part, msg, _ in requests:
                if part and uid in waiting:
                    waiting[uid].append((part, msg))
                else:
                    enqueue(uid, part, msg)

            while pending or ready:
                if self.stop_file and self.stop_file.exists():
                    ready.clear()
                while ready and len(pending) < self.workers:
                    uid, part, msg = ready.popleft()
                    pending[pool.submit(self.call, task, msg, part > 0)] = (uid, part)
                if not pending:
                    break
                completed, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in completed:
                    uid, part = pending.pop(future)
                    error = future.exception()
                    if error is not None:
                        status = getattr(error, "status_code", None)
                        errors.append((uid, part, type(error).__name__, status, str(error)[:160]))
                        # Drop queued children for failed primary only if we want,
                        # or still run them so progress isn't lost on one transient miss.
                        if part == 0:
                            for k, msg in waiting.pop(uid, ()):
                                enqueue(uid, k, msg)
                        continue
                    result = future.result()
                    if result["cached_in"] is not None:
                        cached += result["cached_in"]
                        measured += result["tok_in"]
                    yield uid, part, result
                    if part == 0:
                        for k, msg in waiting.pop(uid, ()):
                            enqueue(uid, k, msg)
        if measured:
            print(f"  [cache] {task} cached_in={cached}/{measured} ({cached/measured:.1%})", flush=True)
        return errors


def collect_task(args, task, rows, model, allowed_ids=None):
    stage = 2
    model_name = getattr(args, args.role)
    path = l1_path(args.root, task, args.role, model_name, args.prompt)
    journal = path.with_suffix(".parts.jsonl")
    fail_path = path.with_suffix(".failures.jsonl")

    done = index(resume(path))
    prev_fails = {} if args.retry_failed else index(resume(fail_path))
    skip_ids = set(done) | set(prev_fails)
    todo = [
        i for i in range(len(rows))
        if rows[i]["id"] not in skip_ids and (allowed_ids is None or rows[i]["id"] in allowed_ids)
    ]
    target_n = len(rows) if allowed_ids is None else sum(1 for r in rows if r["id"] in allowed_ids)
    print(
        f"[{task} {args.role} {model_name} {args.prompt}] total={len(rows)} target={target_n} "
        f"cached_ok={len(done)} prev_fail={len(prev_fails)} todo={len(todo)}",
        flush=True,
    )
    if not todo:
        return model, len(done), len(prev_fails)

    examples = read(args.root / "data/l0_datasets" / f"{task}.examples.jsonl")
    parts = {
        (p["id"], p["part"]): p["response"]
        for p in resume(journal)
        if p["id"] not in done
    }
    count = 1 + SAMPLES
    t_task = time.perf_counter()
    total_tok_in = total_tok_out = total_cached = 0

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as output, \
         journal.open("a", encoding="utf-8") as log, \
         fail_path.open("a", encoding="utf-8") as flog:
        def ready_groups():
            size = len(todo) if model.stop_file else args.batch_size
            for start in range(0, len(todo), size):
                yield from run_group(todo[start:start + size])

        def run_group(group):
            nonlocal total_tok_in, total_tok_out, total_cached
            remaining = {rows[i]["id"]: i for i in group}
            requests = []
            for i in group:
                uid = rows[i]["id"]
                if model.stop_file and all((uid, k) in parts for k in range(count)):
                    yield [remaining.pop(uid)], {}
                    continue
                msg = prompt(rows[i], task, stage, args.prompt, examples)
                requests.extend(
                    (uid, k, msg, 2026 + count * i + k)
                    for k in range(count)
                    if (uid, k) not in parts
                )
            req_errors = {}
            if requests:
                gen = model.generate(task, requests)
                try:
                    while True:
                        uid, part, response = next(gen)
                        append(log, dict(id=uid, part=part, response=response))
                        parts[uid, part] = response
                        total_tok_in += response.get("tok_in") or 0
                        total_tok_out += response.get("tok_out") or 0
                        total_cached += response.get("cached_in") or 0
                        if model.stop_file and all((uid, k) in parts for k in range(count)):
                            yield [remaining.pop(uid)], {}
                except StopIteration as stop:
                    for uid, part, ename, status, msg in stop.value or []:
                        req_errors.setdefault(uid, []).append(
                            f"part{part}:api_error:{ename}(status={status}):{msg}"
                        )
                        print(
                            f"  [api_err] {task} {uid} part={part} {ename} status={status}",
                            flush=True,
                        )
            if remaining and not (model.stop_file and model.stop_file.exists()):
                yield list(remaining.values()), req_errors

        processed = 0
        for group, req_errors in ready_groups():
            for i in group:
                uid = rows[i]["id"]
                missing = [k for k in range(count) if (uid, k) not in parts]
                if missing:
                    append(
                        flog,
                        dict(
                            id=uid,
                            task=task,
                            role=args.role,
                            model=model_name,
                            prompt=args.prompt,
                            row_index=i,
                            reasons=req_errors.get(uid, []) + [f"missing_parts:{missing}"],
                        ),
                    )
                    prev_fails[uid] = True
                    continue
                raw_parts = [parts.pop((uid, k)) for k in range(count)]
                main, *samples = raw_parts
                reasons = []
                record = None
                if args.allow_malformed:
                    record = l1_record(task, rows[i], stage, main, samples, allow_malformed=True)
                    if record.get("parse_failed") or record.get("sample_fail"):
                        reasons.append(f"parse_failed={record.get('parse_failed')},sample_fail={record.get('sample_fail')}")
                else:
                    for k, rp in enumerate(raw_parts):
                        if rp.get("finish_reason") not in (None, "stop"):
                            reasons.append(f"part{k}:finish={rp.get('finish_reason')}({rp.get('tok_out')})")
                    if not reasons:
                        try:
                            record = l1_record(task, rows[i], stage, main, samples)
                        except Exception as exc:
                            reasons.append(f"parse_error:{type(exc).__name__}:{exc}")
                if record is not None:
                    record["serial"] = args.batch_size == 1 and args.workers == 1
                    append(output, record)
                    done[uid] = record
                    if reasons:
                        append(
                            flog,
                            dict(
                                id=uid, task=task, role=args.role, model=model_name,
                                prompt=args.prompt, row_index=i, reasons=reasons,
                                finish_reasons=[rp.get("finish_reason") for rp in raw_parts],
                                tok_out=[rp.get("tok_out") for rp in raw_parts],
                            ),
                        )
                        prev_fails[uid] = True
                else:
                    append(
                        flog,
                        dict(
                            id=uid,
                            task=task,
                            role=args.role,
                            model=model_name,
                            prompt=args.prompt,
                            row_index=i,
                            reasons=reasons,
                            finish_reasons=[rp.get("finish_reason") for rp in raw_parts],
                            tok_out=[rp.get("tok_out") for rp in raw_parts],
                        ),
                    )
                    prev_fails[uid] = True

            elapsed = time.perf_counter() - t_task
            processed += len(group)
            rate = processed / max(elapsed, 1e-6)
            eta = (len(todo) - processed) / max(rate, 1e-6)
            print(
                f"[{task} {args.role} {args.prompt}] {len(done)} ok, {len(prev_fails)} fail "
                f"({processed}/{len(todo)} todo, {rate:.2f} item/s, ETA {eta:.0f}s, "
                f"tok_in={total_tok_in} cached={total_cached} tok_out={total_tok_out})",
                flush=True,
            )
    return model, len(done), len(prev_fails)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("role", choices=list(MODELS))
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    ap.add_argument("--prompt", choices=["P0", "P1", "P2"], default="P0")
    ap.add_argument("--terra", default=MODELS["terra"])
    ap.add_argument("--swap", default=MODELS["swap"])
    ap.add_argument("--provider", choices=["openai", "deepseek"])
    ap.add_argument("--effort")
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--retries", type=int, default=4)
    ap.add_argument("--service-tier", help="Optional OpenAI service_tier (e.g. fast)")
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--allow-malformed", action="store_true", default=True)
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--ids-file", type=Path, help="Optional JSON dict {task: [ids]} or list of IDs")
    ap.add_argument("--rolling", type=Path, metavar="STOP_FILE",
                    help="Continuously refill workers and share a quota stop file across shards")
    args = ap.parse_args()
    if args.strict:
        args.allow_malformed = False

    ids_filter = None
    if args.ids_file:
        import json
        ids_filter = json.loads(args.ids_file.read_text(encoding="utf-8"))

    provider = args.provider or ("deepseek" if args.role == "swap" else "openai")
    effort = args.effort
    if effort is None:
        effort = {"terra": "xhigh", "swap": "high"}.get(args.role)
    model_name = getattr(args, args.role)
    model = SafeAPI(model_name, provider, None if effort == "off" else effort,
                    args.workers, args.max_tokens, args.retries,
                    service_tier=args.service_tier)
    model.stop_file = args.rolling

    t0 = time.perf_counter()
    summary = []
    for task in args.tasks:
        if model.stop_file and model.stop_file.exists():
            break
        rows = read(args.root / "data/l0_datasets" / f"{task}.jsonl")[: args.limit]
        allowed = None
        if ids_filter is not None:
            allowed = set(ids_filter[task] if isinstance(ids_filter, dict) else ids_filter)
        model, n_ok, n_fail = collect_task(args, task, rows, model, allowed_ids=allowed)
        summary.append((task, n_ok, n_fail, len(rows)))
    print(f"=== SUMMARY ({args.role} {model_name} {args.prompt}, {time.perf_counter()-t0:.1f}s) ===", flush=True)
    for task, n_ok, n_fail, total in summary:
        print(f"  {task:12s} ok={n_ok}/{total} fail={n_fail}", flush=True)


if __name__ == "__main__":
    main()
