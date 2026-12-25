"""Two optional inference backends. CPU replay imports neither SDK."""
import asyncio
import os
import random
import re
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from .cache import dumps, read
from .scoring import CLASSES, CODES, FIN, schema, l1_record

LOCAL = ("qwen", "llama")
REMOTE = ("terra", "swap")
DEFAULTS = {"qwen": "Qwen3.5-4B", "llama": "Llama-8B", "terra": "gpt-6.1-terra",
            "swap": "deepseek-v4.1-pro"}
ENGINE = dict(dtype="bfloat16", gpu_memory_utilization=.92, enable_prefix_caching=True,
              enable_chunked_prefill=True, max_num_seqs=512, max_num_batched_tokens=65536,
              seed=2026, generation_config="vllm")


def prompt(row, task, stage, variant, examples):
    paraphrase = variant == "P1"
    if task in FIN:
        if stage == 1:
            instruction = ("Calculate from the excerpt. Return one Python arithmetic expression "
                           "in <prog>...</prog> and its value in <ans>...</ans>." if paraphrase else
                           "Given the excerpt, emit a single executable arithmetic expression "
                           "inside <prog>...</prog> and its numeric result in <ans>...</ans>.")
        else:
            instruction = ("Write the numerical calculation from the table, then put the result "
                           "in <ans>...</ans>." if paraphrase else
                           "Using the filing/table, show calculations with explicit numbers and "
                           "report the final value in <ans>...</ans>.")
        instruction += " Use the requested units. Include % for percentages."
    elif task in CLASSES:
        instruction = ("Select one class. Use only the specified JSON object." if paraphrase else
                       "Classify the text into exactly one allowed label. Respond only in JSON.")
        instruction += ' Format: {"label":"A"}. Codes: '+dumps(CODES[task])
    else:
        instruction = ("Based solely on the passages, give a short span or yes/no in <ans>...</ans>."
                       if paraphrase else "Use only the given passages. Output the exact short "
                       "entity span or yes/no inside <ans>...</ans>.")
    base = 3 if stage == 2 and task in CLASSES else 0
    need = base + 2*(variant == "P2")
    if len(examples) < need:
        raise ValueError(f"{task} requires {need} distinct training examples")
    demos = examples[base:need]+examples[:base]
    parts = [instruction]
    for ex in demos:
        if ex["split"] != "train" or ex["id"] == row["id"]:
            raise ValueError("Demonstrations must come from a disjoint training split")
        parts.append(ex["input"]+"\n"+ex[f"output_{stage}"])
    parts.append((row[f"context_{stage}"]+"\n"+row["text"]).strip())
    return [{"role": "user", "content": "\n\n".join(parts)}]


def append(stream, record):
    stream.write(dumps(record)+"\n")
    stream.flush()
    os.fsync(stream.fileno())


def max_tokens(task):
    return 32 if task in CLASSES else (512 if task in FIN else 96)


class Local:
    def __init__(self, model_path):
        from vllm import LLM
        self.llm = LLM(model=str(model_path), **ENGINE)
        self.tokenizer = self.llm.get_tokenizer()

    def params(self, task, sample):
        from vllm import SamplingParams
        extra = {}
        if task in CLASSES:
            try:
                from vllm.sampling_params import StructuredOutputsParams
                extra["structured_outputs"] = StructuredOutputsParams(json=schema(task))
            except ImportError:
                from vllm.sampling_params import GuidedDecodingParams
                extra["guided_decoding"] = GuidedDecodingParams(json=schema(task))
            extra["logprobs"] = 20
        return SamplingParams(temperature=.7 if sample else 0., n=5 if sample else 1,
                              max_tokens=max_tokens(task), **extra)

    def generate(self, task, prompts, sample=False, progress=True):
        params = self.params(task, sample)
        start = time.perf_counter()
        outputs = self.llm.generate(prompts, params, use_tqdm=progress)
        wall = (time.perf_counter()-start)*1000
        records = []
        for result in outputs:
            out = result.outputs
            if any(o.finish_reason == "length" for o in out):
                raise ValueError("Truncated generation. Raise token limit in a new snapshot.")
            tokens = []
            if task in CLASSES:
                for tok, dist in zip(out[0].token_ids, out[0].logprobs, strict=True):
                    item = dist[tok]
                    text = item.decoded_token or self.tokenizer.decode([tok])
                    tokens.append([text, item.logprob])
            records.append(dict(texts=[o.text for o in out], tokens=tokens,
                                tok_in=len(result.prompt_token_ids),
                                tok_out=sum(len(o.token_ids) for o in out)))
        total = sum(r["tok_in"]+r["tok_out"] for r in records)
        for r in records:
            r["latency_ms"] = wall*(r["tok_in"]+r["tok_out"])/max(1, total)
        return records, wall

    def run(self, task, rows, messages, stream, measure=False):
        prompts = [self.tokenizer.apply_chat_template(m, tokenize=False,
                   add_generation_prompt=True, enable_thinking=False) for m in messages]
        main, main_ms = self.generate(task, prompts)
        samples, sample_ms = ([None]*len(rows), 0.)
        if task not in CLASSES:
            samples, sample_ms = self.generate(task, prompts, sample=True)
        for r, m, s in zip(rows, main, samples, strict=True):
            append(stream, l1_record(task, r, 1, m, [s] if s else []))
        latency = []
        if measure:
            for i in np.random.default_rng(2026).permutation(len(rows))[:64]:
                _, ms = self.generate(task, [prompts[i]], progress=False)
                latency.append(ms)
        return dict(main_batch_ms=main_ms, sampling_batch_ms=sample_ms, serial_ms=latency)


class Remote:
    def __init__(self, model, provider, url, key, split=False):
        from openai import AsyncOpenAI
        self.client = AsyncOpenAI(api_key=key, base_url=url, max_retries=0, timeout=180.)
        concurrency = int(os.getenv("API_CONCURRENCY", "64"))
        if not 1 <= concurrency <= 128:
            raise ValueError("API_CONCURRENCY must be 1..128")
        self.sem = asyncio.Semaphore(concurrency)
        self.model, self.provider, self.split = model, provider, split
        self.probe = asyncio.Lock()
        self.native = False

    async def call(self, task, messages, sample, n):
        from openai import APIStatusError, APIConnectionError
        kw = dict(model=self.model, messages=messages, temperature=.7 if sample else 0.)
        if n > 1:
            kw["n"] = n
        if self.provider == "deepseek":
            kw.update(extra_body={"thinking": {"type": "disabled"}}, max_tokens=max_tokens(task))
        else:
            kw["max_completion_tokens"] = max_tokens(task)
            if self.model.startswith("gpt-6"):
                kw["reasoning_effort"] = "none"
        if task in CLASSES:
            fmt = {"type": "json_schema", "json_schema": {
                "name": "label", "strict": True, "schema": schema(task)}}
            if self.provider == "deepseek":
                fmt = {"type": "json_object"}
            kw.update(logprobs=True, top_logprobs=20, response_format=fmt)
        for attempt in range(7):
            try:
                async with self.sem:
                    start = time.perf_counter()
                    result = await self.client.chat.completions.create(**kw)
                    ms = (time.perf_counter()-start)*1000
                break
            except (APIStatusError, APIConnectionError) as exc:
                code = getattr(exc, "status_code", 0)
                if attempt == 6 or (code and code != 429 and code < 500):
                    raise
                await asyncio.sleep(min(60., 2**attempt+random.random()))
        choices = sorted(result.choices, key=lambda c: c.index)
        if (len(choices) != n and not (n == 5 and len(choices) == 1)) or any(c.finish_reason != "stop" or
                                    not (c.message.content or "").strip() for c in choices):
            raise ValueError("Missing, refused or truncated completion")
        tokens = []
        if task in CLASSES:
            lp = choices[0].logprobs
            if not lp or not lp.content:
                raise ValueError("Endpoint did not supply label logprobs")
            tokens = [[t.token, t.logprob] for t in lp.content]
        return dict(texts=[c.message.content for c in choices], tokens=tokens,
                    tok_in=result.usage.prompt_tokens, tok_out=result.usage.completion_tokens,
                    latency_ms=ms, model=result.model, created=result.created,
                    fingerprint=getattr(result, "system_fingerprint", None),
                    received=datetime.now(timezone.utc).isoformat())

    async def run(self, task, rows, messages, stream, journal, serial=False):
        from openai import APIStatusError
        journal = Path(journal)
        parts = {(p["id"], p["part"]): p["response"]
                 for p in (read(journal) if journal.exists() else [])}
        # Reuse the first real QA sample request to learn n>1 support.
        if any(k.startswith("draw") for _, k in parts):
            self.split = True
        start = time.perf_counter()
        failed = asyncio.Event()

        async def one(r, msg):
            if failed.is_set():
                return
            async def part(name, n=1):
                key = r["id"], name
                if key not in parts:
                    response = await self.call(task, msg, name != "main", n)
                    if n == 5 and len(response["texts"]) == 1:
                        # A provider silently ignored n. Retain the paid draw as draw0.
                        name = "draw0"
                        key = r["id"], name
                        self.split = True
                    append(log, dict(id=r["id"], part=name, response=response))
                    parts[key] = response
                return parts[key]

            async def draws():
                if (r["id"], "five") in parts:
                    return [await part("five", 5)]
                if not self.split and not self.native:
                    async with self.probe:
                        if not self.split and not self.native:
                            try:
                                res = await part("five", 5)
                                if not self.split:
                                    self.native = True
                                    return [res]
                            except APIStatusError as exc:
                                if exc.status_code not in (400, 422) or not re.search(
                                        r"\bn\b|multiple (?:choices|completions)", str(exc), re.I):
                                    raise
                                self.split = True
                if not self.split:
                    res = await part("five", 5)
                    if len(res["texts"]) == 5:
                        return [res]
                if self.split:
                    calls = await asyncio.gather(*(part(f"draw{i}") for i in range(5)),
                                                 return_exceptions=True)
                    for call in calls:
                        if isinstance(call, BaseException):
                            raise call
                    return calls
                raise ValueError("Inconsistent endpoint n support")

            main = await part("main")
            samples = [] if task in CLASSES else await draws()
            if any(s["model"] != main["model"] for s in samples):
                raise ValueError("Different served models within a record")
            append(stream, l1_record(task, r, 2, main, samples))
            return main["latency_ms"]

        with journal.open("a", encoding="utf-8") as log:
            # Limit pending work as well as HTTP requests. Fail early on protocol errors.
            iterator = iter(zip(rows, messages, strict=True))
            timings = []
            async def consume():
                for r, msg in iterator:
                    if failed.is_set():
                        break
                    try:
                        timings.append(await one(r, msg))
                    except Exception:
                        failed.set()
                        raise
            workers = 1 if serial else int(os.getenv("API_CONCURRENCY", "64"))
            results = await asyncio.gather(*(consume() for _ in range(workers)), return_exceptions=True)
            for result in results:
                if isinstance(result, BaseException):
                    raise result
        return dict(wall_ms=(time.perf_counter()-start)*1000, split_n=self.split,
                    serial_ms=timings if serial else [])
