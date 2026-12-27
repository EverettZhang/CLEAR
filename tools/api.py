"""OpenAI-compatible Chat Completions, one cached response per request."""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import logging
import os
import time

from openai import OpenAI

from src.scoring import CLASSES, schema

logger = logging.getLogger(__name__)


class API:
    def __init__(self, model, provider, effort, workers, max_tokens):
        prefix = provider.upper()
        self.client = OpenAI(api_key=os.environ[prefix+"_API_KEY"],
                             base_url=os.getenv(prefix+"_BASE_URL", "https://api.deepseek.com"
                                                if provider == "deepseek" else None),
                             max_retries=0, timeout=600)
        self.model, self.provider, self.effort = model, provider, effort
        self.workers, self.max_tokens = workers, max_tokens

    def call(self, task, messages, sample):
        kw = dict(model=self.model, messages=messages, temperature=.7 if sample else 0.)
        if self.provider == "deepseek":
            kw.update(max_tokens=self.max_tokens,
                      extra_body={"thinking": {"type": "enabled" if self.effort else "disabled"}})
        else:
            kw["max_completion_tokens"] = self.max_tokens
            if self.effort:
                kw["reasoning_effort"] = self.effort
        if task in CLASSES:
            fmt = {"type": "json_schema", "json_schema": {
                "name": "label", "strict": True, "schema": schema(task)}}
            if self.provider == "deepseek":
                fmt = {"type": "json_object"}
            kw["response_format"] = fmt
        start = time.perf_counter()
        res = self.client.chat.completions.create(**kw)
        ms = (time.perf_counter()-start)*1000
        choice = res.choices[0]
        if choice.finish_reason != "stop":
            raise ValueError(f"Unfinished {self.model} answer: {choice.finish_reason}")
        usage = res.usage
        details = usage.prompt_tokens_details
        return dict(texts=[choice.message.content], latency_ms=ms,
                    tok_in=usage.prompt_tokens, tok_out=usage.completion_tokens,
                    cached_in=getattr(details, "cached_tokens", None),
                    cache_write=getattr(details, "cache_write_tokens", None),
                    reasoning_tokens=getattr(usage.completion_tokens_details, "reasoning_tokens", None),
                    model=res.model, requested_effort=self.effort)

    def generate(self, task, requests):
        # Let the primary request warm this question's prefix. A resumed
        # question may already have its primary in the on-disk journal.
        waiting = {}
        if self.model == "gpt-6.1-terra" and self.workers > 1:
            waiting = {uid: [] for uid, part, _, _ in requests if part == 0}
        pending = {}
        errors = []
        cached = measured = 0
        with ThreadPoolExecutor(self.workers) as pool:
            def submit(uid, part, msg):
                pending[pool.submit(self.call, task, msg, part > 0)] = (uid, part)

            for uid, part, msg, _ in requests:
                if part and uid in waiting:
                    waiting[uid].append((part, msg))
                else:
                    submit(uid, part, msg)
            while pending:
                completed, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in completed:
                    uid, part = pending.pop(future)
                    error = future.exception()
                    if error is not None:
                        logger.error("API request failed model=%s task=%s id=%s part=%s error=%s",
                                     self.model, task, uid, part, type(error).__name__)
                        errors.append((uid, part, error))
                        continue
                    result = future.result()
                    if result["cached_in"] is not None:
                        cached += result["cached_in"]
                        measured += result["tok_in"]
                    yield uid, part, result
                    if part == 0:
                        for k, msg in waiting.pop(uid, ()):
                            submit(uid, k, msg)
            if measured:
                print(f"{task} API cached input {cached}/{measured} ({cached/measured:.1%})", flush=True)
            if errors:
                uid, part, error = errors[0]
                raise RuntimeError(f"API request failed for {task}/{uid}/part={part} "
                                   f"model={self.model}: {type(error).__name__}") from error
