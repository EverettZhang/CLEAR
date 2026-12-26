"""OpenAI-compatible Chat Completions, one cached response per request."""
from concurrent.futures import ThreadPoolExecutor, as_completed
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
            kw.update(logprobs=True, top_logprobs=5, response_format=fmt)
        start = time.perf_counter()
        res = self.client.chat.completions.create(**kw)
        ms = (time.perf_counter()-start)*1000
        choice = res.choices[0]
        if choice.finish_reason != "stop":
            raise ValueError(f"Unfinished {self.model} answer: {choice.finish_reason}")
        tokens = []
        if task in CLASSES:
            if not choice.logprobs or not choice.logprobs.content:
                raise ValueError(f"{self.model} did not return class logprobs")
            tokens = [[t.token, t.logprob] for t in choice.logprobs.content]
        return dict(texts=[choice.message.content], tokens=tokens, latency_ms=ms,
                    tok_in=res.usage.prompt_tokens, tok_out=res.usage.completion_tokens)

    def generate(self, task, requests):
        with ThreadPoolExecutor(self.workers) as pool:
            pending = {pool.submit(self.call, task, msg, part > 0): (uid, part)
                       for uid, part, msg, _ in requests}
            errors = []
            for future in as_completed(pending):
                error = future.exception()
                if error is not None:
                    uid, part = pending[future]
                    logger.error("API request failed model=%s task=%s id=%s part=%s error=%s",
                                 self.model, task, uid, part, type(error).__name__)
                    errors.append((uid, part, error))
                else:
                    yield (*pending[future], future.result())
            if errors:
                uid, part, error = errors[0]
                raise RuntimeError(f"API request failed for {task}/{uid}/part={part} "
                                   f"model={self.model}: {type(error).__name__}") from error
