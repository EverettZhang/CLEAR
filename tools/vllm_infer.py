"""Offline vLLM generation with a fixed seed per row and sample."""
import time

from vllm import LLM, SamplingParams
from vllm.sampling_params import StructuredOutputsParams

from src.scoring import CLASSES, schema
from .prompts import max_tokens


class VLLM:
    def __init__(self, model, tp, context):
        self.llm = LLM(model=model, tensor_parallel_size=tp, max_model_len=context,
                       seed=2026, enable_prefix_caching=True, generation_config="vllm")
        self.tokenizer = self.llm.get_tokenizer()

    def generate(self, task, requests):
        extra = {}
        if task in CLASSES:
            extra = dict(logprobs=1, structured_outputs=StructuredOutputsParams(json=schema(task)))
        prompts, params = [], []
        for _, part, messages, seed in requests:
            prompts.append(self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False))
            params.append(SamplingParams(temperature=.7 if part else 0., seed=seed,
                                         max_tokens=max_tokens(task), **extra))
        start = time.perf_counter()
        outputs = self.llm.generate(prompts, params, use_tqdm=False)
        ms = (time.perf_counter()-start)*1000/len(outputs)
        for (uid, part, _, _), result in zip(requests, outputs, strict=True):
            out = result.outputs[0]
            if out.finish_reason == "length":
                raise ValueError(f"{task} {uid}: truncated vLLM output")
            tokens = []
            if task in CLASSES:
                for tok, dist in zip(out.token_ids, out.logprobs, strict=True):
                    tokens.append([dist[tok].decoded_token or self.tokenizer.decode([tok]),
                                   dist[tok].logprob])
            yield uid, part, dict(texts=[out.text], tokens=tokens, latency_ms=ms,
                                  tok_in=len(result.prompt_token_ids), tok_out=len(out.token_ids))
