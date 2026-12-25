"""Build resumable single-model L1, then freeze aligned L2 without inference."""
import argparse
import asyncio
from contextlib import contextmanager
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
from urllib.parse import urlsplit
import _env
import numpy as np
from src.cache import PAIRS, assemble, dumps, index, pin, read, sha, write
from src.inference import LOCAL, REMOTE, DEFAULTS, ENGINE, Local, Remote, prompt
from src.scoring import TASKS


@contextmanager
def locked(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as f:
        if os.name == "nt":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def checkpoint(model):
    files = sorted([p for p in model.rglob("*") if p.is_file() and
                    p.suffix in (".safetensors", ".bin", ".json", ".model", ".jinja")])
    if not any(p.suffix in (".safetensors", ".bin") for p in files):
        raise ValueError("Use a local model directory containing actual weights")
    return {str(p.relative_to(model)): sha(p) for p in files}


def name(args, task, role):
    model = getattr(args, role)
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", Path(model).name.lower())
    return args.root/"data/l1_cache"/f"{task}__{slug}__{args.prompt}.jsonl"


def l0(args, task):
    return args.root/"data/l0_datasets"/f"{task}.jsonl"


async def infer(args):
    role = args.role
    local = role in LOCAL
    model = getattr(args, role)
    stage = 1 if local else 2
    engine = None
    provider = "vllm" if local else ("openai" if role == "terra" else args.provider)
    config = dict(model=model, provider=provider, role=role, prompt=args.prompt,
                  protocol="T0/T0.7x5/label-token-v1", measure=args.measure,
                  sdk=version("vllm" if local else "openai"))
    if local:
        config.update(weights=checkpoint(Path(model)), engine=ENGINE)
    else:
        prefix = "DEEPSEEK" if provider == "deepseek" else "OPENAI"
        url = os.getenv(prefix+"_BASE_URL", "https://api.deepseek.com" if
                        provider == "deepseek" else "https://api.openai.com/v1")
        if model.lower() == "deepseek-v4.1-pro" and "api.deepseek.com" in url:
            raise ValueError("Unconfirmed official model slot. Specify --swap deepseek-v4-pro "
                             "or a verified provider and endpoint explicitly.")
        parsed = urlsplit(url)
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("Use a base URL without credentials or query parameters")
        config.update(endpoint=url, reasoning="disabled" if provider == "deepseek" else
                      ("none" if model.startswith("gpt-6") else "model-default"),
                      split_n=args.split_n)
    try:
        for task in args.tasks:
            path, source = name(args, task, role), l0(args, task)
            with locked(path):
                if ((path.exists() or path.with_suffix(".parts.jsonl").exists()) and
                        not path.with_suffix(".config.json").exists()):
                    raise ValueError("Untracked L1 cache. Choose another --root.")
                rows = read(source)
                meta = json.loads(source.with_suffix(".meta.json").read_text(encoding="utf-8"))
                if len(index(rows)) != TASKS[task][0] or meta["sha256"] != sha(source):
                    raise ValueError(f"Changed or incomplete L0: {task}")
                demos = source.with_suffix(".examples.jsonl")
                examples = read(demos)
                pin(path.with_suffix(".config.json"), dumps(dict(config, task=task,
                    source=sha(source), demonstrations=sha(demos),
                    inference_sha=sha(Path(_env.__file__).parents[1]/"src/inference.py"),
                    scoring_sha=sha(Path(_env.__file__).parents[1]/"src/scoring.py"))))
                done = index(read(path)) if path.exists() else {}
                if not done.keys() <= index(rows).keys():
                    raise ValueError("Foreign L1 IDs")
                selected_rows = rows[:args.limit]
                remaining = [r for r in selected_rows if r["id"] not in done]
                if not remaining:
                    print(task, "cached", len(done), "of", len(rows), path)
                    continue
                # For API timing reserve 64 actual main decodes, without duplicate queries.
                measure_ids = set()
                if args.measure and not local:
                    measure_ids = {rows[i]["id"] for i in
                                   np.random.default_rng(2026).permutation(len(rows))[:64]}
                groups = [remaining] if not measure_ids else [
                    [r for r in remaining if (r["id"] in measure_ids) == selected]
                    for selected in (True, False)]
                with path.open("a", encoding="utf-8", newline="\n") as f:
                    for i, group in enumerate(groups):
                        if not group:
                            continue
                        messages = [prompt(r, task, stage, args.prompt, examples) for r in group]
                        if engine is None:
                            engine = Local(model) if local else Remote(
                                model, provider, url, os.environ[prefix+"_API_KEY"], args.split_n)
                        if local:
                            stats = engine.run(task, group, messages, f, args.measure)
                        else:
                            stats = await engine.run(task, group, messages, f,
                                path.with_suffix(".parts.jsonl"), serial=bool(measure_ids and i == 0))
                        pin(path.with_suffix(f".time-{len(done)}-{i}.json"), dumps(stats))
                print(task, "cached", len(done)+len(remaining), "of", len(rows), path)
    finally:
        if not local and engine:
            await engine.client.close()


def freeze(args):
    folder = args.out or args.root/"data/l2_frozen"
    pricing = json.loads(args.prices.read_text(encoding="utf-8")) if args.prices else {}
    meta = dict(prompt=args.prompt, prices_per_million=pricing, models={}, sources={},
                sampling={}, non_scalar={}, serial_ms={})
    pairs = list(args.pairs)
    if "Middle" in pairs and "Primary" not in pairs:
        raise ValueError("Include Primary together with Middle")
    for task in args.tasks:
        path = l0(args, task)
        base = read(path)
        meta["sources"][task] = json.loads(path.with_suffix(".meta.json").read_text(encoding="utf-8"))
        if meta["sources"][task]["sha256"] != sha(path):
            raise ValueError(f"Changed L0: {task}")
        meta["non_scalar"][task] = meta["sources"][task]["non_scalar"]
        parts = {}
        for pair in pairs:
            if pair == "Middle" and task not in ("FinQA", "SST-2"):
                continue
            for role in PAIRS[pair]:
                if role in parts:
                    continue
                p = name(args, task, role)
                config = json.loads(p.with_suffix(".config.json").read_text(encoding="utf-8"))
                if (config["source"] != sha(path) or config["role"] != role or
                        config["demonstrations"] != sha(path.with_suffix(".examples.jsonl")) or
                        config["scoring_sha"] != sha(Path(_env.__file__).parents[1]/"src/scoring.py") or
                        config["inference_sha"] != sha(Path(_env.__file__).parents[1]/"src/inference.py") or
                        config["model"] != getattr(args, role) or config["prompt"] != args.prompt):
                    raise ValueError(f"L0/model mismatch: {p}")
                parts[role] = rows = read(p)
                keyed = index(rows)
                if index(base).keys() != keyed.keys():
                    raise ValueError(f"Incomplete cache: {p}")
                served = sorted({r["model"] for r in rows if r.get("model")})
                if len(served) > 1:
                    raise ValueError(f"Model drift: {served}")
                key = task+"/"+role
                dates = sorted(r["created"] for r in rows if r.get("created"))
                meta["models"][key] = dict(config, l1_sha=sha(p), served=served,
                    api_created_range=[dates[0], dates[-1]] if dates else None,
                    fingerprints=sorted({r["fingerprint"] for r in rows if r.get("fingerprint")}))
                meta["sampling"][key] = [[keyed[r["id"]][k] for k in
                    ("sampling_in", "sampling_out")] for r in base]
                times = [json.loads(q.read_text(encoding="utf-8")) for q in sorted(p.parent.glob(p.stem+".time-*.json"))]
                meta["serial_ms"][key] = [ms for t in times for ms in t["serial_ms"]]
                meta["models"][key]["timings"] = times
            a, b = PAIRS[pair]
            data = assemble(task, base, parts[a], parts[b])
            write(folder/f"{task}__{pair}__{args.prompt}.jsonl", data)
    pin(folder/"pricing_and_meta.json", dumps(meta))
    print("Frozen", folder)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("role", choices=LOCAL+REMOTE+("freeze",))
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    ap.add_argument("--prompt", choices=["P0", "P1", "P2"], default="P0")
    for key, default in DEFAULTS.items():
        ap.add_argument("--"+key, default=default)
    ap.add_argument("--provider", choices=["openai", "deepseek"], default="deepseek",
                    help="Swap S2 provider")
    ap.add_argument("--split-n", action="store_true", help="Endpoint known to reject n>1")
    ap.add_argument("--limit", type=int, help="Pilot on the first K IDs per task. Use a separate root.")
    ap.add_argument("--measure", action="store_true", help="Collect 64 serial timings per task")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--pairs", nargs="+", choices=PAIRS, default=list(PAIRS))
    ap.add_argument("--prices", type=Path)
    args = ap.parse_args()
    if args.limit is not None and (args.limit < 1 or args.role == "freeze" or args.measure):
        ap.error("--limit requires positive K and inference without --measure")
    if args.role == "freeze":
        freeze(args)
    else:
        asyncio.run(infer(args))


if __name__ == "__main__":
    main()
