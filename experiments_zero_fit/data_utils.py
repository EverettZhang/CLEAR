"""Data loading, idempotent QA extraction, and A4 5-sample statistics caching."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import sys
import tarfile

import numpy as np

CODE_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from src.core import Batch, tie_keys  # noqa: E402
from src.scoring import FIN, SAMPLES, TASKS, canonical, extract  # noqa: E402
from tools.cache import PAIRS, load as cache_load, safety_refusals  # noqa: E402

QA_DIR = CODE_DIR / "artifacts" / "qa"
CLEAN_CACHE = CODE_DIR / "results" / "crc_fixed" / "original" / "data" / "cascades"
REPLAY_CACHE = PROJECT_ROOT / "ccfa-workfiles" / "writing" / "clear" / "replay" / "data" / "cascades"
RESULTS_DIR = CODE_DIR / "results" / "formula_search"
EXTRACTED_DIR = RESULTS_DIR / "_qa_extracted"
SAMPLE_STATS_DIR = RESULTS_DIR / "sample_stats"

ARCHIVES = ("P0.tar.gz", "P1.tar.gz", "P2.tar.gz", "inputs.tar.gz", "judges.tar.gz")
SETTINGS = (
    ("Primary", "P0"),
    ("SwapS1", "P0"),
    ("SwapS2", "P0"),
    ("Primary", "P1"),
    ("Primary", "P2"),
)


@dataclass
class BatchContext:
    """Batch plus side-channel unsupervised sample statistics and metadata."""

    x: Batch
    pair: str
    prompt: str
    tie: np.ndarray
    norm_ent: np.ndarray  # (N, M) in [0, 1], 1 = unanimous, 0 = max entropy / refusal
    margin: np.ndarray    # (N, M) in [0, 1], p_(1) - p_(2)
    sample_fail: np.ndarray  # (N, M) in 0..5
    valid_5: np.ndarray   # (N, M) bool, False only on API safety refusal
    usd_per_item: np.ndarray | None = None
    main_tok: np.ndarray | None = None


def tasks_for_setting(prompt: str) -> list[str]:
    return [t for t in TASKS if not (prompt == "P2" and t == "FinanceBench")]


def ensure_extracted(qa_dir: Path = QA_DIR, dest: Path = EXTRACTED_DIR) -> Path:
    """Idempotently extract QA tarballs into dest with path-traversal protection."""
    dest.mkdir(parents=True, exist_ok=True)
    sentinel = dest / ".complete.json"
    expected = {name: (qa_dir / name).stat().st_size for name in ARCHIVES}
    if sentinel.exists():
        info = json.loads(sentinel.read_text("utf-8"))
        if info.get("archives") == expected and info.get("file_count", 0) > 0:
            # Spot-check that files actually exist
            l1_dir = dest / "data" / "l1_cache"
            if l1_dir.exists() and any(l1_dir.glob("*.parts.jsonl")):
                return dest

    dest_resolved = dest.resolve()
    file_count = 0
    for name in ARCHIVES:
        archive_path = qa_dir / name
        with tarfile.open(archive_path, "r:gz") as ar:
            for member in ar.getmembers():
                target = (dest / member.name).resolve()
                if not str(target).startswith(str(dest_resolved)):
                    raise ValueError(f"Unsafe archive member path in {name}: {member.name}")
                ar.extract(member, path=dest)
                if member.isfile():
                    file_count += 1
    sentinel.write_text(
        json.dumps({"archives": expected, "file_count": file_count}, indent=2),
        encoding="utf-8",
    )
    return dest


def load_meta(cache_dir: Path, prompt: str) -> dict:
    """Load pricing_and_meta.json or meta_{prompt}.json, falling back to CLEAN_CACHE."""
    fname = "pricing_and_meta.json" if prompt == "P0" else f"meta_{prompt}.json"
    path = Path(cache_dir) / fname
    if not path.exists():
        path = CLEAN_CACHE / fname
    return json.loads(path.read_text("utf-8"))


def _clean_ids_for_task(task: str, pair: str, prompt: str) -> np.ndarray:
    return cache_load(CLEAN_CACHE, task, pair, prompt).ids


def load_setting(
    cache_dir: Path, pair: str, prompt: str
) -> tuple[dict[str, Batch], dict, dict[str, dict[str, np.ndarray]]]:
    """Load all tasks for (pair, prompt) with exact thresholds.py pricing formula."""
    cache_dir = Path(cache_dir)
    meta = load_meta(cache_dir, prompt)
    role = "swap" if pair == "SwapS1" else "terra"
    price = meta["prices_per_million"][role]
    rate_vec = np.array([price["in"], price["out"]], dtype=np.float64)
    batches: dict[str, Batch] = {}
    task_costs: dict[str, dict[str, np.ndarray]] = {}
    for task in tasks_for_setting(prompt):
        x = cache_load(cache_dir, task, pair, prompt)
        main_tok = x.tok[:, -1].sum(axis=1)
        samp = np.array(meta["sampling"][f"{task}/{role}"], dtype=np.float64)
        if len(samp) != x.N:
            raise ValueError(f"{task}/{pair}/{prompt}: sampling len {len(samp)} != N {x.N}")
        if cache_dir.resolve() != CLEAN_CACHE.resolve():
            # Align sampling array by id if replay cache row order differs from CLEAN_CACHE.
            clean_ids = _clean_ids_for_task(task, pair, prompt)
            if not np.array_equal(clean_ids, x.ids):
                id_map = {uid: i for i, uid in enumerate(clean_ids)}
                samp = samp[[id_map[uid] for uid in x.ids]]
        usage = x.tok[:, -1].astype(np.float64) + samp
        usd_per_item = (usage @ rate_vec) / 1000.0
        batches[task] = x
        task_costs[task] = {
            "main_tok": main_tok,
            "usd_per_item": usd_per_item,
            "sampling_tok": samp,
        }
    return batches, meta, task_costs


def _find_stage_files(l1_dir: Path, task: str, role: str, prompt: str) -> tuple[Path, Path | None]:
    matches = sorted(l1_dir.glob(f"{task}__{role}__*__{prompt}*.parts.jsonl"))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected 1 parts file for {task}/{role}/{prompt} in {l1_dir}, found {matches}"
        )
    parts_path = matches[0]
    fail_path = Path(str(parts_path).replace(".parts.jsonl", ".failures.jsonl"))
    return parts_path, (fail_path if fail_path.exists() else None)


def _sample_cluster_metrics(task: str, calls: list[dict]) -> tuple[float, float, int]:
    """Compute (norm_ent, margin, sample_fail) across K=5 samples.

    Rule:
    - Samples with finish_reason=='length' or extract() ValueError increment sample_fail
      and each occupies its own distinct singleton slot (probability 1/5).
    - Extracted predictions are clustered by canonical(task, sp).
      - On FIN: canonical returns Decimal (equal numerics hash equal), "yes"/"no", or None.
        If canonical returns None (extract succeeded with non-scalar text), that sample
        occupies its own unique slot ("__unparseable__", idx) without incrementing sample_fail.
      - On HotpotQA: canonical returns normalized span string.
      - On SST-2/AGNews: canonical returns exact class label string.
    - norm_ent = 1 - H(p)/log(5) in [0, 1] (5 identical -> 1.0, 5 distinct -> 0.0).
    - margin = p_(1) - p_(2) in [0, 1] (5 identical -> 1.0, 2-2-1 or 1-1-1-1-1 -> 0.0).
    """
    counts: dict[object, int] = {}
    fail_count = 0
    for idx, call in enumerate(calls):
        if call.get("finish_reason") == "length":
            fail_count += 1
            counts[("__fail__", idx)] = 1
            continue
        raw = call["texts"][0]
        try:
            sp = extract(task, raw)
        except ValueError:
            fail_count += 1
            counts[("__fail__", idx)] = 1
            continue
        ck = canonical(task, sp)
        if ck is None:
            counts[("__unparseable__", idx)] = 1
        else:
            counts[ck] = counts.get(ck, 0) + 1
    probs = np.array(list(counts.values()), dtype=np.float64) / float(SAMPLES)
    ent = -float(np.sum(probs * np.log(probs)))
    norm_ent = float(np.clip(1.0 - ent / np.log(float(SAMPLES)), 0.0, 1.0))
    ps = np.sort(probs)[::-1]
    margin = float(ps[0] - (ps[1] if len(ps) > 1 else 0.0))
    return norm_ent, margin, fail_count


def load_sample_stats(
    extracted_dir: Path,
    task: str,
    pair: str,
    prompt: str,
    ids: np.ndarray | None = None,
    force: bool = False,
) -> dict[str, np.ndarray]:
    """Extract and cache A4 5-sample entropy/margin/fail arrays aligned to ids."""
    SAMPLE_STATS_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = SAMPLE_STATS_DIR / f"{task}__{pair}__{prompt}.npz"
    roles = PAIRS[pair]
    M = len(roles)

    if cache_path.exists() and not force:
        data = np.load(cache_path, allow_pickle=False)
        out = {k: data[k] for k in data.files}
        if ids is not None and not np.array_equal(out["ids"], ids.astype(str)):
            id_map = {uid: i for i, uid in enumerate(out["ids"])}
            idx = np.array([id_map[str(uid)] for uid in ids], dtype=int)
            out = {k: v[idx] for k, v in out.items()}
        return out

    l1_dir = Path(extracted_dir) / "data" / "l1_cache"
    l0_path = Path(extracted_dir) / "data" / "l0_datasets" / f"{task}.jsonl"
    if ids is None:
        with l0_path.open("r", encoding="utf-8") as f:
            target_ids = np.array([json.loads(line)["id"] for line in f], dtype=str)
    else:
        target_ids = ids.astype(str)

    N = len(target_ids)
    norm_ent = np.zeros((N, M), dtype=np.float64)
    margin = np.zeros((N, M), dtype=np.float64)
    sample_fail = np.full((N, M), SAMPLES, dtype=np.int8)
    valid_5 = np.zeros((N, M), dtype=bool)
    refused = np.zeros((N, M), dtype=bool)

    for j, role in enumerate(roles):
        parts_path, fail_path = _find_stage_files(l1_dir, task, role, prompt)
        refused_ids: set[str] = set()
        if fail_path is not None:
            with fail_path.open("r", encoding="utf-8") as f:
                refused_ids = safety_refusals(task, (json.loads(line) for line in f))
        last: dict[tuple[str, int], dict] = {}
        with parts_path.open("r", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                last[(rec["id"], rec["part"])] = rec["response"]
        for i, uid in enumerate(target_ids):
            if uid in refused_ids and (uid, 0) not in last:
                norm_ent[i, j] = 0.0
                margin[i, j] = 0.0
                sample_fail[i, j] = SAMPLES
                valid_5[i, j] = False
                refused[i, j] = True
                continue
            calls = [last[(uid, k)] for k in range(1, SAMPLES + 1)]
            ne, mg, fc = _sample_cluster_metrics(task, calls)
            norm_ent[i, j] = ne
            margin[i, j] = mg
            sample_fail[i, j] = fc
            valid_5[i, j] = True
            refused[i, j] = False

    out = {
        "ids": target_ids,
        "norm_ent": norm_ent,
        "margin": margin,
        "sample_fail": sample_fail,
        "valid_5": valid_5,
        "refused": refused,
    }
    np.savez_compressed(cache_path, **out)
    return out


def make_context(
    x: Batch,
    pair: str,
    prompt: str,
    sample_stats: dict[str, np.ndarray] | None = None,
    task_cost: dict[str, np.ndarray] | None = None,
) -> BatchContext:
    N, M = x.N, x.M
    if sample_stats is None:
        norm_ent = np.zeros((N, M), dtype=np.float64)
        margin = np.zeros((N, M), dtype=np.float64)
        sample_fail = np.zeros((N, M), dtype=np.int8)
        valid_5 = np.ones((N, M), dtype=bool)
    else:
        norm_ent = sample_stats["norm_ent"]
        margin = sample_stats["margin"]
        sample_fail = sample_stats["sample_fail"]
        valid_5 = sample_stats["valid_5"]
    return BatchContext(
        x=x,
        pair=pair,
        prompt=prompt,
        tie=tie_keys(N),
        norm_ent=norm_ent,
        margin=margin,
        sample_fail=sample_fail,
        valid_5=valid_5,
        usd_per_item=task_cost["usd_per_item"] if task_cost is not None else None,
        main_tok=task_cost["main_tok"] if task_cost is not None else None,
    )


def summarize_a4_coverage(extracted_dir: Path, cache_dir: Path = CLEAN_CACHE) -> list[dict]:
    """Extract/verify A4 stats for all 5 settings × tasks and return coverage rows."""
    rows = []
    for pair, prompt in SETTINGS:
        batches, _, _ = load_setting(cache_dir, pair, prompt)
        for task, x in batches.items():
            st = load_sample_stats(extracted_dir, task, pair, prompt, ids=x.ids)
            refused_n = int((~st["valid_5"]).sum())
            refused_late = int((~st["valid_5"][:, -1]).sum())
            fail_late = int((st["sample_fail"][:, -1] > 0).sum())
            rows.append(
                {
                    "setting": f"{pair}/{prompt}",
                    "task": task,
                    "N": x.N,
                    "M": x.M,
                    "all_5_present": bool(st["valid_5"].all()),
                    "refused_total_cells": refused_n,
                    "refused_late_rows": refused_late,
                    "late_rows_with_sample_fail": fail_late,
                    "late_mean_norm_ent": round(float(st["norm_ent"][:, -1].mean()), 4),
                    "late_mean_margin": round(float(st["margin"][:, -1].mean()), 4),
                }
            )
    return rows
