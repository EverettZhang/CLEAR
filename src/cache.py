"""Immutable JSONL snapshots, integrity pinning and canonical L2 conversion."""
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import numpy as np
from .core import Batch, budget
from .scoring import TASKS, bonus, grade

FIELDS = ("id", "y_true", "pred_1", "pred_2", "score_1", "score_2", "tok_in_1",
          "tok_out_1", "tok_in_2", "tok_out_2", "E1", "E2", "A1", "A2", "B1", "B2",
          "mask_A", "mask_B", "equiv")
PAIRS = {"Primary": ("qwen", "terra"), "SwapS1": ("llama", "terra"),
         "SwapS2": ("qwen", "swap"), "Middle": ("qwen", "llama")}
EXPECTED = ((11, 3, 3), (3, 1, 1), (10, 3, 3), (8, 2, 2), (10, 3, 3))


def dumps(x):
    return json.dumps(x, ensure_ascii=False, allow_nan=False, sort_keys=True)


def read(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def index(rows):
    items = {r["id"]: r for r in rows}
    if len(items) != len(rows):
        raise ValueError("Duplicate id")
    return items


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def pin(path, content):
    """Atomic publish without replacing an existing inode. Exact reruns are no-ops."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = content.encode()
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    try:
        try:
            os.link(tmp, path)
        except FileExistsError:
            if path.read_bytes() != data:
                raise FileExistsError(f"Snapshot differs, choose a new location: {path}") from None
    finally:
        tmp.unlink(missing_ok=True)


def write(path, rows):
    pin(path, "".join(dumps(r)+"\n" for r in rows))


def manifest(folder):
    paths = sorted(p for p in Path(folder).iterdir() if p.suffix in (".jsonl", ".json"))
    if not paths:
        raise FileNotFoundError(f"No frozen files in {folder}")
    return "".join(f"{sha(p)}  {p.name}\n" for p in paths)


def check_manifest(folder, path=None):
    path = Path(path) if path else Path(folder)/"SHA256SUMS"
    if path.read_text(encoding="utf-8") != manifest(folder):
        raise ValueError(f"Manifest mismatch: {path}")


def path_for(folder, task, pair="Primary", prompt="P0"):
    p = Path(folder)/f"{task}__{pair}__{prompt}.jsonl"
    alt = Path(folder)/f"{task}.jsonl"
    if not p.exists() and pair == "Primary" and prompt == "P0" and alt.exists():
        return alt
    return p


def check(task, rows, strict_size=True):
    index(rows)
    N, n = TASKS[task]
    if strict_size and len(rows) != N:
        raise ValueError(f"{task}: expected {N} rows, got {len(rows)}")
    if tuple(budget(n)) != EXPECTED[list(TASKS).index(task)]:
        raise ValueError("Budget metadata mismatch")
    for i, r in enumerate(rows):
        def require(cond, reason):
            if not cond:
                raise ValueError(f"{task} line {i+1}: {reason}")
        require(set(r) == set(FIELDS), f"schema mismatch {set(r)^set(FIELDS)}")
        require(isinstance(r["id"], str) and bool(r["id"]), "id")
        for key in ("y_true", "pred_1", "pred_2"):
            v = r[key]
            require(isinstance(v, str) or (type(v) in (int, float) and math.isfinite(v)), key)
        for key in FIELDS[10:]:
            require(type(r[key]) is int and r[key] in (0, 1), key)
        for j in ("1", "2"):
            s = r["score_"+j]
            require(type(s) in (int, float) and 0 <= s <= 1, "score")
            for key in ("tok_in_", "tok_out_"):
                require(type(r[key+j]) is int and r[key+j] >= 0, key+j)
            losses = tuple(r[c+j] for c in "EAB")
            require(r["A"+j] <= r["mask_A"] and r["B"+j] <= r["mask_B"], "loss > mask")
            require(losses == grade(task, r["pred_"+j], r["y_true"], r["mask_A"],
                                    r["mask_B"], r["A"+j]), "inconsistent grading")
        require(r["equiv"] == bonus(task, r["pred_1"], r["pred_2"]), "equiv")
        if task in ("FinQA", "FinanceBench"):
            require(r["mask_A"] == 1, "financial mask A")


def assemble(task, l0, left, right):
    a, b = index(left), index(right)
    if not index(l0).keys() == a.keys() == b.keys():
        raise ValueError(f"{task}: L0/L1 ids differ")
    result = []
    for r in l0:
        row = {k: r[k] for k in ("id", "y_true", "mask_A", "mask_B")}
        for j, stage in enumerate((a[r["id"]], b[r["id"]]), 1):
            if stage["y_true"] != row["y_true"]:
                raise ValueError(f"Gold mismatch on {row['id']}")
            for k in ("pred", "score", "tok_in", "tok_out"):
                row[f"{k}_{j}"] = stage[k]
            for k in "EAB":
                row[k+str(j)] = stage[k]
        row["equiv"] = bonus(task, row["pred_1"], row["pred_2"])
        result.append(row)
    check(task, result)
    return result


def batch(task, rows, middle=None):
    # A middle stage is kept in a second, strictly 19-field companion file.
    if middle is not None:
        if len(rows) != len(middle) or any(any(a[k] != b[k] for k in
                ("id", "y_true", "mask_A", "mask_B", "pred_1", "score_1", "E1",
                 "A1", "B1", "tok_in_1", "tok_out_1")) for a, b in zip(rows, middle)):
            raise ValueError("Unaligned three-stage caches")
    parts = [(rows, "1")] + ([(middle, "2")] if middle is not None else []) + [(rows, "2")]
    s = np.array([[r["score_"+j] for r in data] for data, j in parts], float).T
    pred = np.array([[r["pred_"+j] for r in data] for data, j in parts], object).T
    loss = np.zeros((len(rows), len(parts)+1, 3), np.int8)
    tok = np.zeros((len(rows), len(parts), 2), np.int64)
    for a, (data, j) in enumerate(parts, 1):
        loss[:, a] = [[r[c+j] for c in "EAB"] for r in data]
        tok[:, a-1] = [[r["tok_in_"+j], r["tok_out_"+j]] for r in data]
    return Batch(task, s, np.array([[1, r["mask_A"], r["mask_B"]] for r in rows], np.int8),
                 loss, np.array([r["equiv"] for r in rows], np.int8), pred, tok,
                 np.array([r["y_true"] for r in rows], object), np.array([r["id"] for r in rows]))


def load(folder, task, pair="Primary", prompt="P0"):
    rows = read(path_for(folder, task, pair if pair != "M3" else "Primary", prompt))
    check(task, rows)
    middle = None
    if pair == "M3":
        middle = read(path_for(folder, task, "Middle", prompt))
        check(task, middle)
    return batch(task, rows, middle)
