"""JSONL model caches and aligned cascade predictions."""
import json
from pathlib import Path

import numpy as np
from src.core import Batch, Grid
from src.scoring import CLASSES, JOINT_TASKS, SAMPLES, bonus, l1_record

PAIRS = {"Primary": ("qwen", "qwen27", "terra"),
         "SwapS1": ("qwen", "qwen27", "swap"),
         "SwapS2": ("qwen", "terra")}


def dumps(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False)


def read(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def resume(path):
    """An interrupted append may leave one unfinished line at the end."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        return []
    with path.open("rb+") as f:
        rows = []
        for line in f:
            if not line.endswith(b"\n"):
                f.truncate(f.tell()-len(line))
                break
            rows.append(json.loads(line))
    return rows


def append(stream, row):
    stream.write(dumps(row)+"\n")
    stream.flush()


def save(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(text, encoding="utf-8", newline="")
    tmp.replace(path)


def write(path, rows):
    save(path, "".join(dumps(r)+"\n" for r in rows))


def index(rows):
    return {r["id"]: r for r in rows}


def l1_path(root, task, role, model, prompt):
    # Keep earlier single-decode classification records and journals separate.
    suffix = f"__agree{SAMPLES}" if task in CLASSES else ""
    return root/"data/l1_cache"/f"{task}__{role}__{Path(model).name.lower()}__{prompt}{suffix}.jsonl"


def path_for(folder, task, pair="Primary", prompt="P0"):
    return Path(folder)/f"{task}__{pair}__{prompt}.jsonl"


def from_parts(task, role, rows, parts, refused=()):
    """Always derive prediction, five-way agreement and losses together."""
    last = {(p["id"], p["part"]): p["response"] for p in parts}
    blank = dict(texts=[""], tok_in=0, tok_out=0, latency_ms=0.)
    result = {}
    for row in rows:
        uid = row["id"]
        missing = uid in refused and (uid, 0) not in last
        calls = ([blank]*(SAMPLES+1) if missing else
                 [last[uid, k] for k in range(SAMPLES+1)])
        rec = l1_record(task, row, 1 if role == "qwen" else 2, calls[0], calls[1:],
                        allow_malformed=True)
        if missing:
            rec["api_refused_safety_400"] = True
        result[uid] = rec
    return result


def safety_refusals(task, failures):
    return {f["id"] for f in failures if task == "HotpotQA" and
            any("status=400" in m and "安全" in m for m in f.get("reasons", ()))}


def assemble(task, rows, *stages):
    result = []
    for r in rows:
        row = {k: r[k] for k in ("id", "y_true", "mask_A", "mask_B")}
        for j, data in enumerate(stages, 1):
            stage = data[r["id"]]
            for k in ("pred", "score", "tok_in", "tok_out"):
                row[f"{k}_{j}"] = stage[k]
            for k in "EAB":
                row[k+str(j)] = stage[k]
        row["equiv"] = bonus(task, row["pred_1"], row[f"pred_{len(stages)}"])
        result.append(row)
    return result


def batch(task, rows):
    m = 3 if "score_3" in rows[0] else 2
    stages = range(1, m+1)
    s = np.array([[r[f"score_{j}"] for j in stages] for r in rows], float)
    pred = np.array([[r[f"pred_{j}"] for j in stages] for r in rows], object)
    loss = np.zeros((len(rows), m+1, 3), np.int8)
    tok = np.zeros((len(rows), m, 2), np.int64)
    for j in stages:
        loss[:, j] = [[r[c+str(j)] for c in "EAB"] for r in rows]
        tok[:, j-1] = [[r[f"tok_in_{j}"], r[f"tok_out_{j}"]] for r in rows]
    return Batch(task, s, np.array([[1, r["mask_A"], r["mask_B"]] for r in rows], np.int8),
                 loss, np.array([r["equiv"] for r in rows], np.int8), pred, tok,
                 np.array([r["y_true"] for r in rows], object), np.array([r["id"] for r in rows]))


def check_losses(task, data):
    """Check the assumptions used by the CRC window and Joint on a complete batch."""
    x = batch(task, data)
    keys = x.equivalence()[:, 1:]
    loss = x.loss[:, 1:]
    if not (loss <= x.g[:, None]).all():
        raise ValueError(f"{task}: debit exceeds mask")
    if ((keys[:, :, None] == keys[:, None, :]) &
            (loss[:, :, None] != loss[:, None, :]).any(-1)).any():
        raise ValueError(f"{task}: unequal losses for equivalent outputs")
    if task in JOINT_TASKS and not (Grid(x).joint_tables()[:, :, 1:] == loss).all((2, 3)).any(0).all():
        raise ValueError(f"{task}: observed loss outside joint table")


def load(folder, task, pair="Primary", prompt="P0"):
    return batch(task, read(path_for(folder, task, pair, prompt)))
