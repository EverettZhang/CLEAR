"""Produce the reviewed answer cache from the last recorded response for each part."""

import csv
import json
import re
import tarfile
from collections import Counter
from pathlib import Path

import numpy as np
from tools.cache import PAIRS, assemble, batch, read, safety_refusals, write

from src.answer_parser import read_call
from src.scoring import FIN, SAMPLES, TASKS, bonus, canonical, derivation_missing, grade, span

ROOT = Path(__file__).resolve().parents[1] / "artifacts"
QA = ROOT / "qa"
OUT = ROOT / "reviewed"


def grading(name):
    return json.loads((ROOT / "grading" / f"{name}.json").read_text(encoding="utf8"))


TEXT = grading("financebench_text")
EQUIVALENCES = grading("hotpot_aliases")
GOLD = {t: grading(t) for t in FIN}


def loss(task, uid, pred, ref, ma, mb, a):
    if task == "HotpotQA" and uid in EQUIVALENCES:
        name, aliases = EQUIVALENCES[uid]
        group = {span(v) for v in [name, *aliases]}
        if pred and span(pred) in group and span(ref) in group:
            return 0, 0, 0
    if task == "FinanceBench" and str(ref).startswith("text:"):
        body = pred.removeprefix("text:")
        good = pred.startswith("text:") and all(re.search(p, body) for p in TEXT[uid[-5:]][1:])
        if uid.endswith("01275") and "$" in body:
            good = good and bool(re.search(r"\$1,?8\d\d\b|\$1\.8\d*\s*(?:bn|billion)", body))
        return int(not good), a, mb * int(not good)
    if not pred:
        if task == "AGNews":
            return 1, 0, 0
        return 1, a if task in FIN else ma, mb
    return grade(task, pred, ref, ma, mb, a)


def reviewed(task, role, q, last, refused):
    uid = q["id"]
    missing = uid in refused and (uid, 0) not in last
    blank = dict(texts=[""], tok_in=0, tok_out=0, finish_reason="missing")
    calls = [blank] * 6 if missing else [last[uid, j] for j in range(6)]
    main, *samples = [read_call(task, q["text"], c) for c in calls]
    votes = sum(bool(main and p) and bonus(task, p, main) for p in samples)
    groups = Counter(canonical(task, p) if p else ("failed", j) for j, p in enumerate(samples))
    freq = sorted(groups.values(), reverse=True) + [0]
    margin = freq[0] / 5 - freq[1] / 5
    ref = GOLD[task][uid]["reviewed"] if task in FIN else q["y_true"]
    a = derivation_missing(calls[0]["texts"][0], 1 if role == "qwen" else 2) if task in FIN else 0
    ma, mb = q["mask_A"], q["mask_B"]
    e, a, b = loss(task, uid, main, ref, ma, mb, a)
    return dict(
        task=task,
        role=role,
        id=uid,
        pred=main,
        samples=samples,
        votes=votes,
        margin=margin,
        reference=ref,
        correct=1 - e,
        E=e,
        A=a,
        B=b,
        mask_A=ma,
        mask_B=mb,
        missing=missing,
        tok_in=calls[0]["tok_in"],
        tok_out=calls[0]["tok_out"],
        sampling_in=sum(c["tok_in"] for c in calls[1:]),
        sampling_out=sum(c["tok_out"] for c in calls[1:]),
    )


def rebuild():
    with tarfile.open(QA / "inputs.tar.gz") as arc:
        questions = {
            t: list(map(json.loads, arc.extractfile(f"data/l0_datasets/{t}.jsonl"))) for t in TASKS
        }
    OUT.mkdir(exist_ok=True)
    summary = []
    for prompt in ("P0", "P1", "P2"):
        failures = {}
        with tarfile.open(QA / f"{prompt}.tar.gz") as arc:
            for f in arc.getmembers():
                if f.name.endswith(".failures.jsonl"):
                    task, role = Path(f.name).name.split("__")[:2]
                    failures[task, role] = safety_refusals(
                        task, map(json.loads, arc.extractfile(f))
                    )
            for f in arc.getmembers():
                if not f.name.endswith(".parts.jsonl"):
                    continue
                task, role = Path(f.name).name.split("__")[:2]
                if prompt != "P0" and role == "swap":
                    continue
                last = {
                    (p["id"], p["part"]): p["response"] for p in map(json.loads, arc.extractfile(f))
                }
                rows = [
                    reviewed(task, role, q, last, failures.get((task, role), ()))
                    for q in questions[task]
                ]
                write(OUT / f"{prompt}__{task}__{role}.jsonl", rows)
                record = dict(
                    prompt=prompt,
                    task=task,
                    role=role,
                    positions=len(rows),
                    missing=sum(r["missing"] for r in rows),
                    correct=sum(r["correct"] for r in rows),
                )
                summary.append(record)
                print(record, flush=True)
    with (OUT / "index.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary[0])
        writer.writeheader()
        writer.writerows(summary)


SETTINGS = {
    "P0": ("Primary", "P0"),
    "S1": ("SwapS1", "P0"),
    "S2": ("SwapS2", "P0"),
    "P1": ("Primary", "P1"),
    "P2": ("Primary", "P2"),
}


def inputs(setting, task, grading_mode="reviewed"):
    pair, prompt = SETTINGS[setting]
    roles = PAIRS[pair]
    stages, gaps = [], []
    for role in roles:
        rows = read(OUT / f"{prompt}__{task}__{role}.jsonl")
        stage = {}
        for r in rows:
            uid = r["id"]
            r["y_true"] = r["reference"]
            r["score"] = r["votes"] / SAMPLES
            if grading_mode != "reviewed":
                r["y_true"] = GOLD[task][uid][grading_mode]
                r["E"], r["A"], r["B"] = loss(
                    task, uid, r["pred"], r["y_true"], r["mask_A"], r["mask_B"], r["A"]
                )
            stage[uid] = r
        stages.append(stage)
        gaps.append([r["margin"] for r in rows])
        assert list(stage) == list(stages[0]) and len(stage) == TASKS[task][0]
    x = batch(task, assemble(task, rows, *stages))
    keys = x.equivalence()
    assert (x.loss <= x.g[:, None]).all()
    for i in range(1, x.M):
        for j in range(i + 1, x.M + 1):
            eq = keys[:, i] == keys[:, j]
            assert np.array_equal(x.loss[eq, i], x.loss[eq, j])
    rates = grading("prices")[roles[-1]]
    usage = x.tok[:, -1] + np.array([[r["sampling_in"], r["sampling_out"]] for r in rows])
    usd = usage @ np.array([rates["in"], rates["out"]]) / 1000
    x.margin = np.array(gaps).T
    return x, x.margin, usd
