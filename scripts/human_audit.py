"""Blind annotation packs and stratified, inverse-probability weighted agreement."""
import argparse
import csv
import json
from pathlib import Path
import _env
import numpy as np
from src.cache import TASKS, dumps, index, pin, read
from report import csv_string

FIELDS = ("E1", "E2", "A1", "A2", "B1", "B2", "e")


def export(args):
    rng = np.random.default_rng(2026)
    pack, key = [], []
    for task, (N, _) in TASKS.items():
        base = read(args.root/"data/l0_datasets"/f"{task}.jsonl")
        a, b = [index(read(args.root/"data/l1_cache"/f"{task}__{model}__{args.prompt}.jsonl"))
                for model in (args.left, args.right)]
        if not (len(base) == N and index(base).keys() == a.keys() == b.keys()):
            raise ValueError("Incomplete or misaligned input")
        bins = [[] for _ in range(4)]
        for row in base:
            uid = row["id"]
            if not row["y_true"] == a[uid]["y_true"] == b[uid]["y_true"]:
                raise ValueError("Gold mismatch")
            bins[2*a[uid]["E"]+b[uid]["E"]].append(row)
        sizes = np.array(list(map(len, bins)))
        counts = np.zeros(4, int)
        for _ in range(min(200, N)):
            j = np.argmin(np.where(counts < sizes, counts, N+1))
            counts[j] += 1
        for j, group in enumerate(bins):
            for i in rng.permutation(len(group))[:counts[j]]:
                row = group[i]
                uid = row["id"]
                flip = bool(rng.integers(2))
                items = [a[uid]["raw_output"], b[uid]["raw_output"]]
                if flip:
                    items.reverse()
                code = rng.bytes(10).hex()
                key.append(dict(id=code, source=uid, task=task, stratum=j, flipped=flip,
                                weight=float(sizes[j]/counts[j])))
                pack.append(dict(id=code, task=task, question=row["text"], context=row["context_2"],
                                 reference=row.get("original_gold", row["y_true"]),
                                 output_1=items[0], output_2=items[1],
                                 **{field: "" for field in FIELDS}))
    pin(args.out/"private_key.json", dumps(key))
    for tag in ("A", "B"):
        pin(args.out/f"annotator_{tag}.csv", csv_string([pack[i] for i in rng.permutation(len(pack))]))


def agreement(a, b, w):
    observed = np.average(a == b, weights=w)
    p, q = np.average(a, weights=w), np.average(b, weights=w)
    kappa_chance = p*q+(1-p)*(1-q)
    ac_chance = 2*((p+q)/2)*(1-(p+q)/2)
    return [round(float((observed-c)/(1-c)), 4) if c < 1 else "undefined"
            for c in (kappa_chance, ac_chance)]


def score(args):
    key = json.loads(args.key.read_text(encoding="utf-8"))
    raters = []
    for p in (args.a, args.b):
        with p.open(encoding="utf-8-sig", newline="") as f:
            rows = index(list(csv.DictReader(f)))
        if rows.keys() != index(key).keys():
            raise ValueError("Rating IDs differ from the blind pack")
        raters.append(rows)
    result = []
    for task in TASKS:
        selected = [k for k in key if k["task"] == task]
        weights = np.array([k["weight"] for k in selected])
        data = np.array([[[int(rows[k["id"]][f]) for f in FIELDS] for k in selected]
                         for rows in raters])
        if not np.isin(data, [0, 1]).all():
            raise ValueError("Judgments must be 0 or 1")
        row = dict(Task=task, n=len(selected))
        for label, sl in zip(("E", "A", "B", "e"), (slice(0, 2), slice(2, 4), slice(4, 6), slice(6, 7))):
            vals = data[:, :, sl]
            row["κ_"+label], row["AC1_"+label] = agreement(
                *vals.reshape(2, -1), np.repeat(weights, vals.shape[2]))
        row["AC1"] = agreement(*data.reshape(2, -1), np.repeat(weights, 7))[1]
        result.append(row)
    pin(args.out/"agreement.json", dumps(result))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    e = sub.add_parser("export")
    e.add_argument("--root", type=Path, required=True)
    e.add_argument("--left", default="qwen3.5-4b")
    e.add_argument("--right", default="gpt-6.1-terra")
    e.add_argument("--prompt", default="P0")
    s = sub.add_parser("score")
    for flag in ("key", "a", "b"):
        s.add_argument("--"+flag, type=Path, required=True)
    for op in (e, s):
        op.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    (export if args.mode == "export" else score)(args)


if __name__ == "__main__":
    main()
