"""Blind annotation packs and stratified, inverse-probability weighted agreement."""
import argparse
import csv
import json
from pathlib import Path
import _env
import numpy as np
from tools.cache import dumps, index, l1_path, save, read
from src.scoring import TASKS, CLASSES, FIN, bonus
import io


def csv_string(rows):
    out = io.StringIO()
    keys = list(dict.fromkeys(k for row in rows for k in row))
    writer = csv.DictWriter(out, keys, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()

FIELDS = ("E1", "E2", "A1", "A2", "B1", "B2", "e")
FIN_TAGS = tuple(f"{name}_{j}" for j in (1, 2) for name in
                 ("wrong_numerator", "wrong_denominator", "wrong_unit", "wrong_period",
                  "arithmetic_present", "arithmetic_correct"))


def export(args):
    rng = np.random.default_rng(2026)
    pack, key = [], []
    for task, (N, _) in TASKS.items():
        base = read(args.root/"data/l0_datasets"/f"{task}.jsonl")
        a, b = [index(read(l1_path(args.root, task, role, model, args.prompt)))
                for role, model in (("qwen", args.left), ("terra", args.right))]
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
                pair = [a[uid], b[uid]]
                e = bonus(task, pair[0]["pred"], pair[1]["pred"])
                if flip:
                    pair.reverse()
                items = [v["pred" if task in CLASSES else "raw_output"] for v in pair]
                auto = [v[c] for c in "EAB" for v in pair]+[e]
                code = rng.bytes(10).hex()
                key.append(dict(id=code, source=uid, task=task, stratum=j, flipped=flip,
                                auto=auto, weight=float(sizes[j]/counts[j])))
                pack.append(dict(id=code, task=task, question=row["text"], context=row["context_2"],
                                 reference=row.get("original_gold", row["y_true"]),
                                 output_1=items[0], output_2=items[1],
                                 **{field: "" for field in FIELDS + (FIN_TAGS if task in FIN else ())}))
    save(args.out/"private_key.json", dumps(key))
    for tag in ("A", "B"):
        save(args.out/f"annotator_{tag}.csv", csv_string([pack[i] for i in rng.permutation(len(pack))]))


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
    for p in [args.a, args.b]+([args.adjudicated] if args.adjudicated else []):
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
        if args.adjudicated:
            auto = np.array([k["auto"] for k in selected])
            wrong = auto != data[2]
            flipped = np.array([k["flipped"] for k in selected])
            wrong[flipped] = wrong[flipped][:, [1, 0, 3, 2, 5, 4, 6]]
            errors = np.average(wrong, axis=0, weights=weights)
            row.update({"error_"+k: float(v) for k, v in zip(FIELDS, errors)})
            data = data[:2]
        for label, sl in zip(("E", "A", "B", "e"), (slice(0, 2), slice(2, 4), slice(4, 6), slice(6, 7))):
            vals = data[:, :, sl]
            row["κ_"+label], row["AC1_"+label] = agreement(
                *vals.reshape(2, -1), np.repeat(weights, vals.shape[2]))
        row["AC1"] = agreement(*data.reshape(2, -1), np.repeat(weights, 7))[1]
        result.append(row)
    save(args.out/"agreement.json", dumps(result))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    e = sub.add_parser("export")
    e.add_argument("--root", type=Path, default=Path("."))
    e.add_argument("--left", default="qwen3.5-4b")
    e.add_argument("--right", default="gpt-6.1-terra")
    e.add_argument("--prompt", default="P0")
    s = sub.add_parser("score")
    s.add_argument("--adjudicated", type=Path, help="Resolved labels in blind pack order")
    for flag in ("key", "a", "b"):
        s.add_argument("--"+flag, type=Path, required=True)
    for op in (e, s):
        op.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    (export if args.mode == "export" else score)(args)


if __name__ == "__main__":
    main()
