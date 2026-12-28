"""Freeze public splits or import an independently prepared label-blind context snapshot."""
import argparse
import json
import re
import urllib.request
from pathlib import Path
import _env
import numpy as np
from tools.cache import dumps, read, save, write
from src.scoring import CLASSES, CODES, FIN, TASKS, masks, number, yesno


def download(url, path):
    if not path.exists():
        with urllib.request.urlopen(url, timeout=180) as f:
            save(path, f.read().decode())
    return path.read_text(encoding="utf-8")


def rank(question, docs, k):
    from rank_bm25 import BM25Okapi
    def words(s):
        return re.findall(r"\w+", s.lower()) or ["_"]
    bm = BM25Okapi([words(s) for s in docs])
    idx = np.argsort(-bm.get_scores(words(question)), kind="stable")[:k]
    return "\n".join(docs[i] for i in idx)


def item(uid, text, gold, c1="", c2=""):
    return dict(id=str(uid), text=text, y_true=gold, context_1=c1, context_2=c2)


def finqa(r):
    q = r["qa"]["question"]
    table = [" | ".join(map(str, line)) for line in r["table"]]
    lines = [v for v in r["pre_text"]+table[1:]+r["post_text"] if v.strip()]
    full = "\n".join(r["pre_text"]+table+r["post_text"])
    return item(r["id"], q, str(r["qa"]["exe_ans"]), table[0]+"\n"+rank(q, lines, 8), full)


def demo(row, out1, out2):
    return dict(id=row["id"], split="train", input=row["context_1"]+"\n"+row["text"],
                input_2=row["context_2"]+"\n"+row["text"], output_1=out1, output_2=out2)


def hotpot(r):
    c = r["context"]
    docs = [title+": "+" ".join(sentences)
            for title, sentences in zip(c["title"], c["sentences"], strict=True)]
    return item(r["id"], r["question"], r["answer"], rank(r["question"], docs, 2), "\n".join(docs))


def public(task, folder, p2):
    examples = []
    if task == "FinQA":
        url = "https://raw.githubusercontent.com/czyssrs/FinQA/main/dataset/"
        rows = [finqa(r) for r in json.loads(download(url+"test.json", folder/"finqa.json"))]
        if p2:
            for r in json.loads(download(url+"train.json", folder/"train.json")):
                match = re.fullmatch(r"subtract\(([\d.]+), ([\d.]+)\)", r["qa"]["program"])
                if match:
                    expr = f"{match[1]} - {match[2]}"
                    ans = f"<ans>{r['qa']['exe_ans']}</ans>"
                    examples.append(demo(finqa(r), f"<prog>{expr}</prog> {ans}", f"{expr} = {ans}"))
                if len(examples) == 2:
                    break
        return rows, examples
    if task == "FinanceBench":
        rows = []
        raw = download("https://raw.githubusercontent.com/patronus-ai/financebench/main/"
                       "data/financebench_open_source.jsonl", folder/"finb.jsonl")
        for r in map(json.loads, raw.splitlines()):
            q = r["question"]
            pages = list(dict.fromkeys(e.get("evidence_text_full_page") or e["evidence_text"]
                                       for e in r["evidence"]))
            full = "\n".join(pages)
            lines = [s for s in full.splitlines() if s.strip()]
            rows.append(item(r["financebench_id"], q, r["answer"], rank(q, lines, 12), full))
        return rows, examples


    from datasets import load_dataset
    rng = np.random.default_rng(2026)
    if task == "HotpotQA":
        ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
        rows = [hotpot(ds[int(j)]) for j in rng.permutation(len(ds))[:1000]]
        if p2:
            train = load_dataset("hotpotqa/hotpot_qa", "distractor", split="train", streaming=True)
            for r in train.take(2):
                ans = f"<ans>{r['answer']}</ans>"
                examples.append(demo(hotpot(r), ans, ans))
        return rows, examples
    if task == "SST-2":
        ds = load_dataset("nyu-mll/glue", "sst2")
        split, field = "validation", "sentence"
        ids = np.arange(len(ds[split]))
    else:
        ds = load_dataset("fancyzhx/ag_news")
        split, field = "test", "text"
        labels = np.asarray(ds[split]["label"])
        ids = np.concatenate([rng.permutation(np.flatnonzero(labels == c))[:250] for c in range(4)])
        rng.shuffle(ids)
    rows = []
    for j in ids:
        r = ds[split][int(j)]
        rows.append(item(f"{split}-{j}", r[field], CLASSES[task][r["label"]]))
    examples = []
    seen = {row["text"] for row in rows}
    for i, r in enumerate(ds["train"]):
        if r[field] in seen:
            continue
        seen.add(r[field])
        label = list(CODES[task])[r["label"]]
        output = dumps({"label": label})
        examples.append(dict(id=f"train-{i}", split="train", input=r[field],
                             output_1=output, output_2=output))
        if len(examples) == 5:
            break
    return rows, examples


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--p2", action="store_true", help="Also prepare QA training demonstrations")
    ap.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    ap.add_argument("--from-dir", type=Path, help="Read Task.jsonl instead of public sources")
    ap.add_argument("--examples", type=Path, help="Task.jsonl training demonstrations")
    ap.add_argument("--numeric-gold", type=Path, help="Task -> id -> canonical scalar JSON")
    args = ap.parse_args()
    gold = json.loads(args.numeric_gold.read_text(encoding="utf-8")) if args.numeric_gold else {}
    folder = args.root/"data/l0_datasets"
    for task in args.tasks:
        if args.from_dir:
            rows, examples = read(args.from_dir/f"{task}.jsonl"), []
        else:
            rows, examples = public(task, args.root/"data/raw", args.p2)
        if args.examples and (args.examples/f"{task}.jsonl").exists():
            examples = read(args.examples/f"{task}.jsonl")
        ids = {r["id"] for r in rows}
        if len(ids) != TASKS[task][0] or len(ids) != len(rows):
            raise ValueError(f"Wrong size for {task}")
        if set(gold.get(task, {})) - ids:
            raise ValueError("Unknown gold override ID")
        unresolved = []
        for r in rows:
            if not isinstance(r["id"], str):
                raise ValueError("IDs must be strings")
            for stage in (1, 2):
                ctx = r.setdefault(f"context_{stage}", "")
                if task not in CLASSES and not ctx:
                    raise ValueError("Missing frozen context")
            if task in FIN:
                r["original_gold"] = r["y_true"]
                r["y_true"] = gold.get(task, {}).get(r["id"], r["original_gold"])
                if number(r["y_true"]) is None and not yesno(r["y_true"]):
                    unresolved.append(r["id"])
            r["mask_A"], r["mask_B"] = masks(task, r["text"], r["context_2"])
        if unresolved:
            print(f"WARNING {task}: {len(unresolved)} non-scalar references. Literal grading "
                  "will charge E=1 on every route. See data/l0_datasets/<task>.non_scalar.json.")
        path = folder/f"{task}.jsonl"
        write(path, rows)
        demo_path = folder/f"{task}.examples.jsonl"
        if examples or not demo_path.exists():
            write(demo_path, examples)
        save(folder/f"{task}.non_scalar.json", dumps(unresolved))
        print(task, len(rows), "examples", len(read(demo_path)), path, flush=True)


if __name__ == "__main__":
    main()
