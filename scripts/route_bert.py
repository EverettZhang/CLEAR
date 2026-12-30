"""RouteLLM BERTRouter, using routellm/bert_gpt4_augmented on user questions."""
import argparse
import csv
import json
import tarfile
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("--smoke", action="store_true")
args = parser.parse_args()
torch.set_num_threads(6)
torch.manual_seed(2027)
path = root / "runtime/routellm-bert"
tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
model = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True).cpu().eval()


@torch.inference_mode()
def scores(texts):
    # lm-sys/RouteLLM, routers.py::BERTRouter.calculate_strong_win_rate
    x = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=512)
    z = model(**x).logits.numpy()
    v = np.exp(z - z.max(axis=1, keepdims=True))
    p = v / v.sum(axis=1, keepdims=True)
    return 1 - p[:, 1:].sum(axis=1)


rows = []
with tarfile.open(root / "artifacts/qa/inputs.tar.gz") as arc:
    for task in ("FinQA", "FinanceBench", "HotpotQA", "SST-2", "AGNews"):
        data = map(json.loads, arc.extractfile(f"data/l0_datasets/{task}.jsonl"))
        rows.extend((task, d["id"], d["text"]) for d in data)
if args.smoke:
    text = [rows[i][2] for i in (0, 1150, 1300, 2300, 3200)]
    batched = scores(text)
    single = np.array([scores([q])[0] for q in text])
    print("five tasks", batched, "max difference vs single", abs(batched - single).max())
    np.testing.assert_allclose(batched, single, atol=1e-5)
else:
    out = root / "results/baseline_rows/03"
    out.mkdir(parents=True, exist_ok=True)
    rows.sort(key=lambda r: len(r[2]))
    start = perf_counter()
    with (out / "scores.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["task", "id", "strong_win_rate"])
        for i in range(0, len(rows), 16):
            part = rows[i:i + 16]
            p = scores([r[2] for r in part])
            writer.writerows((t, uid, float(v)) for (t, uid, _), v in zip(part, p))
            if i % 320 == 0 or i + 16 >= len(rows):
                f.flush()
                print(i + len(part), "/", len(rows), round(perf_counter() - start, 1), "s", flush=True)
