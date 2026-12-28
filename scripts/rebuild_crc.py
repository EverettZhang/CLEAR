"""Offline rebuild from released response journals under three reference protocols."""
import argparse
import json
import tarfile
from pathlib import Path
import _env
from tools.cache import (assemble, check_losses, dumps, from_parts, PAIRS, path_for, safety_refusals,
                         save, write)
from src.scoring import FIN, TASKS, grade, number, ok, yesno, masks

CODE = Path(__file__).resolve().parents[1]
OUT = CODE/"results/crc_fixed"


def update_gold(task, data, changes):
    result = []
    for src in data:
        row = src.copy()
        if row["id"] in changes:
            row["y_true"] = changes[row["id"]]
            for j in ("1", "2", "3"):
                if "pred_"+j in row:
                    row["E"+j], row["A"+j], row["B"+j] = grade(
                        task, row["pred_"+j], row["y_true"], row["mask_A"], row["mask_B"], row["A"+j])
        result.append(row)
    return result


def rebuild(qa, raw, out, variants):
    with tarfile.open(qa/"inputs.tar.gz") as ar:
        def lines(f):
            return list(map(json.loads, ar.extractfile("data/"+f)))
        rows = {t: lines(f"l0_datasets/{t}.jsonl") for t in TASKS}
        judges = lines("normalized_judges.jsonl")
        prices = json.load(ar.extractfile("data/prices.json"))
    numeric = {t: {} for t in TASKS}
    # Restore ratio units only if the source percentage corroborates the execution scale.
    for item in json.loads(raw.read_text(encoding="utf-8")):
        q = item["qa"]
        text, val = str(q["answer"]), q["exe_ans"]
        if ("%" in text and number(text) is not None and not ok(text, val)
                and ok(text.replace("%", ""), val)):
            numeric["FinQA"][item["id"]] = str(number(val)/100)
    agreed = {v["id"]: v["final_value"] for v in judges if v["source"] == "agree_dual_judge"}
    numeric["FinanceBench"] = {i: v for i, v in agreed.items() if number(v) is not None}
    protocols = {"original": {t: {} for t in TASKS}, "numeric": numeric,
                 "extended": dict(numeric, FinanceBench=agreed)}
    for t, group in rows.items():
        assert len(group) == len({v["id"] for v in group}) == TASKS[t][0]
        assert all(masks(t, v["text"], v["context_2"]) == (v["mask_A"], v["mask_B"]) for v in group)
    for name, changes in protocols.items():
        save(out/name/"overrides.json", dumps({t: changes[t] for t in FIN}))
        for t in FIN:
            unresolved = []
            for row in rows[t]:
                val = changes[t].get(row["id"], row["y_true"])
                if number(val) is None and not yesno(val):
                    unresolved.append(row["id"])
            save(out/name/(t+".unresolved.json"), dumps(unresolved))
            print(name, t, "changed", len(changes[t]), "unresolved", len(unresolved))
    save(out/"normalized_delta.json", dumps({"FinanceBench": numeric["FinanceBench"]}))
    for pv in variants:
        stages, failures = {}, {}
        meta = {"models": {}, "sampling": {}, "prices_per_million": prices}
        with tarfile.open(qa/(pv+".tar.gz")) as ar:
            for f in ar:
                if not f.name.endswith((".failures.jsonl", ".parts.jsonl")):
                    continue
                t, role, model, *_ = Path(f.name).name.split("__")
                if role == "swap" and pv != "P0":
                    continue
                parts = map(json.loads, ar.extractfile(f))
                if f.name.endswith(".failures.jsonl"):
                    failures[t, role] = safety_refusals(t, parts)
                    continue
                stage = from_parts(t, role, rows[t], parts, failures.get((t, role), ()))
                stages[t, role] = stage
                meta["models"][t+"/"+role] = model
                meta["sampling"][t+"/"+role] = [[stage[z["id"]][k] for k in
                    ("sampling_in", "sampling_out")] for z in rows[t]]
                print(pv, t, role, len(stage), "correct", sum(1-v["E"] for v in stage.values()),
                      "refused", sum(v.get("api_refused_safety_400", False) for v in stage.values()), flush=True)
        for name, changes in protocols.items():
            folder = out/name/"data/cascades"
            save(folder/("pricing_and_meta.json" if pv == "P0" else f"meta_{pv}.json"), dumps(meta))
            for t in TASKS:
                if t == "FinanceBench" and pv == "P2":
                    continue
                for pair, roles in PAIRS.items():
                    if pv != "P0" and pair != "Primary":
                        continue
                    data = assemble(t, rows[t], *(stages[t, role] for role in roles))
                    if changes[t]:
                        data = update_gold(t, data, changes[t])
                    check_losses(t, data)
                    write(path_for(folder, t, pair, pv), data)
        print(pv, "all equivalence, mask and joint checks passed", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--qa", type=Path, default=CODE/"artifacts/qa")
    ap.add_argument("--finqa", type=Path, default=CODE/"artifacts/qa/finqa_percent.json",
                    help="The reviewed 19 source rows or the complete raw FinQA test JSON")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--prompts", nargs="+", default=["P0", "P1", "P2"])
    args = ap.parse_args()
    rebuild(args.qa, args.finqa, args.out, args.prompts)
