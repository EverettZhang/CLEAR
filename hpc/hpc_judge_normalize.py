"""Reference-only dual/triple LLM-judge normalization for FinanceBench.

Strictly leak-free: judges see ONLY (question, original_gold) and NEVER any model
predictions, routes, masks, or scores.
Categories match paper/appendix/protocol.tex:
  - literal_scalar: already a standalone number or yes/no
  - embedded_scalar: unambiguous single scalar or yes/no embedded in text that
    FULLY answers the question (e.g. 'AES converted inventory 9.5 times' -> '9.5',
    'No. The quick ratio was 0.96...' -> 'no' for a yes/no question)
  - explanation_or_multi: requires explanation, multiple numbers, or non-scalar text

Writes:
  - --out-json: {"FinanceBench": {id: normalized_scalar}} (only agreed entries)
  - --out-log: full JSONL audit trail with every judge's raw response and votes
"""
import argparse
import json
import os
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from openai import OpenAI

ROOT = Path.cwd()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.scoring import number, yesno

SYSTEM_PROMPT = """You are a strict financial QA reference-normalization judge.
You are given ONLY a question and its official reference answer (never any model prediction).
Classify the reference answer into EXACTLY ONE category:
1. "literal_scalar": The reference is already a standalone single numeric value (with optional currency/unit/%) or standalone "yes"/"no".
2. "embedded_scalar": The reference is a sentence containing an UNAMBIGUOUS single numeric scalar or leading "yes"/"no" that FULLY answers the question.
   - If the question is a yes/no question (e.g., "Is...", "Does...", "Was...", "Has...", "Did...") and the reference clearly states Yes or No (even followed by explanation), set category="embedded_scalar" and value="yes" or "no".
   - If the question asks for a single number/amount/ratio/percentage and one value in the reference directly answers it, extract ONLY that exact number preserving % and writing out "million"/"billion" instead of abbreviations like "mn"/"bn" (e.g. "9.5" or "2.73%" or "-1.7%" or "$2,018 million").
   - A number cited merely as supporting evidence for *why* something changed does NOT qualify.
3. "explanation_or_multi": The reference requires qualitative explanation, lists multiple items/entities/numbers, or does not have one unambiguous scalar/yes-no answer. Set value=null.

Respond ONLY with valid JSON:
{"category": "literal_scalar"|"embedded_scalar"|"explanation_or_multi", "value": "<extracted string or null>", "reason": "<one short sentence>"}"""


def parse_json_obj(text):
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    if m:
        text = m.group(1)
    else:
        a, b = text.find("{"), text.rfind("}")
        if a >= 0 and b > a:
            text = text[a : b + 1]
    obj = json.loads(text)
    cat = str(obj.get("category", "")).strip()
    if cat not in ("literal_scalar", "embedded_scalar", "explanation_or_multi"):
        raise ValueError(f"Invalid category: {cat!r}")
    val = obj.get("value")
    if cat == "explanation_or_multi":
        val = None
    elif val is not None:
        val = str(val).strip()
    return {"category": cat, "value": val, "reason": str(obj.get("reason", ""))[:200]}


def canonical_extracted(val):
    if val is None:
        return None
    yb = yesno(val)
    if yb is not None:
        return yb
    num = number(val)
    if num is not None:
        # Normalize decimal representation for exact agreement comparison
        return str(num.normalize())
    return None


def split_model_effort(spec, default_effort="medium"):
    if "@" in spec:
        m, e = spec.split("@", 1)
        return m, e
    return spec, default_effort


def judge_one(client, model_spec, row, retries=4):
    model, effort = split_model_effort(model_spec)
    role_sys = "developer" if model.startswith("gpt-6") else "system"
    msg = [
        {"role": role_sys, "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Question:\n{row['text']}\n\nReference answer:\n{row.get('original_gold', row['y_true'])}",
        },
    ]
    kw = dict(model=model, messages=msg, temperature=0.0, max_tokens=512)
    if model.startswith("gpt-6"):
        kw.pop("max_tokens")
        kw["max_completion_tokens"] = 1024 if effort != "xhigh" else 4096
        kw["reasoning_effort"] = effort
    if "deepseek" in model:
        kw["extra_body"] = {"thinking": {"type": "enabled" if effort == "high" else "disabled"}}
    if any(k in model for k in ("gpt-", "deepseek", "glm", "kimi", "MiniMax")):
        kw["response_format"] = {"type": "json_object"}

    last_err = None
    for attempt in range(retries + 1):
        try:
            res = client.chat.completions.create(**kw)
            raw = res.choices[0].message.content or ""
            parsed = parse_json_obj(raw)
            parsed["canon"] = canonical_extracted(parsed["value"])
            parsed["raw"] = raw
            return parsed
        except Exception as exc:
            last_err = exc
            status = getattr(exc, "status_code", None)
            print(f"  [err] {model_spec} {row['id']} status={status} attempt={attempt}: {str(exc)[:120]}", flush=True)
            # Fallback once without response_format if provider rejects it
            if "response_format" in kw and (status == 400 or "response_format" in str(exc).lower()):
                kw.pop("response_format", None)
                continue
            if status == 400:
                break
            if attempt < retries:
                time.sleep(min(20.0, (2 ** attempt) * 1.0) + random.uniform(0, 0.5))
    return {"error": f"{type(last_err).__name__}:{str(last_err)[:200]}", "category": None, "value": None, "canon": None}


def run_judge(client, model, rows, workers):
    out = {}
    with ThreadPoolExecutor(workers) as pool:
        futs = {pool.submit(judge_one, client, model, r): r["id"] for r in rows}
        for i, fut in enumerate(as_completed(futs), 1):
            uid = futs[fut]
            out[uid] = fut.result()
            if i % 30 == 0 or i == len(rows):
                print(f"  [{model}] {i}/{len(rows)}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--l0", type=Path, default=Path("data/l0_datasets/FinanceBench.jsonl"))
    ap.add_argument("--judges", nargs=2, default=["deepseek-v4.1-flash", "gpt-6.1-terra@medium"])
    ap.add_argument("--tiebreaker", default="gpt-6.1-terra@xhigh")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out-json", type=Path, default=Path("data/normalized.json"))
    ap.add_argument("--out-log", type=Path, default=Path("data/normalized_judges.jsonl"))
    args = ap.parse_args()

    client = OpenAI(
        api_key=os.environ["OPENAI_API_KEY"].strip(),
        base_url=os.environ["OPENAI_BASE_URL"].strip(),
        max_retries=0,
        timeout=300,
    )
    rows = [json.loads(l) for l in args.l0.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"Loaded {len(rows)} FinanceBench items. Judges={args.judges}, Tiebreaker={args.tiebreaker}", flush=True)

    ja, jb = args.judges
    res_a = run_judge(client, ja, rows, args.workers)
    res_b = run_judge(client, jb, rows, args.workers)

    disagree_rows = []
    for r in rows:
        uid = r["id"]
        a, b = res_a[uid], res_b[uid]
        if a.get("canon") != b.get("canon") or a.get("category") != b.get("category"):
            if a.get("canon") is not None or b.get("canon") is not None:
                disagree_rows.append(r)

    res_c = {}
    if args.tiebreaker and disagree_rows:
        print(f"Running tiebreaker {args.tiebreaker} on {len(disagree_rows)} disagreements...", flush=True)
        res_c = run_judge(client, args.tiebreaker, disagree_rows, args.workers)

    normalized = {}
    audit_lines = []
    stats = dict(agree_both_scalar=0, agree_both_nonscalar=0, tiebreak_scalar=0, tiebreak_nonscalar=0, unresolved=0)
    for r in rows:
        uid = r["id"]
        orig = r.get("original_gold", r["y_true"])
        # Preserve already-literal scalars/yes-no deterministically without overriding
        orig_canon = canonical_extracted(orig)
        a, b, c = res_a[uid], res_b[uid], res_c.get(uid)
        final_val = None
        source = "none"

        if orig_canon is not None:
            final_val = orig
            source = "original_literal"
        elif a.get("canon") == b.get("canon") and a.get("canon") is not None:
            final_val = a["value"]
            source = "agree_dual_judge"
            stats["agree_both_scalar"] += 1
        elif a.get("canon") is None and b.get("canon") is None and a.get("category") == b.get("category") == "explanation_or_multi":
            source = "agree_nonscalar"
            stats["agree_both_nonscalar"] += 1
        elif c is not None and "error" not in c:
            votes = [v for v in (a, b, c) if "error" not in v]
            canons = [v.get("canon") for v in votes]
            # Majority vote (>=2 of 3)
            matched = [cn for cn in set(canons) if canons.count(cn) >= 2]
            if len(matched) == 1:
                win = matched[0]
                if win is not None:
                    final_val = next(v["value"] for v in votes if v.get("canon") == win)
                    source = "majority_3_judges"
                    stats["tiebreak_scalar"] += 1
                else:
                    source = "majority_nonscalar"
                    stats["tiebreak_nonscalar"] += 1
            else:
                stats["unresolved"] += 1
                source = "unresolved_keep_original"
        else:
            stats["unresolved"] += 1
            source = "unresolved_keep_original"

        if final_val is not None:
            normalized[uid] = final_val
        audit_lines.append(json.dumps({
            "id": uid,
            "original_gold": orig,
            "orig_canon": orig_canon,
            "judge_a": {ja: a},
            "judge_b": {jb: b},
            "judge_c": {args.tiebreaker: c} if c is not None else None,
            "final_value": final_val,
            "source": source,
        }, ensure_ascii=False))

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps({"FinanceBench": normalized}, indent=2, ensure_ascii=False), encoding="utf-8")
    args.out_log.write_text("\n".join(audit_lines) + "\n", encoding="utf-8")

    # Compute judge A vs B agreement on non-literal items (97 items)
    nl = [r["id"] for r in rows if canonical_extracted(r.get("original_gold", r["y_true"])) is None]
    agree_canon = sum(1 for uid in nl if res_a[uid].get("canon") == res_b[uid].get("canon"))
    agree_cat = sum(1 for uid in nl if res_a[uid].get("category") == res_b[uid].get("category"))
    print(f"=== NORMALIZATION COMPLETE ===")
    print(f"  total={len(rows)} literal={len(rows)-len(nl)} non_literal={len(nl)}")
    print(f"  normalized_total={len(normalized)} (added {len(normalized)-(len(rows)-len(nl))} embedded scalars/yes-no)")
    print(f"  dual_judge_agree on non-literal: category={agree_cat}/{len(nl)} ({agree_cat/max(1,len(nl)):.1%}), canon={agree_canon}/{len(nl)} ({agree_canon/max(1,len(nl)):.1%})")
    print(f"  stats={stats}")
    print(f"  saved: {args.out_json}, {args.out_log}")


if __name__ == "__main__":
    main()
