"""Luna review of CLEAR FinQA P0 primary answers and five samples."""
import json
import re
import sys
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "src"))
import scoring as sc

CACHE = ROOT / "ccfa-workfiles/writing/clear/replay/data/l1_cache"
DATA = ROOT / "code/data/l0_datasets/FinQA.jsonl"
OUT = ROOT / "code/results/p0_luna/FinQA.jsonl"
PERCENT_REFS = ROOT / "code/artifacts/qa/finqa_percent.json"
FILES = {
    "qwen": "FinQA__qwen__qwen3.5-4b__P0.jsonl",
    "qwen27": "FinQA__qwen27__qwen3.5-27b__P0.jsonl",
    "terra": "FinQA__terra__gpt-6.1-terra__P0.jsonl",
}
ANS_RE = re.compile(r"<ans>((?:(?!<ans>).)*?)</ans>", re.I | re.S)


def norm_number(value):
    value = str(value).strip()
    value = re.sub(r"^(?:final\s+)?answer\s*(?:is|:|=)\s*", "", value, flags=re.I)
    value = re.sub(r"\s+(?:destinations?|per\s+continent)\s*$", "", value, flags=re.I)
    number = sc.number(value)
    if number is None:
        return ""
    if number == 0:
        return "0"
    return format(number.normalize(), "f")


# Reporting units in questions for which the answers explicitly show the conversion.
# Keep ambiguous unitless values on the original scale.
UNITS = {
    1: """FBHS/2017/page_83.pdf-1 AES/2010/page_227.pdf-4 AES/2001/page_85.pdf-2
          JPM/2008/page_117.pdf-1 JPM/2008/page_117.pdf-2 AMT/2016/page_49.pdf-2
          ETR/2017/page_143.pdf-3 AMT/2012/page_50.pdf-4 UNP/2009/page_42.pdf-1""",
    1000: """MRO/2013/page_19.pdf-1 AMT/2008/page_107.pdf-4 AWK/2012/page_117.pdf-1
             AWK/2012/page_117.pdf-3 DRE/2007/page_56.pdf-3 AMT/2016/page_125.pdf-3
             AMT/2016/page_125.pdf-1 DRE/2005/page_30.pdf-2 AMT/2014/page_149.pdf-2""",
    10**6: "AMT/2012/page_118.pdf-2",
    10**9: "JPM/2008/page_87.pdf-2 JPM/2015/page_137.pdf-1",
}
SCALE = {k: unit for unit, ids in UNITS.items() for k in ids.split()}
FACTORS = {'thousand': 1000, 'million': 10**6, 'billion': 10**9}


def read_answer(raw, uid):
    tags = ANS_RE.findall(raw)
    if not tags:
        # A closed program followed by a bare number, <-26>, or -2.91<ans>.
        m = re.search(r'</prog>\s*<?([+-]?\d+(?:\.\d+)?%?)>?(?:<ans>)?\s*$', raw, re.I)
        if not m:
            return ''
        value = m[1]
        if '%' not in value and re.search(r'(?:percent|rate|growth|change)\w*\s*=.*\*\s*100\b', raw, re.I):
            value += '%'
    else:
        value = tags[-1].strip()
    v = value.lower().replace('−', '-').replace('\\$', '$').replace('us$', '$')
    v = v.replace('33⅓%', '33.333333333333%')
    if sc.yesno_pred(v):
        return sc.yesno_pred(v)
    if re.search(r'cannot|not (?:determin|calcul|available|provided)|insufficient|missing|no (?:data|information)|^error|unavailable|not enough', v):
        return ''
    yn = re.match(r'^(yes|no)(?:[.,;:!—–-]|\s|$)', v)
    if yn:
        return yn[1]
    if v in ('true', 'false'):
        return 'yes' if v == 'true' else 'no'
    if uid in SCALE:
        if re.fullmatch(r'[+-]?[\d,.]+', v) and sc.number(v) is not None:
            # Recover units printed just before the final tag, even if the tag is bare.
            trace = raw.lower().split('<ans>')[-2] if tags else raw.lower()
            trace = trace.replace('\\text{', '').replace(',', '').replace('*', '')
            pairs = re.findall(r'([+-]?\d+(?:\.\d+)?)\s+(thousand|million|billion)\b', trace)
            for val, unit in reversed(pairs):
                if abs(sc.number(val)) == abs(sc.number(v)):
                    return str(sc.number(v) * FACTORS[unit] / SCALE[uid])
            if uid == 'AMT/2012/page_118.pdf-2' and 'in thousands' in trace:
                return str(sc.number(v) / 1000)
            if uid == 'MRO/2013/page_19.pdf-1' and 'to millions' in trace:
                return str(sc.number(v) * 1000)
            if uid == 'JPM/2008/page_87.pdf-2' and re.search(r'\b4700\s*-\s*3300\b|\*\s*1000\b', trace):
                return str(sc.number(v) / 1000)
        m = re.search(r'([+-]?)\$?([\d,]+(?:\.\d+)?)\s+(thousand|million|billion)\b', v)
        if m:
            n = sc.number(m[1] + m[2])
            if n is not None:
                if re.search('decreas|declin|lower', v):
                    n = -abs(n)
                return str(n * FACTORS[m[3]] / SCALE[uid])
    direct = norm_number(v)
    if direct:
        return direct
    m = re.search(r'([\d.]+)\s*:\s*([\d.]+)', v)
    if m and sc.number(m[1]) is not None and sc.number(m[2]):
        # Only an explicit ratio, not a time or a year/value pair.
        if m[2] == '1' or uid == 'VRTX/2006/page_111.pdf-3':
            return str(sc.number(m[1]) / sc.number(m[2]))
    m = re.match(r'^([+-]?\d*\.?\d+),? (?:or )?([\d.]+)%', v)
    if m and sc.ok(m[1], m[2] + '%'):
        return m[1]
    if uid in ('AMT/2006/page_104.pdf-4', 'BLK/2015/page_124.pdf-3', 'AMT/2012/page_118.pdf-4'):
        pct = re.findall(r'(\d+(?:\.\d+)?)%', v)
        if len(pct) == 1:
            return norm_number(pct[0] + '%')
    if uid == 'MAS/2012/page_26.pdf-1':
        m = re.search(r'([\d.]+)% (?:remain|of the .{0,50}remain)', v)
        if m:
            return norm_number(m[1] + '%')
    if uid == 'ABMD/2012/page_41.pdf-3' and (m := re.match(r'abiomed roi: ([\d.-]+%)', v)):
        return norm_number(m[1])
    if uid in ('C/2018/page_176.pdf-2', 'FIS/2016/page_31.pdf-3', 'AMT/2012/page_50.pdf-2',
               'EMR/2017/page_78.pdf-2', 'CE/2016/page_19.pdf-3', 'IP/2009/page_45.pdf-3'):
        m = re.search(r'([+-]?\$[\d,]+(?:\.\d+)?)', v)
        if m:
            n = sc.number(m[1])
            if n is not None:
                return str(-abs(n) if 'decreased by' in v else n)
    if uid == 'GPN/2013/page_87.pdf-4' and re.match(r'^\d{1,3},\d{3} share awards', v):
        return str(sc.number(v.split()[0]) / 1000)
    # A year qualifying a change is not an amount. Reject years inside refusals.
    body = re.sub(r"\b(?:in|during|for|as\s+of)\s+(?:19|20)\d{2}\b", " ", v)
    tokens = re.findall(r"(?<![\w.])[+-]?\$?[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:\s*%|\s+percentage points?)?", body)
    if len(tokens) == 1:
        n = sc.number(tokens[0])
        if n is not None:
            if re.search(r'\b(?:decreased|declined|dropped|fell|reduced|decrease)\s+by\b|\blower\b', v):
                n = -abs(n)
            return str(n)
    candidates = [norm_number(line) for line in v.splitlines() if line.strip()]
    if candidates and len(set(candidates)) == 1:
        return candidates[0]
    return ''


def main():
    questions = {}
    for line in DATA.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        questions[row["id"]] = row
    assert len(questions) == 1147
    percent_refs = {item["id"]: format(Decimal(str(item["qa"]["exe_ans"])) / 100, "f")
                    for item in json.loads(PERCENT_REFS.read_text(encoding="utf-8"))}

    output = []
    summary = {}
    for role, filename in FILES.items():
        rows = [json.loads(line) for line in (CACHE / filename).read_text(encoding="utf-8").splitlines()]
        assert len(rows) == 1147 and len({row["id"] for row in rows}) == 1147
        assert set(row["id"] for row in rows) == set(questions)
        blanks = 0
        main_blanks = 0
        for row in rows:
            q = questions[row["id"]]
            raw_answers = [row.get("raw_output", ""), *row.get("samples", [])]
            answers = [read_answer(raw, row["id"]) for raw in raw_answers]
            blanks += sum(answer == "" for answer in answers)
            main_blanks += int(answers[0] == "")
            gold = percent_refs.get(row["id"], norm_number(q["y_true"]))
            if gold == "":
                gold = sc.yesno_pred(q["y_true"]) or str(q["y_true"]).strip()
            reason = "按最终答案的方向、单位和数值读数，拒答或含义不明留空。"
            if row['id'] in SCALE:
                reason += f"明示单位按每单位 {SCALE[row['id']]} 换算。"
            if row["id"] in percent_refs:
                reason += "参考按 FinQA 百分数执行值换算为 scoring 标准小数。"
            output.append({"id": row["id"], "role": role, "answers": answers,
                           "gold": gold, "reason": reason})
        summary[role] = {"questions": len(rows), "main_blank": main_blanks,
                         "all_blank_slots": blanks}

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in output), encoding="utf-8")
    print(json.dumps({"output": str(OUT), "records": len(output), "by_role": summary}, ensure_ascii=False))


if __name__ == "__main__":
    main()
