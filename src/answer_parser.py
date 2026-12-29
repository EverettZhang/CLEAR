"""Reference-free reading shared by main responses and stochastic samples."""
import re
from decimal import Decimal

from .scoring import CLASSES, extract, number, yesno_pred

TAGS = re.compile(r"<ans>((?:(?!<ans>).)*?)</ans>", re.S | re.I)
UNITS = {"thousand": 1000, "million": 10**6, "billion": 10**9, "trillion": 10**12}
AMOUNT = re.compile(r"(?<![\w.])[+-]?[$€£]?[+-]?(?:\d{1,3}(?:,\d{3})+|\d+|\.\d+)"
                    r"(?:\.\d+)?(?:\s*%|\s+percent(?:age)?(?: points?)?|\s*basis points?)?(?![\d.]\d)")
REFUSAL = re.compile(r"\bcannot\b|can't |unable to|insufficient|not enough|does not contain|no (?:relevant |numeric )?"
                     r"(?:information|data|answer|result|evidence)|not (?:given|available|provided|determin)"
                     r"|^error\b|^unknown\b|^n/?a$|^none provided|unavailable|missing data")
RATE = re.compile(r"percent|%|\b(?:proportion|portion|growth|rate|return on|margin|roi|yield)\b")
DESCRIPTIVE = re.compile(r"\b(?:which|^who|why did|what (?:drove|caused|are|were|type|industry|production rate"
                         r"|is the nature|was the (?:key|largest|outcome))|how (?:does|did) .+ compare"
                         r"|increase or decrease)\b")
NEGATIVE = re.compile(r"\b(?:decreas(?:e|ed)|declin(?:e|ed)|drop(?:ped)?|fell|reduced|down)\s+(?:by\s+)?$"
                      r"|\b(?:decrease|decline|drop|reduction|loss) of $")
SCALE = re.compile(r"\b(?:in|of|units? of|expressed in|usd|\$)\s+(?:usd |u\.s\. |dollars? in )?"
                   r"(thousand|million|billion|trillion)s?\b")


def printed_percent(raw, question):
    if not RATE.search(question) or 'basis points' in question:
        return False
    prog = re.search(r"<prog>(.*?)</prog>", raw, re.I | re.S)
    if not prog:
        return False
    lines = [s.split('#')[0].strip() for s in prog[1].splitlines()]
    lines = [s for s in lines if s]
    if not lines:
        return False
    expr = lines[-1]
    if not expr.startswith("print(") and len(lines) > 1:
        return False
    for line in reversed(lines[:-1]):
        m = re.fullmatch(r"(\w+)\s*=\s*(.+)", line)
        if m and re.search(r"\b" + m[1] + r"\b", expr):
            expr = re.sub(r"\b" + m[1] + r"\b", lambda _: '('+m[2]+')', expr)
            # Allow a final round() assignment between the calculation and print().
            if not m[2].startswith("round("):
                break
    return bool(re.search(r"\*\s*100(?:\.0+)?(?![\d.a-zA-Z_]|,\d)|['\"]%['\"]", expr))


def financial(task, question, value, raw):
    q = question.lower()
    v = " ".join(value.lower().replace('−', '-').replace('**', '').replace('\\$', '$')
                 .replace('us$', '$').replace('33⅓%', '33.333333333333%').split())
    v = re.sub(r"^(?:(?:the |final )?answer (?:is |: ?)|(?:about|approximately|approx\.?|around) )", "", v)
    v = re.sub(r"(?<=\d)\s*(mn|bn)\b", lambda m: " million" if m[1] == "mn" else " billion", v)
    if not v or re.match(r"no[, ]+?(?:the )?(?:provided |available |specific )?(?:data|information|excerpt|evidence|result|answer)\b", v):
        return ""
    yn = yesno_pred(v)
    if yn or re.match(r"^(yes|no)\s*[—–-]", v):
        return yn or re.match(r"^(yes|no)", v)[1]
    if v in ("true", "false"):
        return "yes" if v == "true" else "no"
    # Retain the whole final span on descriptive items, never a number from a list.
    descriptive = task == "FinanceBench" and (DESCRIPTIVE.search(q.split('?')[0]) or
                   re.search(r"margin.{0,48}not (?:a |an )?(?:particularly )?(?:relevant|useful|meaningful|applicable)", v))
    if v == 'none' and 'which debt securities' not in q:
        return ""
    if REFUSAL.search(v) and (not descriptive or REFUSAL.match(v) or v.startswith(('data ', 'the excerpt'))):
        return ""
    if descriptive:
        return "text:" + v
    ratio = re.match(r"^([+-]?\d+(?:\.\d+)?)\s*:\s*(\d+(?:\.\d+)?)(?:\s*[, (]|$)", v)
    if ratio and (ratio[2] == '1' or 'ratio' in q) and Decimal(ratio[2]):
        return str(Decimal(ratio[1]) / Decimal(ratio[2]))
    if re.fullmatch(r"[+-]?[\d.]+ basis points?", v):
        v = v.split()[0] if 'basis point' in q else v
    # A trailing report year is metadata when the answer already states an
    # amount in the reporting unit requested by the question.
    scale = SCALE.search(q)
    year = re.search(r"\s*\(((?:19|20)\d{2})\)\s*$", v)
    if scale and year and year[1] in q:
        v = v[:year.start()].strip()
    v = re.sub(r"\s*\((?:approximately |about )?\$[\d,.]+(?: (?:million|billion|thousand))?(?:, [^()]*)?\)$", "", v)
    if re.search(r"percentage points? \([+-]?[\d.]+% ", v):
        v = v.split(' (')[0]
    if '$' in v and '%' in v:
        pct = re.findall(r"[+-]?\d+(?:\.\d+)?%", v)
        amounts = re.findall(r"[+-]?\$[+-]?[\d,.]+(?: (?:million|billion|thousand))?", v)
        if len(pct) == len(amounts) == 1:
            if re.search(r"what (?:portion|proportion|percent)|by what percent|% margin", q):
                v = pct[0]
            elif re.search(r"how much|amount|spending|dollars?|total return", q):
                v = ('-' if 'decreased by' in v else '') + amounts[0]
    n = number(v)
    if n is None:
        body = re.sub(r"\b(?:(?:in|during|for|as of) (?:fy ?)?|fy ?)(?:19|20)\d{2}\b", " ", v)
        tokens = list(AMOUNT.finditer(body))
        if len(tokens) == 2 and tokens[1][0].endswith('%') and re.fullmatch(
                r"\s*[,;(]?\s*(?:or )?", body[tokens[0].end():tokens[1].start()]):
            a, b = number(tokens[0][0]), number(tokens[1][0])
            if a is not None and b is not None and abs(a-b) < Decimal('0.00001'):
                return str(a)
        if len(tokens) != 1 or re.search(r"\d\s*[/=×*]|\d\s*[-–]\s*\d|\d\s+to\s+\d", body):
            return ""
        tok = tokens[0]
        if re.match(r"^[a-z]", body[tok.end():]) or re.search(r"\d[\d.,]*\s*$", body[:tok.start()]):
            return ""
        n = number(tok[0].replace("basis points", "").replace("basis point", ""))
        if n is None:
            return ""
        if 'basis point' in tok[0] and 'basis point' not in q:
            n /= 10000
        if NEGATIVE.search(body[:tok.start()]) or re.match(r"\s*(?:(?:million|billion|thousand) )?(?:decrease|loss|decline|reduction|lower)\b", body[tok.end():]):
            n = -abs(n)
    # A bare value can be a percent only if the question or calculation states the scale.
    if re.fullmatch(r"[+-]?(?:\d*\.)?\d+", v) and (
            re.search(r"how many percentage points|in units of percents", q) or printed_percent(raw, q)
            or (abs(n) > 1 and '<prog>' in raw and re.search(
                r"trend rate for health care|health care trend rate|effective (?:income )?tax rate|difference in cumulative total stockholder return percentage", q))):
        n /= 100
    unit = re.search(r"(?<=\d)\s*(thousand|million|billion|trillion)s?\b", v)
    if unit and "%" not in v:
        target = SCALE.search(q)
        if target:
            n = n * UNITS[unit[1]] / UNITS[target[1]]
        elif task == "FinanceBench":
            # No scale requested. Compare explicit amounts in base currency.
            n *= UNITS[unit[1]]
    return str(n)


def read_call(task, question, call):
    if call.get("finish_reason") in ("length", "missing"):
        return ""
    raw = call["texts"][0]
    if task in CLASSES:
        return extract(task, raw)
    tags = TAGS.findall(raw)
    if tags:
        value = tags[-1].strip()
    elif task == "HotpotQA":
        m = re.fullmatch(r"\s*<(?:[spw]?ans|span)>([^<>]+)</?(?:[spw]?ans|span)>\s*", raw, re.I)
        if not m:
            m = re.fullmatch(r"\s*<([^<>]+\s+[^<>]+)>(?:</(?:term|ans)>)?\s*", raw, re.I)
        if not m and re.fullmatch(r"[^<>\n]{1,80}", raw.strip()):
            return raw.strip()
        return " ".join(m[1].split()) if m else ""
    else:
        # Only recover a single explicit payload. Never infer an answer from a trace.
        tail = re.search(r"(?:</prog>|<ans>|^)\s*<?([+-]?\$?[\d,.]+%?|yes|no)>?(?:<ans>|</ans>)?\s*$", raw, re.I)
        if not tail:
            return ""
        value = tail[1]
    if task == "HotpotQA":
        return " ".join(value.split())
    return financial(task, question, value, raw)
