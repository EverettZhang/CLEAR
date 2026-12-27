"""Input masks, grading, exact equivalence and the ordered agreement bonus."""
import ast
import json
import math
import re
import string
from decimal import Decimal
from fractions import Fraction

TASKS = {"FinQA": (1147, 114), "FinanceBench": (150, 38), "HotpotQA": (1000, 100),
         "SST-2": (872, 87), "AGNews": (1000, 100)}
FIN = ("FinQA", "FinanceBench")
CLASSES = {"SST-2": ("negative", "positive"),
           "AGNews": ("World", "Sports", "Business", "Sci/Tech")}
JOINT_TASKS = (*FIN, *CLASSES)
CODES = {task: dict(zip("ABCD", names)) for task, names in CLASSES.items()}
MASKS = {
    "Finance": (None, r"\b(?:percent|growth|ratio|margin|yield|return|share)\b|%"),
    "HotpotQA": (r"^(?:is|are|was|were|do|does|did|has|have|had|can|could|will|would)\b|"
                 r"\b(?:both|same|different|more|less|earlier|later|older|younger|first|higher|"
                 r"lower|larger|smaller|longer|shorter|before|after|either|than)\b",
                 r"\bwhich\b[^?]*\bof\b"),
    "SST-2": (r"\b(?:not|never|no|neither|nor)\b|n['’]t\b",
              r"\b(?:love|hate|terrible|best|worst|awful|amazing)\b"),
    "AGNews": (r"\b(?:stock|profit|earnings|shares|economy|revenue)\b",
               r"\b(?:team|match|player|goal|league|season|coach)\b"),
}


def masks(task, text, context=""):
    a, b = MASKS["Finance" if task in FIN else task]
    text = text.lower().strip()
    return (int(a is None or bool(re.search(a, text))),
            int(bool(re.search(b, text)) or (task == "HotpotQA" and len(context) > 4500)))


def number(value):
    """Convert an unambiguous scalar to an exact decimal, including explicit percent."""
    s = str(value).strip().replace("−", "-")
    neg = s.startswith("(") and s.endswith(")")
    if neg:
        s = s[1:-1].strip()
    s = re.sub(r"^([+-]?)[$€£]\s*", r"\1", s)
    pct = s.endswith("%")
    if pct:
        s = s[:-1].strip()
    if len(s) > 128 or not re.fullmatch(
            r"[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d{1,3})?", s):
        return None
    x = Decimal(s.replace(",", ""))
    sign, digits, exp = x.as_tuple()
    return Decimal((sign ^ neg, digits, exp - 2 * pct))


ABS_TOL, REL_TOL = Fraction(1, 100), Fraction(15, 1000)


def ok(x, y):
    p, ref = number(x), number(y)
    if p is None or ref is None:
        return False
    p, ref = Fraction(p), Fraction(ref)
    return abs(p - ref) <= max(ABS_TOL, REL_TOL * abs(ref))


def financial_patterns(predictions):
    """All joint error vectors for one unknown scalar, including touching intervals."""
    intervals = []
    for pred in predictions:
        v = number(pred)
        if v is None:
            intervals.append(None)
            continue
        v = Fraction(v)
        a, b = v/(1+REL_TOL), v/(1-REL_TOL)
        intervals.append((min(a, b, v-ABS_TOL), max(a, b, v+ABS_TOL)))
    ends = sorted({t for pair in intervals if pair for t in pair})
    points = ends + [(a+b)/2 for a, b in zip(ends, ends[1:])]
    # Both exterior regions and an unparseable reference give all errors.
    errors = {(1,)*len(predictions)}
    for y in points:
        errors.add(tuple(int(pair is None or not pair[0] <= y <= pair[1]) for pair in intervals))
    return sorted(errors)


def span(x):
    s = str(x).lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def canonical(task, p):
    if task in FIN:
        return number(p)
    if task == "HotpotQA":
        return span(p)
    if task in CLASSES and p not in CLASSES[task]:
        raise ValueError(f"Invalid {task} class {p!r}")
    return p


def sound(task, p, q, a1=0, a2=0):
    return canonical(task, p) == canonical(task, q) and (task not in FIN or a1 == a2)


def bonus(task, p, q):
    # Direction matters. Neither the gold nor the A flag enters this ordering bonus.
    return int(ok(p, q) if task in FIN else canonical(task, p) == canonical(task, q))


def derivation_missing(raw, stage):
    if stage == 2:
        trace = re.sub(r"<ans>.*?</ans>", "", raw, flags=re.I | re.S)
        return int(not re.search(r"[\d)%]\s*[-+*/×÷−]\s*[(+$€£\d.-]", trace))
    prog = re.search(r"<prog>(.*?)</prog>", raw, re.I | re.S)
    if not prog:
        return 1
    try:
        tree = ast.parse(prog[1].strip(), mode="eval")
    except (SyntaxError, ValueError, RecursionError):
        return 1
    allowed = (ast.Expression, ast.Constant, ast.BinOp, ast.UnaryOp, ast.Add, ast.Sub,
               ast.Mult, ast.Div, ast.Pow, ast.Mod, ast.UAdd, ast.USub, ast.FloorDiv)
    return int(any(not isinstance(n, allowed) or
                   (isinstance(n, ast.Constant) and type(n.value) not in (int, float))
                   for n in ast.walk(tree)))  # Never execute model code.


def extract(task, raw):
    if task in CLASSES:
        obj = json.loads(raw)
        if not isinstance(obj, dict) or list(obj) != ["label"]:
            raise ValueError("Expected one label field")
        return CODES[task][obj["label"]]
    tags = re.findall(r"<ans>(.*?)</ans>", raw, re.I | re.S)
    if not tags:
        raise ValueError("Missing complete <ans>...</ans> answer")
    return tags[-1].strip()


def grade(task, pred, gold, ma, mb, missing=0):
    if task in FIN:
        e = int(not ok(pred, gold))
        return e, int(missing), mb * e
    e = int(canonical(task, pred) != canonical(task, gold))
    if task == "AGNews":
        return e, ma * int(gold == "Business" and pred == "Sports"), \
            mb * int(gold == "Sports" and pred == "Business")
    return e, ma * e, mb * e


def schema(task):
    return {"type": "object", "properties": {"label": {"type": "string",
            "enum": list(CODES[task])}}, "required": ["label"], "additionalProperties": False}


def label_score(task, raw, tokens):
    """Single code token, exact returned token probability at the label position."""
    extract(task, raw)
    m = re.fullmatch(r'\s*\{\s*"label"\s*:\s*"([A-D])"\s*\}\s*', raw)
    if not m:
        raise ValueError("Noncanonical JSON classification")
    pos = 0
    for tok, logp in tokens:
        if pos == m.start(1) and tok == m[1]:
            if not math.isfinite(logp) or not -9999 < logp <= 1e-6:
                raise ValueError("Invalid label logprob")
            return min(1., math.exp(logp))
        pos += len(tok)
    raise ValueError("Missing isolated class token/logprob. No approximate fallback.")


def l1_record(task, row, stage, main, samples=()):
    raw = main["texts"][0]
    pred = extract(task, raw)
    texts = [t for call in samples for t in call["texts"]]
    if task in CLASSES:
        score = label_score(task, raw, main["tokens"])
    else:
        if len(texts) != 5:
            raise ValueError("Need five QA samples")
        score = sum(bool(pred) and bonus(task, extract(task, t), pred) for t in texts) / 5
    miss = derivation_missing(raw, stage) if task in FIN else 0
    e, a, b = grade(task, pred, row["y_true"], row["mask_A"], row["mask_B"], miss)
    return dict(id=row["id"], y_true=row["y_true"], raw_output=raw, pred=pred,
                score=score, tok_in=main["tok_in"], tok_out=main["tok_out"],
                latency_ms=main["latency_ms"], E=e, A=a, B=b, samples=texts,
                sampling_in=sum(x["tok_in"] for x in samples),
                sampling_out=sum(x["tok_out"] for x in samples),
                sampling_ms=sum(x["latency_ms"] for x in samples),
                tokens=main.get("tokens", []))
