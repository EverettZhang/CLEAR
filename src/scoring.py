"""Input masks, grading, exact equivalence and the ordered agreement bonus."""
import ast
import json
import re
import string
from decimal import Decimal
from fractions import Fraction

TASKS = {"FinQA": (1147, 114), "FinanceBench": (150, 38), "HotpotQA": (1000, 100),
         "SST-2": (872, 87), "AGNews": (1000, 100)}
FIN = ("FinQA", "FinanceBench")
SAMPLES = 5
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


UNIT_WORD = (
    r"(?:(?:thousand|million|billion|trillion)s?"
    r"(?:\s+(?:dollars?|usd|euros?|eur|pounds?|gbp|shares?|units?))?"
    r"|(?:usd|eur|gbp|cad|aud|jpy|chf|cny|rmb)(?:\s+(?:thousand|million|billion|trillion)s?)?"
    r"|dollars?|euros?|pounds?|shares?|times|miles?|square\s+feet|sq\.?\s*ft\.?"
    r"|feet|ft|meters?|days?|months?|years?|units?|tons?|barrels?|gallons?"
    r"|ounces?|acres?|contracts?|customers?|employees?|stores?|points?)"
)
CURR_PREFIX_RE = re.compile(
    r"^([+-]?)(?:(?:usd|eur|gbp|cad|aud|jpy|chf|cny|rmb)\s*[$€£]?|[$€£])\s*",
    re.I,
)
UNIT_SUFFIX_RE = re.compile(
    rf"\s+{UNIT_WORD}(?:\s+(?:increase|decrease|change|gain|loss|decline|growth|drop|rise|total))?$"
    r"|\s+(?:increase|decrease|change|gain|loss|decline|growth|drop|rise|total)$",
    re.I,
)
LEAD_VERB_RE = re.compile(r"^(?:an?\s+)?(?:increase|gain|rise|growth)\s+of\s+", re.I)
LEAD_NEG_RE = re.compile(r"^(?:a\s+)?(?:decrease|decline|drop|loss|reduction)\s+of\s+", re.I)
PAR_GLOSS_RE = re.compile(
    r"\s*\((?:an?\s+)?(?:[\d.,+-]+%?\s+)?(?:increase|decrease|gain|loss|decline|drop|rise|growth|reduction|change)\)$",
    re.I,
)
DIR_SUFFIX_RE = re.compile(
    r"\s+(?:increase|decrease|change|gain|loss|decline|growth|drop|rise|reduction)$",
    re.I,
)
DIR_NEG_SUFFIX_RE = re.compile(
    r"\s+(?:decrease|loss|decline|drop|reduction)$",
    re.I,
)


def yesno(value):
    s = str(value).strip().lower().rstrip(".")
    return s if s in ("yes", "no") else None


def yesno_pred(value):
    """Accept standalone yes/no or sentence-initial Yes./No. in model predictions."""
    s = str(value).strip().lower()
    if s in ("yes", "no"):
        return s
    m = re.match(r"^(yes|no)(?:[.,;:!]|$)", s)
    return m.group(1) if m else None


def number(value):
    """Convert an unambiguous scalar to an exact decimal, including explicit percent."""
    s = str(value).strip().replace("−", "-")
    s_no_gloss = PAR_GLOSS_RE.sub("", s).strip()
    if s_no_gloss:
        s = s_no_gloss
    neg = s.startswith("(") and s.endswith(")")
    if neg:
        s = s[1:-1].strip()
    s = CURR_PREFIX_RE.sub(r"\1", s)
    if LEAD_NEG_RE.match(s):
        neg = not neg
        s = LEAD_NEG_RE.sub("", s).strip()
    else:
        s = LEAD_VERB_RE.sub("", s).strip()
    s = CURR_PREFIX_RE.sub(r"\1", s)
    if DIR_NEG_SUFFIX_RE.search(s):
        s_no_neg = DIR_NEG_SUFFIX_RE.sub("", s).strip()
        inner = s_no_neg
        wrapped = inner.startswith("(") and inner.endswith(")")
        if wrapped:
            inner = inner[1:-1].strip()
        inner = CURR_PREFIX_RE.sub(r"\1", inner)
        if not (neg or inner.startswith("-")):
            neg = True
        s = inner if wrapped else s_no_neg
    else:
        s_dir = DIR_SUFFIX_RE.sub("", s).strip()
        if s_dir.endswith("%") or re.search(r"\s+percent(?:age)?(?:\s+points?)?$", s_dir, re.I):
            s = s_dir
    pct = s.endswith("%")
    if pct:
        s = s[:-1].strip()
    else:
        pct_word = re.search(r"\s+percent(?:age)?(?:\s+points?)?$", s, re.I)
        if pct_word:
            pct = True
            s = s[:pct_word.start()].strip()
        else:
            s = re.sub(r"\s*:\s*1$", "", s).strip()
            s = UNIT_SUFFIX_RE.sub("", s).strip()
            s = re.sub(r"(?<=\d)\s*[x×]$", "", s, flags=re.I).strip()
    if len(s) > 128 or not re.fullmatch(
            r"[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d{1,3})?", s):
        return None
    x = Decimal(s.replace(",", ""))
    sign, digits, exp = x.as_tuple()
    return Decimal((sign ^ neg, digits, exp - 2 * pct))


ABS_TOL, REL_TOL = Fraction(1, 100), Fraction(15, 1000)


def ok(x, y):
    if str(y).startswith("text:"):
        return x == y
    y_bool = yesno(y)
    if y_bool is not None:
        return yesno_pred(x) == y_bool
    p, ref = number(x), number(y)
    if p is None or ref is None:
        return False
    p, ref = Fraction(p), Fraction(ref)
    return abs(p - ref) <= max(ABS_TOL, REL_TOL * abs(ref))


def financial_patterns(predictions):
    """All joint error vectors for one unknown scalar or yes/no, including touching intervals."""
    # Free-text rubrics can accept more than one wording. Enumerate both
    # outcomes for each distinct text, without querying the reference.
    texts = {p for p in predictions if str(p).startswith("text:")}
    if texts:
        errors = financial_patterns(["" if p in texts else p for p in predictions])
        for phrase in sorted(texts):
            errors += [tuple(0 if p == phrase else e for p, e in zip(predictions, row))
                       for row in errors]
        return sorted(set(errors))
    intervals = []
    yn_preds = []
    has_yn = False
    for pred in predictions:
        yb = yesno_pred(pred)
        yn_preds.append(yb)
        if yb is not None:
            has_yn = True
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
    if has_yn:
        for yb in ("yes", "no"):
            errors.add(tuple(int(p != yb) for p in yn_preds))
    return sorted(errors)


def span(x):
    s = str(x).lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def canonical(task, p):
    if task in FIN:
        if task == "FinanceBench" and str(p).startswith("text:"):
            return p
        yb = yesno_pred(p)
        return yb if yb is not None else number(p)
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
        has_op = bool(re.search(
            r"(?:[\d,.)%]|\b(?:thousand|million|billion|trillion|dollars?|usd|eur|gbp)s?\b)"
            r"\s*[-+*/×÷−]\s*[(+$€£\\\d.-]",
            trace,
            re.I,
        ))
        has_tex = bool(re.search(r"\\(?:frac|times|div|cdot)\b", trace))
        return int(not (has_op or has_tex))
    prog = re.search(r"<prog>(.*?)</prog>", raw, re.I | re.S)
    if not prog:
        return 1
    body = re.sub(r"^```(?:python|py)?\s*|\s*```$", "", prog[1].strip(), flags=re.I)
    if not body or body.lower() in ("none", "n/a"):
        return 1
    # Never execute model code: accept safe arithmetic expressions or simple
    # multi-line variable assignments containing at least one binary operator.
    try:
        tree = ast.parse(body, mode="eval")
        allowed = (ast.Expression, ast.Constant, ast.BinOp, ast.UnaryOp, ast.Add, ast.Sub,
                   ast.Mult, ast.Div, ast.Pow, ast.Mod, ast.UAdd, ast.USub, ast.FloorDiv)
        invalid = any(not isinstance(n, allowed) or
                      (isinstance(n, ast.Constant) and type(n.value) not in (int, float))
                      for n in ast.walk(tree))
        if not invalid:
            return int(not any(isinstance(n, ast.BinOp) for n in ast.walk(tree)))
    except (SyntaxError, ValueError, RecursionError):
        pass
    try:
        tree = ast.parse(body, mode="exec")
    except (SyntaxError, ValueError, RecursionError):
        return 1
    allowed = (
        ast.Module, ast.Expr, ast.Assign, ast.AugAssign,
        ast.Name, ast.Load, ast.Store, ast.Constant,
        ast.BinOp, ast.UnaryOp, ast.Add, ast.Sub, ast.Mult, ast.Div,
        ast.Pow, ast.Mod, ast.FloorDiv, ast.UAdd, ast.USub,
        ast.Call, ast.Tuple, ast.List, ast.JoinedStr, ast.FormattedValue,
    )
    has_op = False
    for n in ast.walk(tree):
        if isinstance(n, ast.BinOp):
            has_op = True
        if not isinstance(n, allowed):
            return 1
        if isinstance(n, ast.Call):
            if not (isinstance(n.func, ast.Name) and
                    n.func.id in ("print", "abs", "round", "min", "max", "sum")):
                return 1
        if isinstance(n, ast.Constant) and type(n.value) not in (int, float, str, type(None)):
            return 1
    return int(not has_op)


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


def l1_record(task, row, stage, main, samples=(), *, allow_malformed=False):
    raw = main["texts"][0]
    main_trunc = main.get("finish_reason") == "length"
    parse_failed = False
    if allow_malformed:
        if main_trunc:
            pred, parse_failed = "", True
        else:
            try:
                pred = extract(task, raw)
            except ValueError:
                pred, parse_failed = "", True
    else:
        pred = extract(task, raw)
    texts = [t for call in samples for t in call["texts"]]
    if len(texts) != SAMPLES:
        raise ValueError(f"Need {SAMPLES} samples for {task}")
    sample_fail = 0
    if allow_malformed:
        agree = 0
        for call in samples:
            if call.get("finish_reason") == "length":
                sample_fail += 1
                continue
            try:
                sp = extract(task, call["texts"][0])
            except ValueError:
                sample_fail += 1
                continue
            if pred and bonus(task, sp, pred):
                agree += 1
        score = agree / SAMPLES
    else:
        score = sum(bool(pred) and bonus(task, extract(task, t), pred) for t in texts) / SAMPLES
    miss = derivation_missing(raw, stage) if task in FIN else 0
    if parse_failed:
        if task in FIN:
            e, a, b = 1, int(miss), row["mask_B"]
        elif task == "AGNews":
            e, a, b = 1, 0, 0
        else:
            e, a, b = 1, row["mask_A"], row["mask_B"]
    else:
        e, a, b = grade(task, pred, row["y_true"], row["mask_A"], row["mask_B"], miss)
    rec = dict(id=row["id"], y_true=row["y_true"], raw_output=raw, pred=pred,
               score=score, tok_in=main["tok_in"], tok_out=main["tok_out"],
               latency_ms=main["latency_ms"], E=e, A=a, B=b, samples=texts,
               sampling_in=sum(x["tok_in"] for x in samples),
               sampling_out=sum(x["tok_out"] for x in samples),
               sampling_ms=sum(x["latency_ms"] for x in samples),
               tokens=main.get("tokens", []))
    if allow_malformed:
        rec.update(main_trunc=main_trunc, parse_failed=parse_failed, sample_fail=sample_fail)
    return rec
