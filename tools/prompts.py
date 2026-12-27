"""P0, P1 and two extra training demonstrations for P2."""
from .cache import dumps
from src.scoring import CLASSES, CODES, FIN


def prompt(row, task, stage, variant, examples):
    paraphrase = variant == "P1"
    if task in FIN:
        if stage == 1:
            instruction = ("Calculate from the excerpt. Return one Python arithmetic expression "
                           "in <prog>...</prog> and its value in <ans>...</ans>." if paraphrase else
                           "Given the excerpt below, emit a single executable arithmetic program "
                           "inside <prog>...</prog> and its numeric result in <ans>...</ans>.")
        else:
            instruction = ("Write the numerical calculation from the table, then put the result "
                           "in <ans>...</ans>." if paraphrase else
                           "Using the full filing/table, show step-by-step calculations with explicit numbers and "
                           "report the final value in <ans>...</ans>.")
        instruction += " Use the requested units. Include % for percentages."
    elif task in CLASSES:
        instruction = ("Select one class. Use only the specified JSON object." if paraphrase else
                       "Classify the text into exactly one allowed label. Respond only with valid JSON.")
        instruction += ' Format: {"label":"A"}. Codes: '+dumps(CODES[task])
    else:
        instruction = ("Based solely on the passages, give a short span or yes/no in <ans>...</ans>."
                       if paraphrase else "Answer the question concisely using only the provided passages. Output the exact short "
                       "entity span or yes/no inside <ans>...</ans>.")
    base = 3 if stage == 2 and task in CLASSES else 0
    need = base + 2*(variant == "P2")
    if len(examples) < need:
        raise ValueError(f"{task} requires {need} distinct training examples")
    demos = examples[base:need]+examples[:base]
    parts = [instruction]
    for ex in demos:
        if ex["split"] != "train" or ex["id"] == row["id"]:
            raise ValueError("Demonstrations must come from a disjoint training split")
        parts.append(ex.get(f"input_{stage}", ex["input"])+"\n"+ex[f"output_{stage}"])
    parts.append((row[f"context_{stage}"]+"\n"+row["text"]).strip())
    return [{"role": "user", "content": "\n\n".join(parts)}]


def max_tokens(task):
    return 32 if task in CLASSES else (1024 if task in FIN else 256)
