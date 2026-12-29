"""Rebuild all observed routing features and evaluation labels from frozen calls."""
from collections import Counter
import csv
import json
from pathlib import Path
import re
import shutil
import tarfile

import _env
import numpy as np
from luna_finbench import TEXT, reference
from luna_finqa import SCALE as FINQA_REF_UNITS
from luna_hotpot import EQUIVALENCES
from src.answer_parser import SCALE, UNITS, read_call
from src.scoring import TASKS, FIN, bonus, canonical, grade, number, span
from tools.cache import PAIRS, read, write, path_for, assemble, check_losses, from_parts, safety_refusals

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE / 'results/clear_corrected'
BASE = CODE / 'results/crc_fixed'
PROTOCOLS = ('original', 'numeric', 'extended', 'reviewed')
# Reference units for questions without a reporting scale in the prompt.
MULTIPLIER = {'01928': 10**6, '01328': 10**6, '02024': 10**6, '01490': 10**9, '01491': 10**9}


def features(task, question, calls):
    answers = [read_call(task, question, c) for c in calls]
    main, *samples = answers
    votes = sum(bool(main and p) and bonus(task, p, main) for p in samples)
    counts = Counter(canonical(task, p) if p else ('failed', j) for j, p in enumerate(samples))
    probs = np.array(sorted(counts.values(), reverse=True) + [0]) / 5
    entropy = 1 + (probs[:-1] @ np.log(probs[:-1])) / np.log(5)
    return answers, votes, (np.clip(entropy, 0, 1), probs[0]-probs[1], samples.count(''))


def label(task, q, protocol, changes):
    uid = q['id']
    if task not in FIN:
        return q['y_true']
    base = 'extended' if protocol == 'reviewed' else protocol
    value = changes[base][task].get(uid, q['y_true'])
    if protocol == 'reviewed' and task == 'FinQA' and uid in FINQA_REF_UNITS:
        target = SCALE.search(q['text'].lower())
        if target:
            value = str(number(value) * FINQA_REF_UNITS[uid] / UNITS[target[1]])
    if task == 'FinanceBench':
        i = uid[-5:]
        if protocol == 'reviewed':
            value = reference(i, q['y_true'])
        if i in MULTIPLIER and number(value) is not None:
            value = str(number(value) * MULTIPLIER[i])
    return value


def loss(task, uid, pred, ref, ma, mb, a, protocol):
    # Review rubrics only affect labels. Neither votes nor the candidate list see aliases.
    if protocol == 'reviewed' and task == 'HotpotQA' and uid in EQUIVALENCES:
        name, aliases = EQUIVALENCES[uid]
        group = {span(v) for v in [name, *aliases]}
        if pred and span(pred) in group and span(ref) in group:
            return 0, 0, 0
    if task == 'FinanceBench' and str(ref).startswith('text:'):
        body = pred.removeprefix("text:")
        good = pred.startswith('text:') and all(re.search(p, body) for p in TEXT[uid[-5:]][1:])
        if uid.endswith('01275') and '$' in body:
            # The reviewed reference states approximately $1.8 billion.
            good = good and bool(re.search(r'\$1,?8\d\d\b|\$1\.8\d*\s*(?:bn|billion)', body))
        return int(not good), a, mb * int(not good)
    if not pred:
        return 1, a if task in FIN else ma, mb
    return grade(task, pred, ref, ma, mb, a)


def graded(task, data, questions, protocol, changes):
    result = []
    for old, q in zip(data, questions, strict=True):
        r = old.copy()
        r['y_true'] = label(task, q, protocol, changes)
        for j in ('1', '2', '3'):
            if 'pred_'+j in r:
                r['E'+j], r['A'+j], r['B'+j] = loss(task, r['id'], r['pred_'+j], r['y_true'],
                                                     r['mask_A'], r['mask_B'], r['A'+j], protocol)
        result.append(r)
    return result


def run():
    rows = {t: read(CODE / 'data/l0_datasets' / (t+'.jsonl')) for t in TASKS}
    changes = {p: json.loads((BASE/p/'overrides.json').read_text(encoding='utf8')) for p in PROTOCOLS[:-1]}
    stats = ROOT/'sample_stats'
    stats.mkdir(parents=True, exist_ok=True)
    summary = []
    for prompt in ('P0', 'P1', 'P2'):
        stages, metrics, failed = {}, {}, {}
        with tarfile.open(CODE/'artifacts/qa'/f'{prompt}.tar.gz', 'r|gz') as arc, \
                (ROOT/f'answers_{prompt}.jsonl').open('w', encoding='utf8') as out:
            for f in arc:
                if not f.name.endswith(('.parts.jsonl', '.failures.jsonl')):
                    continue
                t, role = Path(f.name).name.split('__')[:2]
                if prompt != 'P0' and role == 'swap':
                    continue  # supplemental calls, outside the five original settings
                parts = map(json.loads, arc.extractfile(f))
                if f.name.endswith('.failures.jsonl'):
                    failed[t, role] = safety_refusals(t, parts)
                    continue
                parts = list(parts)
                stage = from_parts(t, role, rows[t], parts, failed.get((t, role), ()))
                last = {(p['id'], p['part']): p['response'] for p in parts}
                tally = Counter(original=0, parsed=0, reviewed=0, gained=0, lost=0, votes_changed=0, zero_to_five=0, blank=0)
                arr = []
                for q in rows[t]:
                    uid = q['id']
                    rec = stage[uid]
                    refused = rec.get('api_refused_safety_400', False)
                    calls = ([{'finish_reason':'missing'}] * 6 if refused else [last[uid, j] for j in range(6)])
                    answers, votes, metrics_i = features(t, q['text'], calls)
                    arr.append((*metrics_i, not refused, refused))
                    orig = label(t, q, 'original', changes)
                    e0 = loss(t, uid, answers[0], orig, q['mask_A'], q['mask_B'], rec['A'], 'original')[0]
                    ref = label(t, q, 'reviewed', changes)
                    e, a, b = loss(t, uid, answers[0], ref, q['mask_A'], q['mask_B'], rec['A'], 'reviewed')
                    old_votes = round(5*rec['score'])
                    tally.update(dict(original=1-rec['E'], parsed=1-e0, reviewed=1-e, gained=int(e < rec['E']),
                                      lost=int(e > rec['E']), votes_changed=int(votes != old_votes),
                                      zero_to_five=int(old_votes==0 and votes==5), blank=int(not answers[0])))
                    out.write(json.dumps(dict(task=t, role=role, id=uid, pred=answers[0], samples=answers[1:],
                        votes=votes, correct=1-e, parsed_correct=1-e0, old_pred=rec['pred'], old_votes=old_votes, old_correct=1-rec['E'],
                        reference=ref, margin=metrics_i[1], A=a, B=b), ensure_ascii=False)+'\n')
                    rec.update(pred=answers[0], score=votes/5, E=e, A=a, B=b)
                stages[t, role] = stage
                metrics[t, role] = np.array(arr)
                summary.append(dict(prompt=prompt, task=t, role=role, N=len(stage), **tally))
                print(prompt,t,role,len(stage),dict(tally),flush=True)

        for protocol in PROTOCOLS:
            folder = ROOT/'data'/protocol
            folder.mkdir(parents=True, exist_ok=True)
            meta = 'pricing_and_meta.json' if prompt == 'P0' else f'meta_{prompt}.json'
            shutil.copyfile(BASE/'original/data/cascades'/meta, folder/meta)
        for t in TASKS:
            if t == 'FinanceBench' and prompt == 'P2':
                continue
            for pair, roles in PAIRS.items():
                if prompt != 'P0' and pair != 'Primary':
                    continue
                data = assemble(t, rows[t], *(stages[t,r] for r in roles))
                m = np.stack([metrics[t,r] for r in roles], axis=1)
                np.savez_compressed(stats/f'{t}__{pair}__{prompt}.npz', ids=np.array([r['id'] for r in data]),
                    norm_ent=m[:,:,0], margin=m[:,:,1], sample_fail=m[:,:,2].astype('int8'),
                    valid_5=m[:,:,3].astype(bool), refused=m[:,:,4].astype(bool))
                protocols = PROTOCOLS if t in FIN else ('reviewed', 'original')
                for protocol in protocols:
                    scores = graded(t, data, rows[t], protocol, changes)
                    check_losses(t, scores)
                    write(path_for(ROOT/'data'/protocol, t, pair, prompt), scores)
        print(prompt,'loss, mask and joint checks passed',flush=True)
    with (ROOT/'answer_summary.csv').open('w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)


if __name__ == '__main__':
    run()
