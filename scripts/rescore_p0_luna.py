"""Recompute only P0 Primary answer correctness and five-sample agreement."""
import csv
import json
import re
import tarfile
from pathlib import Path

import _env
from src import scoring as sc

CODE = Path(__file__).resolve().parents[1]
OUT = CODE / 'results/p0_luna'
BASE = CODE / 'results/crc_fixed/original/data/cascades'
ROLES = {'qwen': '4B', 'qwen27': '27B', 'terra': 'GPT-6.1 Terra'}

# Cases in which matching a short label loses a conflicting answer detail.
HOLD = {
    ('qwen', 'financebench_id_01275'): '类别相符，但同时报告 7066 百万美元，参考为约 1800 百万美元',
    ('qwen', 'financebench_id_01490'): '仅写 20，未说明金额单位，问题也未指定十亿美元',
    ('qwen', 'financebench_id_01491'): '仅写 13.2，未说明金额单位，问题也未指定十亿美元',
    ('qwen27', 'financebench_id_00702'): '归因为终止经营，未明确回答参考中的消费保健合资交易收益',
    ('terra', 'financebench_id_00005'): '同为正值，金额 2278 与参考 831 百万美元冲突',
    ('terra', 'financebench_id_00080'): '同为正值，金额 12416 与参考约 1600 百万美元冲突',
}


def records(path):
    with path.open(encoding='utf8') as f:
        return list(map(json.loads, f))


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def agrees(task, x, y):
    if not x or not y:
        return False
    if task == 'FinanceBench' and (x.startswith('text:') or y.startswith('text:')):
        return x == y
    if task in sc.FIN:
        return sc.ok(x, y)
    return sc.canonical(task, x) == sc.canonical(task, y)


def archive_calls():
    parts = {}
    with tarfile.open(CODE / 'artifacts/qa/P0.tar.gz', 'r|gz') as arc:
        for f in arc:
            if not f.name.endswith('.parts.jsonl'):
                continue
            task, role = Path(f.name).name.split('__')[:2]
            if role not in ROLES:
                continue
            for p in map(json.loads, arc.extractfile(f)):
                a = p['response']
                parts[task, role, p['id'], p['part']] = (a['texts'][0], a.get('finish_reason'))
    return parts


def read_old(t, raw, status):
    if status in ('length', 'missing'):
        return ''
    try:
        return sc.extract(t, raw)
    except ValueError:
        return ''



def percent_output(question, raw, reading):
    # Only a printed percent calculation can supply an omitted percent sign.
    if not reading:
        return False
    # These answers explicitly compute in percentage points from rates, without a factor of 100.
    if re.search(r'trend rate for health care|health care trend rate|difference between the statutory u.s . rate and the effective income tax rate|lowest effective tax rate|difference in cumulative total stockholder return percentage',question,re.I):
        if re.fullmatch(r'[+-]?\d+(?:\.\d*)?',reading) and abs(float(reading)) > 1 and re.search(r'<prog>.*?</prog>\s*<ans>\s*[+-]?[\d.]+\s*</ans>\s*',raw,re.I|re.S):
            return True
    if not re.search(r'percent|portion|proportion|growth rate|tax rate applied|growth of |\broi\b|rate of (?:return|growth)|what %|return on investment|margin|depreciation rate|make up how much|made up how much',question,re.I):
        return False
    m = re.search(r'<prog>(.*?)</prog>\s*([^<]*)<ans>\s*([+-]?\d+(?:\.\d*)?)\s*</ans>\s*$',raw,re.S|re.I)
    if not m or sc.number(m[3]) != sc.number(reading):
        return False
    lines = [s.split('#')[0].strip() for s in m[1].splitlines()]
    lines = [s for s in lines if s]
    if not lines or not lines[-1].startswith('print('):
        return False
    factor = r'\*\s*100(?:\.0+)?(?![\d.a-zA-Z_]|,\d)'
    expr = lines[-1]
    if 'percentage' in expr and '"%"' in expr:
        return True
    if 'difference in percentage total cumulative return' in question and len(re.findall(factor, m[1])) == 2:
        return True
    if re.search(factor, expr):
        return True
    for s in reversed(lines[:-1]):
        assignment = re.match(r'(\w+)\s*=\s*(.+)',s)
        if assignment and re.search(r'\b'+assignment[1]+r'\b',expr):
            return bool(re.search(factor,assignment[2]))
    return False


def rescore(t, r, b, parts, question):
    role, uid = r['role'], r['id']
    k = str(list(ROLES).index(role) + 1)
    calls = [parts.get((t, role, uid, j), ('', 'missing')) for j in range(6)]
    raw, status = map(list, zip(*calls))
    old = [read_old(t, *call) for call in calls]
    correct = 1 - b['E' + k]
    votes = round(5 * b['score_' + k])
    assert old[0] == b['pred_' + k], (t, role, uid)
    assert correct == agrees(t, old[0], b['y_true']), (t, role, uid)
    assert votes == sum(agrees(t, s, old[0]) for s in old[1:]), (t, role, uid)
    assert len(r['answers']) == 6
    readings = ['' if end in ('length', 'missing') else s
                for s, end in zip(r['answers'], status)]
    percent_parts = []
    if t == 'FinQA':
        for j, s in enumerate(readings):
            if percent_output(question, raw[j], s):
                readings[j] = str(sc.number(s) / 100)
                percent_parts.append(str(j))
    main, *samples = readings
    gold = r['gold']
    parsed_correct = int(agrees(t, main, gold))
    hold = HOLD.get((role, uid), '')
    if t in sc.FIN and parsed_correct and not correct:
        p, ref = sc.number(main), sc.number(gold)
        if p is not None and ref is not None and abs(p-ref) > abs(ref)*sc.Decimal('0.015'):
            hold = '仅因原绝对容差通过，数值差异超出原相对容差，不能确认仅为解析误判'
    new_correct = correct if hold else parsed_correct
    new_votes = sum(agrees(t, s, main) for s in samples)
    assert new_votes in range(6)
    reason = r['reason']
    if percent_parts:
        reason = '按题意和回答的百分数计算补读 %（0 为主回答）' + ','.join(percent_parts) + '。' + reason
    if 'missing' in status:
        reason = '归档缺少调用记录，保留零分零票'
    return dict(task=t, model=ROLES[role], id=uid, role=role,
                old_correct=correct, correct=new_correct, old_votes=votes, votes=new_votes,
                old_score=votes/5, score=new_votes/5, E=1-new_correct,
                parsed_correct=parsed_correct, hold=hold,
                old_pred=old[0], pred=main, original_ref=b['y_true'], reference=gold,
                old_samples=old[1:], readings=samples, reason=reason,
                question=question, finish_reason=status, raw_output=raw[0], samples=raw[1:])


def summarize(t, role, rows):
    n = len(rows)
    before = sum(x['old_correct'] for x in rows)
    after = sum(x['correct'] for x in rows)
    before_votes = sum(x['old_votes'] for x in rows)
    after_votes = sum(x['votes'] for x in rows)
    return dict(task=t, model=ROLES[role], n=n, original=before, corrected=after,
                correct_added=sum(x['correct'] > x['old_correct'] for x in rows),
                correct_removed=sum(x['correct'] < x['old_correct'] for x in rows),
                held=sum(bool(x['hold']) for x in rows),
                original_pct=round(100*before/n, 3), corrected_pct=round(100*after/n, 3),
                old_votes=before_votes, votes=after_votes, possible_votes=5*n,
                old_agreement_pct=round(20*before_votes/n, 3),
                agreement_pct=round(20*after_votes/n, 3),
                votes_changed=sum(x['votes'] != x['old_votes'] for x in rows),
                zero_to_five=sum(x['old_votes'] == 0 and x['votes'] == 5 for x in rows))


def run():
    import luna_finqa
    import luna_finbench
    import luna_hotpot
    luna_finqa.main()
    luna_finbench.main()
    luna_hotpot.main()
    parts = archive_calls()
    summaries, changes, held = [], [], []
    with (OUT / 'answers.jsonl').open('w', encoding='utf8') as details:
        for t, (n, _) in sc.TASKS.items():
            baseline = records(BASE / f'{t}__Primary__P0.jsonl')
            questions = {x['id']: x['text'] for x in records(CODE / f'data/l0_datasets/{t}.jsonl')}
            review = records(OUT / f'{t}.jsonl')
            index = {(x['role'], x['id']): x for x in review}
            assert len(baseline) == n and len(review) == len(index) == 3*n
            for role in ROLES:
                rows = [rescore(t, index[role, b['id']], b, parts, questions[b['id']]) for b in baseline]
                summaries.append(summarize(t, role, rows))
                print(t, role, *list(summaries[-1].values())[3:7])
                for a in rows:
                    details.write(json.dumps(a, ensure_ascii=False) + '\n')
                    compact = {k: json.dumps(v, ensure_ascii=False) if isinstance(v, list) else v
                               for k, v in a.items() if k not in ('raw_output', 'samples')}
                    if (a['old_correct'], a['old_votes']) != (a['correct'], a['votes']):
                        changes.append(compact)
                    if a['hold']:
                        held.append(compact)
    write_csv(OUT / 'initial.csv', summaries)
    write_csv(OUT / 'changes.csv', changes)
    write_csv(OUT / 'held.csv', held)


if __name__ == '__main__':
    run()
