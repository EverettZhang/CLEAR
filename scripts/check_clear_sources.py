"""Which original model calls actually reach the corrected replay?"""
from collections import Counter
import csv
import json
import re
from pathlib import Path
import tarfile
import run_clear_v2_eval as ev
from rebuild_answers import ROOT, BASE, features, label, loss
from tools.cache import PAIRS, read, load, safety_refusals
from src.scoring import FIN, derivation_missing
import numpy as np

code = ev.CODE_DIR
out = code/'results/clear_objectives'
out.mkdir(exist_ok=True,parents=True)
qa = code/'artifacts/qa'
questions = {t: read(code/'data/l0_datasets'/(t+'.jsonl')) for t in ev.TASK_ORDER}
changes = {p: json.loads((BASE/p/'overrides.json').read_text(encoding='utf8')) for p in ('original','extended')}
summary = []
empty = []
year_amounts = []
for prompt in ('P0','P1','P2'):
    by_key = {(a['task'],a['role'],a['id']):a for a in read(ROOT/f'answers_{prompt}.jsonl')}
    raw, failed = {}, {}
    with tarfile.open(qa/f'{prompt}.tar.gz','r|gz') as arc:
        for f in arc:
            if not f.name.endswith(('.parts.jsonl','.failures.jsonl')):
                continue
            t, role, model = Path(f.name).name.split('__')[:3]
            if prompt != 'P0' and role == 'swap':
                continue
            rows = list(map(json.loads,arc.extractfile(f)))
            if f.name.endswith('.failures.jsonl'):
                failed[t,role] = safety_refusals(t,rows)
                continue
            last = {(r['id'],r['part']):r['response'] for r in rows}
            n = Counter(positions=0,returned=0,samples=0,replaced=len(rows)-len(last),refused=0,
                        blank=0,truncated=0,pred_changed=0,vote_changed=0,grade_changed=0,review_changed=0,
                        pred_diff=0,sample_diff=0,vote_diff=0,loss_diff=0)
            for q in questions[t]:
                uid = q['id']
                a = by_key[t,role,uid]
                missing = (uid,0) not in last
                if missing:
                    assert uid in failed[t,role]
                    calls = [dict(finish_reason='missing',tok_in=0,tok_out=0,texts=[''])]*6
                    print('refusal',prompt,t,role,uid)
                else:
                    calls = [last[uid,k] for k in range(6)]
                ans,votes,metrics = features(t,q['text'],calls)
                x = calls[0]
                if t in FIN and not ans[0] and not missing and x.get('finish_reason')!='length':
                    text = x['texts'][0]
                    tags = re.findall('<ans>(.*?)</ans>',text,re.S|re.I)
                    empty.append(dict(prompt=prompt,task=t,role=role,id=uid,question=q['text'][:250],
                                      original=q['y_true'],reviewed=a['reference'],
                                      answer=tags[-1].strip() if tags else text[-150:]))
                    # Isolate a format issue without changing predictions, votes or grades.
                    value = empty[-1]['answer']
                    match = re.fullmatch(r'\$?([\d,]+) million(?: dollars)? \(((?:19|20)\d{2})\)',value,re.I)
                    if t == 'FinQA' and 'in millions' in q['text'].lower() and match:
                        amount = int(match[1].replace(',',''))
                        year_amounts.append(dict(**empty[-1],amount=amount,year=match[2],
                                                 agrees=int(amount==float(q['y_true'])),
                                                 votes=votes,samples=json.dumps(ans[1:])))
                mark = derivation_missing(x['texts'][0], 1 if role=='qwen' else 2) if t in FIN else 0
                rec = dict(pred=ans[0],s=votes/5,margin=metrics[1],tok=[x['tok_in'],x['tok_out']])
                for p in ['original','reviewed']:
                    reference = label(t,q,p,changes)
                    rec[p] = loss(t,uid,ans[0],reference,q['mask_A'],q['mask_B'],mark,p)
                raw[t,role,uid] = rec
                n.update(dict(positions=1,returned=int(not missing),samples=5*int(not missing),refused=int(missing),
                              blank=int(not ans[0]),truncated=int(x.get('finish_reason')=='length'),
                              pred_changed=int(ans[0]!=a['old_pred']),vote_changed=int(votes!=a['old_votes']),
                              grade_changed=int(1-rec['original'][0]!=a['old_correct']),
                              review_changed=int(rec['original'][0]!=rec['reviewed'][0]),
                              pred_diff=int(ans[0]!=a['pred']),sample_diff=int(ans[1:]!=a['samples']),
                              vote_diff=int(votes!=a['votes']),loss_diff=int(1-rec['original'][0]!=a['parsed_correct'] or 1-rec['reviewed'][0]!=a['correct'])))
            assert len(last)==n['returned']*6
            summary.append(dict(prompt=prompt,task=t,role=role,model=model,**n))
    assert set(raw)==set(by_key)
    for pair,pr in ev.SETTINGS:
        if pr!=prompt:
            continue
        for t in ev.tasks_for(pr):
            with np.load(ROOT/'sample_stats'/f'{t}__{pair}__{pr}.npz') as stats:
                margin, ids = stats['margin'],stats['ids']
            for p in ['original','reviewed']:
                x = load(ROOT/'data'/p,t,pair,pr)
                assert np.array_equal(ids,x.ids)
                for j,role in enumerate(PAIRS[pair]):
                    rr = [raw[t,role,uid] for uid in x.ids]
                    for k,values in [('pred',x.pred[:,j]), ('s',x.s[:,j]),('margin',margin[:,j]),('tok',x.tok[:,j]),(p,x.loss[:,j+1])]:
                        assert np.array_equal(values,[r[k] for r in rr]), (pair,prompt,t,p,role,k)
    print(prompt,len(raw),'positions, both scoring protocols checked',flush=True)
with (out/'blank_finance.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w = csv.DictWriter(f,fieldnames=empty[0])
    w.writeheader()
    w.writerows(empty)
ev._write_csv(out/'source_by_model.csv',summary)
if year_amounts:
    ev._write_csv(out/'year_amounts.csv',year_amounts)
else:
    (out/'year_amounts.csv').write_text('prompt,task,role,id,question,original,reviewed,answer,amount,year,agrees,votes,samples\n', encoding='utf8')
print('year suffix',len(year_amounts),'of',len(empty),'financial blanks without truncation')
for role in ['qwen','qwen27','terra','swap','all']:
    print(role,{k:sum(i[k] for i in summary if role=='all' or i['role']==role) for k in n})
