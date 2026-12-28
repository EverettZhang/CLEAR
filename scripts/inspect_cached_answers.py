"""Inspect selected P0 records. Manual readings below are diagnostic only."""
from pathlib import Path
import csv, json, tarfile, re
import _env
from src import scoring as sc
CODE = Path(__file__).resolve().parents[1]
D = CODE/'results/crc_fixed'
def rows(t,pr):
    return {x['id']:x for x in map(json.loads,(D/pr/'data/cascades'/f'{t}__Primary__P0.jsonl').read_text(encoding='utf8').splitlines())}
selected={'FinanceBench':['financebench_id_'+s for s in ['03029','01928','01858','04735','04672','00283','02987']],
 'FinQA':['PNC/2012/page_247.pdf-3','ETR/2013/page_21.pdf-3','RCL/2012/page_75.pdf-1','SNA/2013/page_84.pdf-1','CDW/2017/page_38.pdf-1'],
 'HotpotQA':['5abfa18f5542990832d3a176','5a7698c2554299373536010d']}
roles={'qwen':'1','qwen27':'2','terra':'3'}
raw={}
with tarfile.open(CODE/'artifacts/qa/P0.tar.gz') as a:
    for f in a:
        if not f.name.endswith('.parts.jsonl'):continue
        t,role=Path(f.name).name.split('__')[:2]
        if t not in selected or role not in roles:continue
        for part in map(json.loads,a.extractfile(f)):
            if part['id'] in selected[t]:raw[part['id'],roles[role],part['part']]=part['response']

# Manual readings isolate formatting effects without changing the scorer or cached outputs.
probe = {
    'ETR/2013/page_21.pdf-3': '-191',
    'RCL/2012/page_75.pdf-1': '65',
    'financebench_id_00283': '70',
    'financebench_id_01858': 'yes',
}
records = []
for task, ids in selected.items():
    with tarfile.open(CODE/'artifacts/qa/inputs.tar.gz') as arc:
        inputs = {r['id']: r for r in map(json.loads, arc.extractfile(f'data/l0_datasets/{task}.jsonl'))}
    original, extended = rows(task,'original'), rows(task,'extended')
    if task in sc.FIN:
        eligible = [r for r in original.values() if sc.number(r['y_true']) is not None or sc.yesno(r['y_true'])]
        print(task, 'readable references',len(eligible),'/',len(original))
        for k in '123':
            print('route',k,'correct',sum(1-r['E'+k] for r in eligible), 'nonempty unreadable',
                  sum(bool(r['pred_'+k]) and sc.canonical(task,r['pred_'+k]) is None for r in eligible))
        if task=='FinanceBench':
            print('digit-free excerpts',sum(not re.search(r'\d',r['context_1']) for r in inputs.values()),
                  'of which readable gold',sum(not re.search(r'\d',inputs[r['id']]['context_1']) for r in eligible))
    for uid in ids:
        item = inputs[uid]
        for j in ('123' if task=='FinanceBench' else '13'):
            calls = [raw[uid,j,k] for k in range(6)]
            a = sc.l1_record(task,item,1 if j=='1' else 2,calls[0],calls[1:],allow_malformed=True)
            agree = all(a[k] == original[uid][k+('_' if k in ('pred','score') else '')+j]
                        for k in ('pred','score','E','A','B'))
            samples = [c['texts'][0] for c in calls[1:]]
            last = re.findall(r'<ans>((?:(?!<ans>).)*?)</ans>',a['raw_output'],re.S|re.I)[-1].strip()
            manual = probe.get(uid,'') if j=='3' else ''
            if manual:
                answers = [sc.extract(task, s) for s in samples]
                # In these examples only, compare manually read units, signs and yes/no answers.
                votes = [re.sub('^approximately ', '', s, flags=re.I).removesuffix(' destinations per continent') for s in answers]
                votes = [re.sub(r'^Yes\s+—.*','yes',s) for s in votes]
                print(uid, 'manual scalar', manual,'votes',sum(sc.ok(s,manual) for s in votes),
                      'E vs original',int(not sc.ok(manual,item['y_true'])), 'E vs Extended',int(not sc.ok(manual,extended[uid]['y_true'])))
            records.append(dict(task=task,id=uid,route=j,matched_cache=agree,question=item['text'],
                reference=item['y_true'], extracted=a['pred'], parsed=str(sc.canonical(task,a['pred'])),
                E=a['E'],A=a['A'],B=a['B'],votes=round(5*a['score']),extended_gold=extended[uid]['y_true'],
                extended_E=extended[uid]['E'+j], last_tag=last, manual_reading=manual,
                samples=json.dumps(samples,ensure_ascii=False),raw_output=a['raw_output'],
                early_excerpt=item['context_1'] if j=='1' else ''))
print('matches',sum(r['matched_cache'] for r in records),'/',len(records))
out=CODE/'results'/'parser_spotcheck.csv'
with out.open('w',encoding='utf-8-sig',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=records[0]);writer.writeheader();writer.writerows(records)
