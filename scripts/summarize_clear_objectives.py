"""Within-setting means, then equal setting weights. Paired draw bootstrap."""
import csv
import numpy as np
from replay_clear_objectives import OUT, NAMES, MET, ev


def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


root = OUT/'eval'
ix = np.random.default_rng(ev.BOOT_SEED).integers(0,ev.DRAWS,size=(ev.BOOT_REPS,ev.DRAWS))
interval = lambda a: np.quantile(a[ix].mean(1),[.025,.975])
comparisons = [('Balance','Balance-v1'),('Balance','Paper-Bal'),('Balance','Local-first'),
               ('Balance','All-exposed'),('Pro','Pro-v1'),('Pro','Pro-static'),
               ('Pro','Pro-feedback'),('Pro','Balance'),('Pro','Local-first'),('Pro','Paper-Pro'),
               ('Pro','Same-count-random'),('Pro','Same-count-cheapest'),('Pro','CLEAR'),('Balance','CLEAR')]
archived = {'CLEAR':'CLEAR(orig)','Paper-Bal':'CLEAR-Bal','Paper-Pro':'CLEAR-Pro'}
scopes = [('All',ev.TASK_ORDER),('Finance',ev.TASK_ORDER[:2]),('No SST-2',[t for t in ev.TASK_ORDER if t!='SST-2'])]
scopes += [(t,[t]) for t in ev.TASK_ORDER]
summary,paired,agreement,verification = [],[],[],[]
for protocol in ('original','reviewed'):
    path = root/protocol
    records = read(path/'detail.csv')
    ref = {(r['setting'],r['task'],r['method']):r for r in read(OUT.parent/'clear_corrected'/protocol/'main_by_setting_task.csv')}
    for r in records:
        m = r['method']
        if m in archived:
            v = ref[r['setting'],r['task'],archived[m]]
            dif = {k:float(r[k])-float(v[k]) for k in ('saved','tok','E','A','B')}
            agreement.append(dict(protocol=protocol,setting=r['setting'],task=r['task'],method=m,**dif))
    checks = read(path/'checks.csv')
    counts = {k:sum(int(a[k]) for a in checks) for k in ['loo','dom','budget_exceed','p1_revised','mask_diff','flip_diff']}
    largest = max(abs(row[k]) for row in agreement if row['protocol']==protocol for k in ('saved','tok','E','A','B'))
    verification.append(dict(protocol=protocol,pairs=len(checks),max_delta=largest,**counts))
    print(verification[-1])
    stats = {}
    for a,b in ev.SETTINGS:
        for t in ev.tasks_for(b):
            with np.load(path/f'{a}__{b}__{t}.npz') as f:
                mat = np.stack([f[m] for m in NAMES])
            acc = 100*(1-mat[:,:,MET.index('errors')].sum(1)/mat[:,:,MET.index('active')].sum(1))
            stats[a,b,t] = mat,acc
    for scope,tasks in scopes:
        samples,qualities = [],[]
        for a,b in ev.SETTINGS:
            parts = [stats[a,b,t] for t in ev.tasks_for(b) if t in tasks]
            if parts:
                samples.append(np.mean([z[0] for z in parts],axis=0))
                qualities.append(np.mean([z[1] for z in parts],axis=0))
        mean = np.mean(samples,axis=0)
        acc = np.mean(qualities,axis=0)
        def hits(m):
            return sum(float(r['remote_hits']) for r in records if r['task'] in tasks and r['method']==m)
        for i,m in enumerate(NAMES):
            row = dict(protocol=protocol,scope=scope,method=m,accuracy=acc[i],**dict(zip(MET,mean[i].mean(0))))
            row['retained'] = 100*hits(m)/hits('Local-first') if m.startswith(('Pro','Same-count')) else ''
            row['B_lo'],row['B_hi'] = interval(mean[i,:,MET.index('B')])
            summary.append(row)
            if scope=='All':
                print(m,*(f'{k}={row[k]:.3f}' for k in ('saved','tok','calls','accuracy')))
        for m,ref_name in comparisons:
            diff = mean[NAMES.index(m)]-mean[NAMES.index(ref_name)]
            row = dict(protocol=protocol,scope=scope,method=m,against=ref_name)
            for k in ['saved','tok','calls','E','A','B']:
                x = diff[:,MET.index(k)]
                row[k] = x.mean()
                if k in ('saved','tok'):
                    row[k+'_lo'],row[k+'_hi'] = interval(x)
            paired.append(row)
for filename,rows in [('summary',summary),('paired',paired),('archive_delta',agreement),('checks',verification)]:
    ev._write_csv(root/f'{filename}.csv',rows)
