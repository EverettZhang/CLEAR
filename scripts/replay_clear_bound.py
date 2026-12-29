"""Compare the deterministic stopping bound to the forecast on the exact same CPU draws."""
from replay_clear_objectives import (ev, OUT, CostRouter, BalanceRouter, membership, budget, np,
    ProcessPoolExecutor, as_completed, queue, sequential_keep, argparse, perf_counter)
from src.clear_objectives import guaranteed_keep

names = ['Pro-90','Price-only-90','Pro','Balance','Local-first']
met = 'saved tok calls active errors E A B hits'.split()


def job(args):
    pair,pr,t,mode,folder = args
    x,tok,_,margin = ev.load_task_data(ev.MAIN_PROTOCOL,pair,pr,t)
    n = ev.TASKS[t][1]
    b = budget(n)
    router = CostRouter(x,margin)
    bal = BalanceRouter(x,margin,n)
    draws,seed = (2,2026) if mode=='smoke' else (500,2027)
    rng = np.random.default_rng(seed)
    ix = np.arange(x.N)
    data = np.empty((len(names),draws,len(met)))
    masked = 0
    for d in range(draws):
        S = rng.permutation(x.N)[:n]
        audit = membership(x.N,S)
        sums = router.grid.counts(S)
        full = router.run(S,b,counts=sums)
        rows,_,_,c,order,p = queue(router,S,b,full.called)
        def observed(i):
            return full.action[i]!=0
        exact = guaranteed_keep(S,x.N,rows,p,c,router.tie,observed)
        cheapest = guaranteed_keep(S,x.N,rows,np.zeros_like(p),c,router.tie,observed)
        forecast = sequential_keep(S,x.N,rows,p,order,observed)
        decisions = [router.restrict(full,keep) for keep in (exact,cheapest,forecast)]
        decisions.extend([bal.run(S,b,counts=sums),full])
        for m,dec in enumerate(decisions):
            active = dec.action!=0
            errors = x.loss[ix,dec.action].sum(0)
            data[m,d] = [100*active.mean(),100*tok[~dec.called].sum()/tok.sum(),100*dec.called.mean(),
                         active.sum(),errors[0],*(100*errors/(x.N-n)),(active & dec.called & ~audit).sum()]
        assert (10*data[:2,d,-1]>=9*data[-1,d,-1]).all()
        assert ((decisions[0].action==0)|(decisions[0].action==full.action)).all()
        if d==0:
            blind = CostRouter(*ev._hide_batch_and_margin(x,margin,audit,audit))
            rr,_,_,cc,_,pp = queue(blind,S,b,blind.run(S,b).called)
            visible = CostRouter(*ev._hide_batch_and_margin(x,margin,audit,exact)).run(S,b)
            replay = guaranteed_keep(S,x.N,rr,pp,cc,blind.tie,lambda i:visible.action[i]!=0)
            masked = int((replay!=exact).sum()+(router.restrict(visible,replay).action!=decisions[0].action).sum())
    if mode=='eval':
        with np.load(OUT/'eval'/ev.MAIN_PROTOCOL/f'{pair}__{pr}__{t}.npz') as prior:
            for i in [2,3,4]:
                assert np.array_equal(data[i,:,:3],prior[names[i]][:,:3])
    np.savez_compressed(folder/f'{pair}__{pr}__{t}.npz',**dict(zip(names,data)))
    return (pair,pr,t),data,masked


def summarize(parts,out):
    idx = np.random.default_rng(ev.BOOT_SEED).integers(0,500,size=(ev.BOOT_REPS,500))
    rows,stats = [],[]
    for scope,tasks in [('All',ev.TASK_ORDER),('Finance',ev.TASK_ORDER[:2])]+[(t,[t]) for t in ev.TASK_ORDER]:
        settings,acc,pool = [],[],[]
        for a,pr in ev.SETTINGS:
            items = [parts[a,pr,t] for t in ev.tasks_for(pr) if t in tasks]
            if items:
                y = np.stack(items)
                pool.extend(items)
                settings.append(y.mean(0))
                acc.append(100*(1-y[:,:,:,4].sum(2)/y[:,:,:,3].sum(2)).mean(0))
        x = np.mean(settings,axis=0)
        h = np.concatenate(pool,axis=1)[:,:,-1]
        for i,name in enumerate(names):
            retained = h[i,h[-1]>0]/h[-1,h[-1]>0]
            row = dict(scope=scope,method=name,accuracy=np.mean(acc,0)[i],**dict(zip(met,x[i].mean(0))))
            if name!='Balance':
                row.update(retained=100*h[i].sum()/h[-1].sum(),minimum=100*retained.min(),
                           violations=int((10*h[i]<9*h[-1]).sum()),nonzero=int((h[-1]>0).sum()))
            rows.append(row)
            if scope=='All':
                print(name,*(f'{k}={v:.4f}' for k,v in row.items() if k not in ('method','scope')))
        for i in (1,2,3,4):
            r = dict(scope=scope,method=names[0],against=names[i])
            for j,key in enumerate(met[:3]):
                diff = x[0,:,j]-x[i,:,j]
                r[key] = diff.mean()
                r[key+'_lo'],r[key+'_hi'] = np.quantile(diff[idx].mean(1),[.025,.975])
            stats.append(r)
    ev._write_csv(out/'summary.csv',rows)
    ev._write_csv(out/'paired.csv',stats)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=['smoke','eval'])
    parser.add_argument('--corrected',required=True,choices=['original','reviewed'])
    args = parser.parse_args()
    out = OUT/'bound'/args.mode/args.corrected
    out.mkdir(exist_ok=True,parents=True)
    jobs = [(a,p,t,args.mode,out) for a,p in ev.SETTINGS for t in ev.tasks_for(p)]
    if args.mode=='smoke':
        jobs = [jobs[j] for j in (0,1,2,3,4,10)]
    start = perf_counter()
    parts = {}
    with ProcessPoolExecutor(5) as pool:
        for i,f in enumerate(as_completed([pool.submit(job,j) for j in jobs]),1):
            key,a,diff = f.result()
            parts[key] = a
            print(i,len(jobs),key,'mask_diff',diff,round(perf_counter()-start,1),flush=True)
            assert diff==0
    if args.mode=='eval':
        summarize(parts,out)
