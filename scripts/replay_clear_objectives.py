"""Main and sensitivity replays, always with the rebuilt predictions and vote margins."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from time import perf_counter
import run_clear_v2_eval as ev
import numpy as np
import stageC_final_blind as stage
from src.clear_plus import ClearPlusRouter
from src.core import budget, membership
from src.clear_objectives import BalanceRouter, CostRouter, queue, sequential_keep, static_keep, price_order

OUT = ev.CODE_DIR/'results/clear_objectives'
NAMES = ['CLEAR','Paper-Bal','Paper-Pro','Balance-v1','Pro-v1','Local-first','Balance',
         'All-exposed','Pro-feedback','Pro-static','Pro','Same-count-cheapest','Same-count-random']
MET = 'saved tok calls active errors E A B over p1 remote_hits remote_calls'.split()


def job(args):
    pair, prompt, task, mode, folder = args
    seed, draws, verify = {'smoke':(2026,2,1),'dev':(2026,200,1),'eval':(2027,500,50)}[mode]
    x,tok,usd,margin = ev.load_task_data(ev.MAIN_PROTOCOL,pair,prompt,task)
    n = ev.TASKS[task][1]
    b = budget(n)
    rng = np.random.default_rng(seed)
    ctrl = np.random.default_rng(seed)
    with np.load(ev.SAMPLE_STATS_DIR/f'{task}__{pair}__{prompt}.npz') as stats:
        ctx = stage.make_context(x,pair,prompt,stats,dict(main_tok=tok,usd_per_item=usd))
    base = stage.SBRunner(ctx,stage.SB_MAP['CLEAR(orig)'],b)
    paper_b = ClearPlusRouter(x,'CLEAR-Pro-Bal',margin)
    paper_p = ClearPlusRouter(x,'CLEAR-Pro',margin)
    previous = CostRouter(x,margin,reserve=b//2)
    bal = BalanceRouter(x,margin,n)
    initial = BalanceRouter(x,margin,n,all_exposed=True)
    core = CostRouter(x,margin)
    ix = np.arange(x.N)
    log = {m:np.empty((draws,len(MET))) for m in NAMES}
    checks = dict(loo=0,dom=0,budget_exceed=0,p1_revised=0,mask_diff=0,flip_diff=0)
    for d in range(draws):
        S = rng.permutation(x.N)[:n]
        audit = membership(x.N,S)
        counts = core.grid.counts(S)
        local = core.run(S,b,counts=counts)
        balanced = bal.run(S,b,counts=counts)
        rows,p,c0,c,order,proj = queue(core,S,b,local.called)
        fixed = static_keep(S,x.N,rows,p,c0,core.tie)
        priced = static_keep(S,x.N,rows,proj,c,core.tie)
        feedback = sequential_keep(S,x.N,rows,p,price_order(core.tie,rows,c,p),lambda i:local.action[i]!=0)
        keep = sequential_keep(S,x.N,rows,proj,order,lambda i:local.action[i]!=0)
        pro = core.restrict(local,keep)
        def same_count(indices):
            chosen = audit.copy()
            chosen[rows[indices[:keep.sum()-n]]] = True
            return core.restrict(local,chosen)
        decisions = [base.run(S,b),paper_b.run(S,b,counts=counts),paper_p.run(S,b,counts=counts),
                     previous.run(S,b,counts=counts),core.restrict(local,fixed),local,balanced,
                     initial.run(S,b,counts=counts),core.restrict(local,feedback),core.restrict(local,priced),pro,same_count(np.lexsort((core.tie[rows],c))),
                     same_count(ctrl.permutation(len(rows)))]
        for m,dec in zip(NAMES,decisions,strict=True):
            active = dec.action!=0
            err = x.loss[ix,dec.action].sum(0)
            risk = err/(x.N-n)
            remote = dec.called & ~audit
            log[m][d] = (100*active.mean(),100*tok[~dec.called].sum()/tok.sum(),
                         100*dec.called.mean(),active.sum(),err[0],*(100*risk),
                         100*int((risk>np.array(ev.CAPS)+1e-12).any()),100*(dec.p1!=0).mean(),
                         (remote & active).sum(), remote.sum())
        assert ((pro.action==0)|(pro.action==local.action)).all()
        assert np.array_equal(pro.p1,local.p1) and not ((pro.action==x.M)&~pro.called).any()
        if d<verify:
            for model,dec in [(bal,balanced),(core,local)]:
                v = ev._verify_loo_independent(model,S,b,dec,counts=counts)
                checks['loo'] += v['total']
                for k in ('dom','budget_exceed','p1_revised'):
                    checks[k] += v[k]
        if d==0:
            # Rebuild the queue with all unseen late outputs masked. Resolve only the selected prefix.
            hidden = ev._hide_batch_and_margin(x,margin,audit,audit)
            blind = CostRouter(*hidden)
            z = queue(blind,S,b,blind.run(S,b).called)
            checks['mask_diff'] += int(any(not np.array_equal(u,v) for u,v in zip(z,(rows,p,c0,c,order,proj))))
            visible = CostRouter(*ev._hide_batch_and_margin(x,margin,audit,keep))
            final = visible.run(S,b)
            latter = sequential_keep(S,x.N,z[0],z[5],z[4],lambda i:final.action[i]!=0)
            bb = BalanceRouter(*hidden,n).run(S,b)
            bc = BalanceRouter(*ev._hide_batch_and_margin(x,margin,audit,balanced.called),n).run(S,b)
            checks['mask_diff'] += int((bb.called!=balanced.called).sum() + (bc.action!=balanced.action).sum()
                                      + (latter!=keep).sum() + (core.restrict(final,latter).action!=pro.action).sum())
            flipped = ev._flip_unaudited(x,audit)
            fc = CostRouter(flipped,margin)
            fl = fc.run(S,b)
            fq = queue(fc,S,b,fl.called)
            fk = sequential_keep(S,x.N,fq[0],fq[5],fq[4],lambda i:fl.action[i]!=0)
            fb = BalanceRouter(flipped,margin,n).run(S,b)
            checks['flip_diff'] += int((fk!=keep).sum() + (fb.called!=balanced.called).sum()
                                      + (fb.action!=balanced.action).sum() + (fc.restrict(fl,fk).action!=pro.action).sum())
            assert np.array_equal(fixed,core.allocate(S,b,local.called)[0])
    meta = dict(setting=pair+'/'+prompt,task=task,batch=x.N,audit=n,seed=seed,draws=draws)
    result = []
    for name,a in log.items():
        m = dict(zip(MET,a.mean(0)))
        result.append(dict(**meta,method=name,**m,accuracy=100*(1-m['errors']/m['active'])))
    np.savez_compressed(folder/f'{pair}__{prompt}__{task}.npz',**log)
    return result,dict(**meta,**checks)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=['smoke','dev','eval'])
    parser.add_argument('--corrected',required=True,choices=['original','reviewed'])
    parser.add_argument('--workers',type=int,default=6)
    args = parser.parse_args()
    print('Inputs',ev.PROTOCOLS[ev.MAIN_PROTOCOL],ev.SAMPLE_STATS_DIR,flush=True)
    out = OUT/args.mode/args.corrected
    out.mkdir(parents=True,exist_ok=True)
    jobs = [(a,p,t,args.mode,out) for a,p in ev.SETTINGS for t in ev.tasks_for(p)]
    if args.mode=='smoke':
        jobs = [jobs[i] for i in (0,1,2,3,4,10)]
    start = perf_counter()
    rows,checks = [],[]
    with ProcessPoolExecutor(args.workers) as pool:
        for i,f in enumerate(as_completed([pool.submit(job,j) for j in jobs]),1):
            part,chk = f.result()
            rows.extend(part)
            checks.append(chk)
            print(i,len(jobs),chk,round(perf_counter()-start,1),flush=True)
    ev._write_csv(out/'detail.csv',sorted(rows,key=lambda r:(r['method'],r['setting'],r['task'])))
    ev._write_csv(out/'checks.csv',sorted(checks,key=lambda r:(r['setting'],r['task'])))
    for name in NAMES:
        sub = [r for r in rows if r['method']==name]
        print(name,*(f'{k}={np.mean([np.mean([r[k] for r in sub if r["setting"]==s]) for s in {r["setting"] for r in sub}]):.3f}' for k in ['saved','tok','accuracy','calls']))
    print('complete',len(rows),round(perf_counter()-start,1),'s',flush=True)


if __name__=='__main__':
    main()
