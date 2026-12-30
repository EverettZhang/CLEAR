"""Rebuild numerical appendix diagnostics from paired draws and frozen outputs."""
import _env
import csv, sys, subprocess, ctypes
from time import perf_counter
from collections import defaultdict
import numpy as np
from src.answers import inputs, SETTINGS, OUT
from src.scoring import CLASSES, FIN
from src.core import Grid, budget, CAPS, Window
from src.local import LocalRouter
from src.scheduler import pro
from src.replay import PAPER, TASKS, JOBS, METHODS, TAUS
from src.report import read_draws, pool, write, REPORT, aggregate
from src.controls import SHARES, EXTRA
from tools.cache import read, PAIRS


def timer(t):
    x,g,_=inputs('P0',t); grid=Grid(x); loc=LocalRouter(x,g); n=TASKS[t][1];b=budget(n)
    rng=np.random.default_rng(2027);values=[]
    with np.load(PAPER/'draws'/f'main__P0__{t}.npz') as f:
        ref=[f['actions__'+m] for m in METHODS]
    for d in range(500):
        s=rng.permutation(x.N)[:n];a=perf_counter();w=Window(grid,s,b);c=perf_counter();base=w.pass2();e=perf_counter()
        win=loc.window(s,b,loc.grid.counts(s));p=perf_counter();full=loc.run_window(s,win);q=perf_counter();stopped=pro(loc,s,full);r=perf_counter();bal=loc.run_window(s,win,loc.balance_gates(n));z=perf_counter()
        values.append([c-a,e-c,e-a,p-e+z-r,q-p,r-q,r-e])
        assert all(np.array_equal(action.action,v[d]) for action,v in zip((base,bal,stopped),ref))
    class Mem(ctypes.Structure):
        _fields_=[('cb',ctypes.c_ulong),('pf',ctypes.c_ulong),('peak',ctypes.c_size_t),('rest',ctypes.c_size_t*8)]
    info=Mem();info.cb=ctypes.sizeof(info)
    assert ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(info),info.cb)
    print(','.join(map(str,[t,*np.median(values,axis=0)*1000, info.peak/2**20])))


def diagnostics(main_only=False):
    D=read_draws(main_only=main_only);aggregate(D,main_only=main_only);comp=EXTRA[0]; rng=np.random.default_rng(2027999); boot=rng.integers(0,500,(2000,500))
    calls=[['setting','task','method','late_calls','USD','low','mid','high']];inc=[['setting','task','risk','sweeps','reversals','rebound']];group=defaultdict(lambda:np.zeros(5));near=[['setting','task','method','risk','mean','lo','hi','any']]
    for (s,t),cell in D.items():
        x,g,_=inputs(s,t);ix=np.arange(x.N);n=TASKS[t][1];pair,prompt=SETTINGS[s]
        early=[]
        for role in PAIRS[pair][:-1]:
            batch=read(OUT/f'{prompt}__{t}__{role}.jsonl')
            early.append(np.mean([[v['tok_in']+v['sampling_in'],v['tok_out']+v['sampling_out']] for v in batch],0)/1000)
        for m in REPORT:
            v=cell[m].mean(0); both=m in (*METHODS,'Local-first','Task masks only','Worst-case loss','Global-CRC','Cost-aware routing','Learn then Test','Grid penalty','Pareto test')
            charge=np.array([[.03,.07],[.04,.07],[.04,.07]])@early[0]
            if x.M==3: charge+=(np.array([[.086,.688],[.20,1.50],[.32,2.60]])@early[1])*(1 if both else n/x.N)
            calls.append([s,t,m,v[10],v[2],*(v[2]+charge)])
        for m in METHODS:
            for j,risk in enumerate('EAB'):
                q=cell[m][:,5+j];lo,hi=np.percentile(q[boot].mean(1),[2.5,97.5])
                near.append([s,t,m,risk,q.mean(),lo,hi,cell[m][:,8].mean()])
            a=cell['actions__'+m]; err=x.loss[ix,a,0]
            assert np.array_equal(err.sum(1),cell[m][:,4])
            groups={}
            if t in FIN: groups={'Finance flagged':x.g[:,2]>0,'Finance other':x.g[:,2]==0}
            if t=='HotpotQA': groups={'Hotpot A':x.g[:,1]>0,'Hotpot B':x.g[:,2]>0,'Hotpot neither':~x.g[:,1:].any(1)}
            if t=='AGNews':groups={c:x.gold==c for c in CLASSES[t]}
            for label,mask in groups.items():
                group[m,label]+=(500*x.N,500*mask.sum(),(a[:,mask]!=0).sum(),err[:,mask].sum(),500*(x.N-n))
        # Hold other thresholds fixed and lower the first threshold across all score levels.
        grid=Grid(x);cuts=np.unique(grid.cuts[:,1:],axis=0); curves=[]
        for threshold in [np.inf,1,.8,.6,.4,.2,0]:
            a=np.zeros((len(cuts),x.N),int)
            for j in reversed(range(1,x.M)):a[x.s[:,j]>=cuts[:,j-1,None]]=j+1
            a[:,x.s[:,0]>=threshold]=1
            curves.append(x.loss[ix,a].sum(1))
        y=np.array(curves);delta=np.diff(y,axis=0);turn=(delta.min(0)<0)&(delta.max(0)>0)
        rebound=np.where(turn,(y-np.minimum.accumulate(y,axis=0)).max(0)*100/x.N,0)
        for j,risk in enumerate('EAB'):
            inc.append([s,t,risk,len(cuts),turn[:,j].sum(),rebound[:,j].max()])
        inc.append([s,t,'Any',len(cuts),turn.any(1).sum(),rebound.max()])
        if (s,t)==('P0','FinQA'):
            print('P0 reversal',y[:3,((cuts[:,0]==np.inf)&(cuts[:,1]==0)),2].ravel())
    write('calls.csv',calls);write('risk_intervals.csv',near);write('reversals.csv',inc)
    print('Above limits', [v for v in near[1:] if v[4]>(10 if v[3]=='E' else 3)])
    write('subgroups.csv',[['method','group','share','coverage','contribution','conditional']]+[[m,g,100*b/a,100*c/b,100*d/e,100*d/c if c else np.nan] for (m,g),(a,b,c,d,e) in group.items()])
    tail=[['method','risk','mean','frequency','p95','p99','maxplus','condplus']]
    for m in REPORT:
        for j,k in enumerate('EAB'):
            u=100*CAPS[j];v=np.concatenate([cell[m][:,5+j] for cell in D.values()]);ex=v[v>u+1e-10]-u
            tail.append([m,k,v.mean(),100*len(ex)/len(v),*np.percentile(v,[95,99]),max(ex,default=0),ex.mean() if len(ex) else np.nan])
    write('tail.csv',tail)
    tau=[['tau','signed','mae','stopped','uncalled']]
    for t in TAUS:
        key='forecast__'+('CLEAR-Pro' if t==.9 else f'tau_{t:.2f}');r=np.concatenate([cell[key] for cell in D.values()]);v=r.sum(0);tau.append([t,100*v[1]/v[0],100*v[2]/v[0],100*r[:,3].mean(),v[0]])
    write('forecast.csv',tau)
    cap=[['share','Rev','Tok','base','bal','pro']]
    for frac in SHARES:
        m=comp if frac=='.50' else 'Transfer '+frac
        v=pool(D,m).mean(0);cap.append([100*float(frac),*v[:2],*[pool(D,k).mean(0)[0]-v[0] for k in METHODS]])
    write('caps.csv',cap)
    sets=[['setting','method','Rev','low','high','Tok','lowTS','highTS']]
    for s in (*SETTINGS,'P1+P2','Finance','Classification','HotpotQA'):
        subset={(p,t):c for (p,t),c in D.items() if (p==s or (s=='P1+P2' and p in ('P1','P2')) or (s=='Finance' and t in FIN) or (s=='Classification' and t in CLASSES) or (s=='HotpotQA' and t==s))}
        for m in METHODS:
            delta=(pool(subset,m)-pool(subset,comp))[:,:2];v=delta[boot].mean(1);sets.append([s,m,*np.column_stack([delta.mean(0),*np.percentile(v,[2.5,97.5],axis=0)]).ravel()])
    write('settings.csv',sets)
    if main_only:
        paired=[['method','control','dRev','Rev_low','Rev_high','dTok','Tok_low','Tok_high']]
        for m in METHODS:
            delta=(pool(D,m)-pool(D,comp))[:,:2]
            lo,hi=np.percentile(delta[boot].mean(1),[2.5,97.5],axis=0)
            paired.append([m,comp,*np.column_stack([delta.mean(0),lo,hi]).ravel()])
        write('paired.csv',paired)
        return
    sens=[['method','factor','scale','Rev','Tok','dRev','dTok','Any']]
    for m in METHODS:
        base=pool(D,m).mean(0)
        for factor in ['audit','E','A','B','cap','k','length']:
            if factor in ['cap','k','length'] and m!={'cap':'CLEAR','length':'CLEAR-Balance','k':'CLEAR-Pro'}[factor]:continue
            variants={.5:factor+'_half__'+m,.75:factor+'_low__'+m,1:m,1.25:factor+'_up__'+m,1.5:factor+'_high__'+m}
            if factor=='cap':variants={.5:'Cap 0.50',.75:'Cap 0.75',1:m}
            if factor=='k':variants={.5:'k_half',1:m,2:'k_double'}
            if factor=='length':variants={0:'No length preference',1:m,2:'Strong'}
            for level,k in variants.items():
                v=pool(D,k).mean(0);sens.append([m,factor,level,*v[:2],*(v[:2]-base[:2]),v[2 if len(v)==3 else 8]])
    write('sweep.csv',sens)
    print('Saved',len(sens)-1,'sensitivity rows',len(calls)-1,'accounting rows')

if __name__=='__main__':
    if len(sys.argv)==1: diagnostics()
    elif sys.argv[1]=='time':
        with (PAPER/'timing.csv').open('w',encoding='utf8') as f:
            print('task,pass1,pass2,base,bal,pruned_recovery,forecast_stop,pro,peak',file=f)
            for task in TASKS:
                line=subprocess.check_output([sys.executable,'-B','-X','utf8',__file__,task],text=True).strip();print(line,flush=True);print(line,file=f,flush=True)
    else:timer(sys.argv[1])
