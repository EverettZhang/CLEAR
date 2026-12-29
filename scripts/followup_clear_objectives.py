"""HotpotQA risk B on the same additional draws, with optional direct Pro measurements."""
import sys
from replay_clear_objectives import (OUT, CostRouter, BalanceRouter, ev, np, budget,
                                     ProcessPoolExecutor, queue, sequential_keep)
from src.clear_objectives import guaranteed_keep

direct = '--direct' in sys.argv
methods = ['Balance','Local-first'] + (['Pro','Pro-90'] if direct else [])
draws = 3 if '--smoke' in sys.argv else 20000


def follow(pair_prompt):
    p, q = pair_prompt
    x, _, _, margin = ev.load_task_data(ev.MAIN_PROTOCOL, p, q, "HotpotQA")
    n = ev.TASKS[x.task][1]
    b = budget(n)
    bal = BalanceRouter(x, margin,n)
    local = CostRouter(x, margin)
    rng = np.random.default_rng(2027)
    for _ in range(500):
        rng.permutation(x.N)
    ix = np.arange(x.N)
    result = np.empty((len(methods), draws))
    for i in range(draws):
        S = rng.permutation(x.N)[:n]
        c = local.grid.counts(S)
        d = bal.run(S, b, counts=c)
        l = local.run(S, b, counts=c)
        decisions = [d,l]
        if direct:
            rows,_,_,cost,order,prob = queue(local,S,b,l.called)
            def released(k):
                return l.action[k] != 0
            pred = sequential_keep(S,x.N,rows,prob,order,released)
            bound = guaranteed_keep(S,x.N,rows,prob,cost,local.tie,released)
            decisions.extend(local.restrict(l,keep) for keep in (pred,bound))
            hits = l.action[rows] != 0
            assert 10*(hits & bound[rows]).sum() >= 9*hits.sum()
        for j, dec in enumerate(decisions):
            result[j, i] = 100*x.loss[ix, dec.action, 2].sum()/(x.N-n)
        if direct:
            assert (result[2:,i] <= result[1,i]).all()
        if (i+1) % 1000 == 0 or i+1 == draws:
            print(p,q,i+1,result[:,:i+1].mean(1),flush=True)
    return result


if __name__ == "__main__":
    assert ev.CORRECTED
    with ProcessPoolExecutor(5) as pool:
        samples = list(pool.map(follow, ev.SETTINGS))
    if draws == 3:
        sys.exit(0)
    samples.append(np.mean(samples,axis=0))
    # Joint draw-index bootstrap, identical sequence to clear_diagnostics.py, in chunks.
    rng = np.random.default_rng(ev.BOOT_SEED)
    values = np.stack(samples)
    estimates = []
    for i in range(ev.BOOT_REPS//20):
        ii = rng.integers(0,draws,size=(20,draws))
        estimates.append(np.stack([a[ii].mean(1) for a in values.reshape(-1,draws)]))
    ci = np.quantile(np.concatenate(estimates,axis=1),[.025,.975],axis=1).reshape(2,len(samples),len(methods))
    rows = []
    for i, s in enumerate([*ev.SETTING_NAMES, "Mean"]):
        for j, m in enumerate(methods):
            r = dict(setting=s, method=m, draws=draws, B=values[i,j].mean(),
                     lower=ci[0,i,j], upper=ci[1,i,j])
            rows.append(r)
            print(r,flush=True)
    name = "hotpot_direct.csv" if direct else "hotpot_followup.csv"
    ev._write_csv(OUT/"eval"/ev.MAIN_PROTOCOL/name,rows)
