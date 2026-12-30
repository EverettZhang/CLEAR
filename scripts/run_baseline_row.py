"""Run one of the nine main-table controls using the common replay and scoring code."""
import argparse
import csv

import _env
import numpy as np
from src.controls import MAIN_CONTROLS
from src.replay import JOBS, MET, PAPER, TASKS, evaluate
from src.report import pool

NAMES = {f'{j:02}': name for j,name in enumerate(MAIN_CONTROLS,1)}


def export_row(key, cells, out):
    name = NAMES[key]
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out/'draws.npz', columns=MET,
                        **{f'{s}__{t}':c[name] for (s,t),c in cells.items()})
    for c in cells.values():
        rel, errors = c[name][:,3:5].sum(0)
        c['quality__row'] = np.array([100*(1-errors/rel) if rel else np.nan])
    with (out/'summary.csv').open('w',newline='',encoding='utf8') as f:
        w = csv.writer(f)
        w.writerow(['task','method','Acc','RS','TS','E','A','B','Any','quality_pairs'])
        for t in (*TASKS, 'Overall'):
            tasks = TASKS if t=='Overall' else [t]
            acc = pool(cells, 'quality__row', tasks)[0]
            avg = pool(cells, name, tasks).mean(0)
            n = sum(int(np.isfinite(c['quality__row'][0])) for (_,task),c in cells.items() if task in tasks)
            w.writerow([t,name,acc if n else 'NA',*avg[:2],*avg[5:9],n])
    print(key,name,'Acc',round(acc,2) if n else '--','RS',round(avg[0],2),'TS',round(avg[1],2),'pairs',n,flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('row',choices=NAMES,help=str(NAMES))
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--strong-share',type=float,default=.50)
    args=ap.parse_args()
    name=NAMES[args.row]
    draws=2 if args.smoke else 500
    cells={}
    for s,t in JOBS:
        rng=np.random.default_rng(2027)
        perms=[rng.permutation(TASKS[t][0]) for _ in range(draws)]
        cells[s,t]=evaluate(s,t,'controls',perms,only=name,strong_share=args.strong_share)
    print(name,len(cells),'pairs, draws per pair',draws,flush=True)
    if not args.smoke:
        export_row(args.row,cells,PAPER/'rows'/args.row)


if __name__=='__main__':
    main()
