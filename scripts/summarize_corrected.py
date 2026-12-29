"""Check the frozen calls, then compare the two corrected runs to the previous replay."""
from collections import Counter
import csv
import json
import math
import sys

import run_clear_v2_eval as ev
import numpy as np
from rebuild_answers import ROOT, BASE, PROTOCOLS
from src.clear_plus import compute_cap1
from src.scoring import FIN, bonus, canonical
from tools.cache import PAIRS, load, read

PRO, CLIP = 'CLEAR-Pro', 'Scan-S5clip'
RUNS = {'previous': ROOT.parent/'clear_replay', 'original': ROOT/'original', 'reviewed': ROOT/'reviewed'}


def table(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def compare_luna():
    # Diagnostic only. Run after both replays, never import model-specific corrections into routing.
    current = {(r['task'], r['id'], r['role']): r for r in read(ROOT/'answers_P0.jsonl')}
    differences = []
    with (ROOT.parent/'p0_luna/answers.jsonl').open(encoding='utf8') as f:
        for old in map(json.loads, f):
            t, uid, role = old['task'], old['id'], old['role']
            new = current[t, uid, role]
            if new['correct'] != old['correct'] or new['votes'] != old['votes']:
                differences.append(dict(task=t, id=uid, role=role, question=old['question'],
                                        old_pred=old['old_pred'], luna_pred=old['pred'], pred=new['pred'],
                                        luna_correct=old['correct'], reviewed_correct=new['correct'],
                                        luna_votes=old['votes'], votes=new['votes'], luna_hold=old['hold']))
    print('P0 vs Luna', len(differences), 'different records,',
          sum(r['luna_correct'] != r['reviewed_correct'] for r in differences), 'labels,',
          sum(r['luna_votes'] != r['votes'] for r in differences), 'vote counts')
    ev._write_csv(ROOT/'luna_p0_differences.csv', differences)


def check_inputs():
    totals, changed, gates = {}, [], []
    for prompt in ('P0', 'P1', 'P2'):
        answers = {}
        for row in read(ROOT/f'answers_{prompt}.jsonl'):
            t, role, uid = row['task'], row['role'], row['id']
            answers[t, role, uid] = row
            p, samples = row['pred'], row['samples']
            assert len(samples) == 5
            assert row['votes'] == sum(bonus(t, a, p) for a in samples if a and p)
            delta = row['correct'] - row['old_correct']
            vote_change = row['old_votes'] != row['votes']
            counts = totals.setdefault(t, Counter())
            counts.update(N=1, old=row['old_correct'], parsed=row['parsed_correct'], reviewed=row['correct'],
                          gained=int(delta > 0), lost=int(delta < 0), votes_changed=int(vote_change),
                          zero_to_five=int(row['old_votes'] == 0 and row['votes'] == 5))
            if delta or vote_change or row['parsed_correct'] != row['correct']:
                changed.append(dict(prompt=prompt, **{k: v for k, v in row.items() if k != 'samples'}))

        for pair, pr in ev.SETTINGS:
            if pr != prompt:
                continue
            for t in ev.tasks_for(prompt):
                old = load(BASE/'original/data/cascades', t, pair, pr)
                x = load(ROOT/'data/original', t, pair, pr)
                assert x.N == ev.TASKS[t][0]
                for attr in ('ids', 'tok', 'g', 'gold'):
                    assert np.array_equal(getattr(x, attr), getattr(old, attr)), (pair, pr, t, attr)
                with np.load(ROOT/'sample_stats'/f'{t}__{pair}__{pr}.npz') as stats:
                    assert np.array_equal(stats['ids'], x.ids)
                    margin = stats['margin']
                for j, role in enumerate(PAIRS[pair]):
                    rows = [answers[t, role, uid] for uid in x.ids]
                    for data, field in ((old.pred[:, j], 'old_pred'), (x.pred[:, j], 'pred'),
                                        (old.s[:, j]*5, 'old_votes'), (x.s[:, j]*5, 'votes'),
                                        (margin[:, j], 'margin'), (1-old.loss[:, j+1, 0], 'old_correct'),
                                        (1-x.loss[:, j+1, 0], 'parsed_correct')):
                        assert np.array_equal(data, [r[field] for r in rows]), (pair, pr, t, role, field)
                for protocol in PROTOCOLS[1:] if t in FIN else ('reviewed',):
                    y = load(ROOT/'data'/protocol, t, pair, pr)
                    for attr in ('ids', 'pred', 's', 'e', 'tok', 'g'):
                        assert np.array_equal(getattr(x, attr), getattr(y, attr)), (pair, pr, t, attr, protocol)
                    if t in FIN:
                        assert np.array_equal(x.loss[:, :, 1], y.loss[:, :, 1])
                for j, role in enumerate(PAIRS[pair]):
                    assert np.array_equal(1-y.loss[:, j+1, 0], [answers[t, role, uid]['correct'] for uid in x.ids])
                if t in FIN:
                    router = ev.ClearPlusRouter(x, PRO, sample_margin=margin)
                    b = ev.budget(ev.TASKS[t][1])
                    caps = compute_cap1(x, b, router.spec, router.grid)
                    grid, _, _ = router._get_grid_and_cap1(b)
                    agree = sum(bool(p and q) and canonical(t, p) == canonical(t, q)
                                for p, q in x.pred[:, :2]) if x.M == 3 else ''
                    gates.append(dict(setting=f'{pair}/{pr}', task=t, N=x.N, budget_E=b[0],
                                      answer_agreement=agree, candidates=int((router.grid.table > 0).sum(1).max()),
                                      min_candidates=math.ceil(x.N/(router.spec.gamma_E*b[0])),
                                      max_E_cap=int(caps[:, 0].max()), after_pruning=int((grid.table > 0).sum(1).max())))
    summary = [dict(task=t, **totals[t]) for t in ev.TASK_ORDER]
    for row in summary + gates:
        print(row, flush=True)
    ev._write_csv(ROOT/'answer_by_task.csv', summary)
    ev._write_csv(ROOT/'answer_changes.csv', changed)
    ev._write_csv(ROOT/'candidate_counts.csv', gates)


def check_outputs():
    comparisons, finance, checks = [], [], {}
    previous = {(r['setting'], r['task'], r['method']): r
                for r in table(RUNS['previous']/'main_by_setting_task.csv')}
    for name, folder in RUNS.items():
        pairs = [r for r in table(folder/'paired.csv') if r['child'] == PRO and r['parent'] == CLIP]
        data = {(r['setting'], r['task'], r['method']): r for r in table(folder/'main_by_setting_task.csv')}
        assert data.keys() == previous.keys()
        safety = json.loads((folder/'safety_v2.json').read_text(encoding='utf8'))
        assert safety['all_passed'] and safety['draws'] == ev.DRAWS and safety['seed'] == ev.BLIND_SEED
        if name != 'previous':
            assert safety['rerun_controls'] and safety['protocol'] == name
            for k, row in data.items():
                if k[1] in ('AGNews', 'SST-2'):
                    for field in ('saved', 'tok', 'E', 'A', 'B', 'usd_1k'):
                        assert abs(float(row[field])-float(previous[k][field])) < 1e-9, (name, k, field)
        relay_matches = 0
        diffs = {}
        for p, pr in ev.SETTINGS:
            st = f'{p}/{pr}'
            for t in ev.tasks_for(pr):
                pro, clip = data[st, t, PRO], data[st, t, CLIP]
                with np.load(folder/'ckpt'/f'orig__{p}__{pr}__{t}.npz') as z:
                    diffs[st, t] = np.stack([z[PRO+'__'+k]-z[CLIP+'__'+k] for k in ('saved', 'tok')])
                    assert diffs[st, t].shape == (2, ev.DRAWS)
                    for row in (pro, clip):
                        for k in ('saved', 'tok', 'E', 'A', 'B', 'over'):
                            assert abs(z[row['method']+'__'+k].mean()-float(row[k])) < 1e-9
                    if t not in FIN:
                        continue
                    if t == 'FinanceBench':
                        relay_matches += sum(np.logical_and.reduce([
                            z[PRO+'__'+k] == z['Relay-Scan__'+k] for k in ('saved', 'tok', 'E', 'A', 'B')]))
                    finance.append(dict(protocol=name, task=t, setting=st, saved=pro['saved'], tok=pro['tok'],
                                        clip_saved=clip['saved'], clip_tok=clip['tok'],
                                        dSaved=diffs[st, t][0].mean(), dTok=diffs[st, t][1].mean(),
                                        pass1_saved=pro['p1_saved'], pass1_tok=z[PRO+'__pass1_tok'].mean(),
                                        later_tok=float(pro['tok'])-z[PRO+'__pass1_tok'].mean(),
                                        local_rec=pro['local_rec'], joint_rec=pro['joint_rec'],
                                        calls_pct=pro['calls_pct'], clip_calls_pct=clip['calls_pct']))
        scopes = {'All': ev.TASK_ORDER, 'No SST-2': [t for t in ev.TASK_ORDER if t != 'SST-2'],
                  'QA only': ev.TASK_ORDER[:3], 'Finance': FIN}
        idx = np.random.default_rng(ev.BOOT_SEED).integers(0, ev.DRAWS, (ev.BOOT_REPS, ev.DRAWS))
        for r in pairs:
            ts = scopes.get(r['scope'], [r['scope']])
            groups = [[v for (st, t), v in diffs.items() if st == s and t in ts] for s in ev.SETTING_NAMES]
            result = np.mean([np.mean(g, axis=0) for g in groups if g], axis=0)
            for k, a in zip(('saved', 'tok'), result):
                assert np.allclose(ev._boot_ci(a, idx), [float(r[k+s]) for s in ('', '_lo', '_hi')],
                                   atol=1e-9, rtol=0)
            comparisons.append(dict(protocol=name, **r))
        sst = np.mean([diffs[f'{p}/{pr}', 'SST-2'][1].mean()/len(ev.tasks_for(pr)) for p, pr in ev.SETTINGS])
        all_tok = float(next(r['tok'] for r in pairs if r['scope'] == 'All'))
        checks[name] = dict(setting_tasks=len(diffs), method_rows=len(data), FB_relay_equal_draws=int(relay_matches),
                            SST2_share_of_dTok=100*sst/all_tok, loo_checks=safety['loo_total_checks_all7'],
                            all_passed=safety['all_passed'])
        print(name, checks[name])
    ev._write_csv(ROOT/'paired_comparison.csv', comparisons)
    ev._write_csv(ROOT/'finance_routes.csv', finance)
    (ROOT/'validation.json').write_text(json.dumps(checks, indent=2), encoding='utf8')


if __name__ == '__main__':
    check_inputs()
    if '--inputs' not in sys.argv:
        check_outputs()
        compare_luna()
