"""Run six disjoint Terra P2 shards, keeping the original question order and seeds."""
import json
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.cache import read, resume, write

base = Path('data/p2_split')
shards = [base / k for k in 'abcdef']
tasks = ['HotpotQA', 'FinQA']
paths = {t: Path(f'data/l1_cache/{t}__terra__gpt-6.1-terra__P2.jsonl') for t in tasks}
blocked = {'5ab3f6935542992339550019'}


def merge():
    for f in paths.values():
        for p in (f, f.with_suffix('.parts.jsonl'), f.with_suffix('.failures.jsonl')):
            rows = resume(p)
            for folder in shards:
                rows.extend(resume(folder/p))
            unique = {(r['id'], r.get('part')): r for r in rows}
            write(p, unique.values())
            print(p, len(unique))


active = subprocess.check_output(['ps', '-u', os.environ['USER'], '-o', 'pid=,args='], text=True)
for line in active.splitlines():
    pid, cmd = line.strip().split(maxsplit=1)
    if int(pid) != os.getpid() and 'python' in cmd.split()[0]:
        assert not any(k in cmd for k in ('hpc_collect_api', 'hpc_judge_audit', 'finqa_split.py', 'p2_split.py', 'p2_expand.py')), 'A collector is already active'

merge()
if sys.argv[1] == 'merge':
    sys.exit(0)
groups = [{} for _ in shards]
for task, f in paths.items():
    done = {r['id'] for r in read(f)}
    todo = [r['id'] for r in read(f'data/l0_datasets/{task}.jsonl') if r['id'] not in done | blocked]
    partial = read(f.with_suffix('.parts.jsonl'))
    for i, folder in enumerate(shards):
        ids = todo[i::len(shards)]
        groups[i][task] = ids
        take = set(ids)
        keep = [r for r in partial if r['id'] in take]
        write(folder/f, [])
        write(folder/f.with_suffix('.parts.jsonl'), keep)
        write(folder/f.with_suffix('.failures.jsonl'), [])
        print(task, folder.name, len(ids), 'cached parts', len(keep))
    assert len({k for group in groups for k in group[task]}) == len(todo)

children = []
Path("logs").mkdir(exist_ok=True)
stop_file = Path(f'logs/p2-split-{sys.argv[1]}.quota')
for i, folder in enumerate(shards):
    dataset = folder/'data/l0_datasets'
    if dataset.is_symlink() and dataset.resolve() != Path('data/l0_datasets').resolve():
        dataset.unlink()
    if not dataset.exists():
        dataset.symlink_to(Path('data/l0_datasets').resolve(), target_is_directory=True)
    idsfile = folder/'ids.json'
    idsfile.write_text(json.dumps(groups[i]))
    order = tasks if i < 3 else tasks[::-1]
    out = Path(f'logs/terra-P2-{folder.name}-{sys.argv[1]}.log')
    cmd = [sys.executable, '-u', str(Path(__file__).with_name('hpc_collect_api.py')), 'terra', '--root', str(folder),
           '--tasks', *order, '--prompt', 'P2', '--service-tier', 'fast', '--workers', '5',
           '--rolling', str(stop_file), '--retry-failed', '--ids-file', str(idsfile)]
    with out.open('w') as stream:
        proc = subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT)
    children.append(proc)
    print(proc.pid, out)
os.environ.pop('OPENAI_API_KEY')
print('exit', [p.wait() for p in children])
if stop_file.exists():
    print('HTTP 402, all collectors paused')
merge()
