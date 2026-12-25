# CLEAR

Experiments for two-stage language model cascades with multiple risk constraints.

Offline check (Python 3.11+):

```bash
python -m pip install -r requirements.txt
python scripts/generate_tables.py --power
python scripts/run_experiments.py --suites synthetic --workers 1 --out ../overlap
python scripts/generate_tables.py --runs ../overlap
```

Data, model weights and inference caches are stored separately.
