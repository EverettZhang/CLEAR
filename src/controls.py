"""CPU controls on the shared audit. All methods pay for the complete audit."""
import csv
import json
import tarfile
from collections import Counter
from dataclasses import replace
from math import ceil, comb

import numpy as np

from .answers import SETTINGS, OUT, QA, loss
from .baselines import baseline, direct, monotone
from .core import CAPS, budget, membership, Grid
from .scoring import canonical, FIN, derivation_missing
from tools.cache import read

PUBLISHED = ("1D-Vote", "Sampling Repetition", "RouteLLM-BERT", "Cost-aware routing",
             "Worst-case loss", "Learn then Test", "Global-CRC", "Conformal Abstention")
EXTRA = ("Budget-transfer cascade", "Small model only", "Final model only",
         "Equal risk split", "Pareto test", "Grid penalty")
MAIN_CONTROLS = (*PUBLISHED, EXTRA[0])
SHARES = ("0", ".25", ".45", ".50", ".75", "1")


def vote_data(x, setting):
    prompt = SETTINGS[setting][1]
    records = read(OUT / f"{prompt}__{x.task}__qwen.jsonl")
    assert [r["id"] for r in records] == list(x.ids)
    if x.task in FIN:
        with tarfile.open(QA/f"{prompt}.tar.gz") as arc:
            parts = next(f for f in arc.getmembers() if
                         f"/{x.task}__qwen__" in f.name and f.name.endswith(".parts.jsonl"))
            raw = {(p["id"], p["part"]): p["response"]["texts"][0]
                   for p in map(json.loads, arc.extractfile(parts))}
    voted = replace(x, pred=x.pred.copy(), loss=x.loss.copy())
    mode = np.zeros(x.N, bool)
    repeat = np.zeros(x.N, bool)
    for i, r in enumerate(records):
        keys = [canonical(x.task, p) if p else None for p in r["samples"]]
        hist = Counter(k for k in keys if k is not None and k != "")
        repeat[i] = bool(r["pred"]) and hist[canonical(x.task, r["pred"])] >= 3
        if not hist or max(hist.values()) < 3:
            continue
        j = keys.index(hist.most_common(1)[0][0])
        pred = r["samples"][j]
        a = derivation_missing(raw[r["id"], j+1], 1) if x.task in FIN else 0
        voted.pred[i, 0] = pred
        voted.loss[i, 1] = loss(x.task, r["id"], pred, r["reference"], r["mask_A"], r["mask_B"], a)
        mode[i] = True
    return voted, mode, repeat


def ltt(x, n):
    # LTT Algorithm 1. Split delta over the distinct fixed sequences.
    g = Grid(x)
    seq = g.position[:, ::-1]
    level = .05 / len(seq)
    cdf = np.cumsum([[comb(n, k)*u**k*(1-u)**(n-k) for k in range(n+1)]
                     for u in CAPS], axis=1)

    def decide(S):
        counts = g.counts(S)
        pv = cdf[np.arange(len(CAPS)), counts].max(axis=1)
        accepted = seq[np.logical_and.accumulate(pv[seq] <= level, axis=1)]
        called = membership(x.N, S)
        if not len(accepted):
            return direct(x, S, 0, called)
        k = int(accepted.min())
        a = g.actions(k, np.arange(x.N))
        called |= np.isfinite(g.u[k]) & ((a == x.M) | (a == 0))
        return direct(x, S, a, called)
    return decide


def route_bert(x, out, strong_share):
    with (out / "scores.csv").open(encoding="utf8") as f:
        scores = {r["id"]: float(r["strong_win_rate"]) for r in csv.DictReader(f)
                  if r["task"] == x.task}
    p = np.array([scores[uid] for uid in x.ids])

    def decide(S):
        threshold = np.quantile(p[S], 1 - strong_share)
        strong = p >= threshold
        return direct(x, S, np.where(strong, x.M, 1), strong | membership(x.N, S))

    return decide


def global_crc(x, levels, n):
    # One common threshold, chosen on the design split and checked on held-out audits.
    paths = np.zeros((len(levels), x.N), np.int8)
    for j in range(x.M-1, -1, -1):
        take = (x.s[:, j] >= levels[:, None]) & (x.pred[:, j] != "")
        paths[take] = j+1
    h = min(n//2, n - (ceil(1/min(CAPS))-1))
    def decide(S):
        design, cert = S[:h], S[h:]
        costs = x.loss[design, paths[:, design]].sum(1)
        k = np.flatnonzero((costs <= budget(h, pad=0)).all(1))[0]
        a = paths[k]
        passed = (x.loss[cert, a[cert]].sum(0)+1 <= budget(len(cert))).all()
        audit = membership(x.N, S)
        if not passed or not np.isfinite(levels[k]):
            return direct(x, S, 0, audit)
        return direct(x, S, a, audit | (a == x.M) | (a == 0))
    return decide


def conformal_abstention(x, levels, n):
    # Greedy match-count abstention on the final model, nested by score.
    late = np.where((x.s[:, -1] >= levels[:, None]) & (x.pred[:, -1] != ""), x.M, 0)
    def decide(S):
        safe = (x.loss[S, late[:, S]].sum(1)+1 <= budget(n)).all(1)
        k = np.flatnonzero(safe)[0]
        return direct(x, S, late[k], membership(x.N, S) | np.isfinite(levels[k]))
    return decide


def control_draws(x, setting, grid, n, perms, save, only=None, strong_share=.50):
    selected = (only,) if only else (*PUBLISHED, *EXTRA)
    votes = []
    if any(m in selected for m in PUBLISHED[:2]):
        voted, mode, repeat = vote_data(x, setting)
        votes = [("1D-Vote", mode, voted), ("Sampling Repetition", repeat, x)]
    levels = np.r_[np.arange(6)/5, np.inf]
    rules = {}
    if "RouteLLM-BERT" in selected:
        rules["RouteLLM-BERT"] = route_bert(x, OUT.parents[1]/"results/baseline_rows/03", strong_share)
    if "Learn then Test" in selected:
        rules["Learn then Test"] = ltt(x, n)
    if "Global-CRC" in selected:
        rules["Global-CRC"] = global_crc(x, levels, n)
    if "Conformal Abstention" in selected:
        rules["Conformal Abstention"] = conformal_abstention(x, levels, n)
    other = [m for m in ("Cost-aware routing", "Worst-case loss", *EXTRA) if m in selected]
    for d, perm in enumerate(perms):
        S = perm[:n]
        for label, early, batch in votes:
            if label in selected:
                dec = direct(batch, S, np.where(early, 1, x.M), membership(x.N, S) | ~early)
                save(d, label, dec, S, True, batch)
        for label, decide in rules.items():
            save(d, label, decide(S), S, True)
        if other:
            counts = grid.counts(S)
            for label in other:
                save(d, label, baseline(label, grid, S, counts), S, True)
        if only is None:
            for frac in SHARES:
                if frac != ".50":
                    save(d, "Transfer "+frac, monotone(EXTRA[0], x, S, share=frac), S)
