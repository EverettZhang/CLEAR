"""Experiment settings, audit streams and aggregation. No model imports."""
from collections import defaultdict
from dataclasses import replace
import time
import numpy as np
from src.core import CAPS, Grid, Window, budget, membership, phased
from src.baselines import (METHODS, GRIDS, MONO, OURS, ROUTERS, SINGLE, baseline,
                           direct, logistic, power)
from src.cache import load
from src.scoring import TASKS, CLASSES
from diagnostics import (reference, reversals, quality, oracle, synthetic, attribution,
                         temperature)

CORE = ("CLEAR", "CLEAR-CB", "Late scan")
FOUR = (*CORE, "Boot. CRC-C")
BACKBONE = ("Late scan", *OURS[1:])
CAP_GRID = (CAPS, (.1, .015, .015), (.05, .03, .03), (.05, .015, .015))
ABL = ("w/o Pass 2", "w/o Masks", "Reserve", "w/o Equiv. merge", "w/o Pass-1 window",
       "Half-budget split", "Per-policy br", "w/o Phase-A CB", "w/ Sel. gate",
       "w/o Phase-A floor")
ORDER = [("reserve", v) for v in (0, 1, 2)]+[("q", v) for v in (2, 1)]+[
    ("order", v) for v in ("bonus", "s2", "s1", "random", "ascending")]+[
    ("gamma", v) for v in (.01, .05, .10, .25)]
HYP = [("default", {})]+[(f"{k}={v}", {k: v}) for k, values in (
    ("floor", (.7, .75, .85)), ("rho", (.6, .65, .75)), ("credit", (.85, 1.3)),
    ("alpha", (.1,)), ("mode", ("Q",)), ("gamma", (0., .1))) for v in values]
EXTRA = ("frontier", "fraction", "shift", "batch", "order", "grid", "calib", "noise",
         "hyp", "compute", "nonmono", "transfer", "trip", "m3", "synthetic", "prompt", "streams")
SUITES = ("main", "baseline", "ablation", "backbone", "diagnostics", *EXTRA)


def audits(N, n, stream, draws):
    if stream == "C":
        rng = np.random.default_rng(2026)
        for _ in range(draws):
            yield rng.permutation(N)[:n]
    else:
        start = dict(R=0, B=1000, M=3000, S=5000)[stream]
        for seed in range(start, start+min(draws, 100 if stream in "MS" else 200)):
            yield np.random.default_rng(seed).permutation(N)[:n]


class Summary:
    def __init__(self, x):
        self.x = x
        self.values = []
        self.saved = np.zeros(x.N)
        self.calls = np.zeros(x.N)
        self.revised = self.p1_count = 0
        self.has_early = False
        self.trip = []
        self.widths = []
        self.spent = []

    def add(self, d, n, ms):
        x = self.x
        a = d.action
        loss = x.loss[np.arange(x.N), a].sum(axis=0)[:3]/(x.N-n)
        self.values.append([float((a > 0).mean()), *loss.tolist(), ms,
                            float((a == x.M).mean()), d.info.get("closers", 0)])
        self.saved += a > 0
        self.calls += d.called
        if d.p1 is not None:
            self.has_early = True
            self.p1_count += int((d.p1 > 0).sum())
            self.revised += int(((d.p1 > 0) & (d.p1 != a)).sum())
        if d.widths is not None:
            self.widths.append(d.widths)
        if d.trip is not None:
            self.trip.append(d.trip)
        if d.spent is not None:
            self.spent.append(d.spent)

    def finish(self, u, detail):
        raw = np.array(self.values)
        rates = raw[:, 1:4]
        exceed = (rates > np.asarray(u[:3])+1e-12).any(axis=1)
        calls = self.calls/len(raw)
        tok = self.x.tok[:, -1].sum(axis=1)
        out = dict(saved=raw[:, 0].mean(), risk=rates.mean(axis=0).tolist(),
                   over=int(np.any(rates.mean(axis=0) > np.asarray(u[:3])+1e-12)),
                   exceed=exceed.mean(), skip=1-calls.mean(),
                   tok=1-float(calls@tok/tok.sum()) if tok.sum() else None,
                   rev=self.revised/max(1, self.p1_count) if self.has_early else None,
                   changed=self.revised, trip=np.mean(self.trip) if self.trip else None,
                   final=raw[:, 5].mean(), ms=raw[:, 4].mean(), closers=raw[:, 6].mean(),
                   sd=raw[:, 0].std(ddof=1) if len(raw)>1 else None, draws=len(raw))
        if self.widths:
            w = np.concatenate(self.widths)
            out.update(width=np.quantile(w, [.5, .9, .99]).tolist(), single=(w == 1).mean())
        if self.spent:
            out.update(spent=np.mean(self.spent, axis=0).tolist())
        if detail:
            out.update(items=(self.saved/len(raw)).tolist(), calls=calls.tolist(),
                       series=raw[:, :4].tolist())
        return out


def evaluate(x, n, methods, cfg, *, u=CAPS, stream="C", detail=False, diagnostic=False,
             grid_kw=None, window_kw=None, phase_kw=None, b=None, select=None, clean=None,
             source=None):
    grid = Grid(x, **(grid_kw or {}))
    b = budget(n, u) if b is None else np.asarray(b)
    summaries = {m: Summary(clean or x) for m in methods}
    diagnostics, spent, changes, attrib = [], [], [], defaultdict(lambda: np.zeros(5, int))
    for S in audits(x.N, n, stream, cfg.draws):
        if select in ("easy", "hard"):
            S = np.argsort(x.s[:, 0]*(-1 if select == "easy" else 1), kind="stable")[:n]
        if select == "platt":
            s = x.s.copy()
            s[:, 0] = logistic(s[S, :1], 1-x.loss[S, 1, 0], s[:, :1])
            grid = Grid(replace(x, s=s))
        start = time.perf_counter()
        C = grid.counts(S)
        count_ms = 1000*(time.perf_counter()-start)
        outputs = {}
        w = None
        for name in methods:
            start = time.perf_counter()
            if name in ("CLEAR", "CLEAR-1", "CLEAR+Joint", "Tight"):
                if w is None:
                    w = Window(grid, S, b, counts=C, **(window_kw or {}))
                if name == "CLEAR-1":
                    d = w.pass1()
                elif name == "CLEAR":
                    d = w.pass2()
                elif name == "Tight":
                    d = Window(grid, S, b, counts=C, tight=True).pass2()
                else:
                    d = w.joint()
            elif name in ("CLEAR-CB", "CLEAR-Q", "CLEAR-Phased"):
                kw = dict(phase_kw or {})
                mode = kw.pop("mode", name.split("-")[1])
                d = phased(x, S, mode, b=b, **kw)
            elif name == "OOD":
                # Apply a single audited FinQA policy to the entire external batch.
                k = np.flatnonzero((C <= b).all(axis=1))[0]
                t1, t2 = grid.t[k], grid.u[k]
                a = np.where(source.s[:, 0] >= t1, 1, np.where(source.s[:, 1] >= t2, 2, 0))
                d = direct(source, [], a, (source.s[:, 0] < t1) & np.isfinite(t2))
            else:
                d = baseline(name, grid, S, C, u, cfg.boot_crc)
            ms = 1000*(time.perf_counter()-start)
            if name == methods[0] and name in ("CLEAR", "CLEAR-1"):
                ms += count_ms
            outputs[name] = d
            summaries[name].add(d, 0 if name == "OOD" else n, ms)
        if diagnostic:
            base = outputs["CLEAR"]
            report = reference(w, base)
            spent.append(report.pop("used"))
            diagnostics.append(list(report.values()))
            if "Late scan" in outputs:
                late = outputs["Late scan"].action
                release = base.p1 > 0
                changes.append([int(release.sum()), int((release & (late != base.p1)).sum()),
                                int((release & (late == 0)).sum())])
            if "Tight" in outputs:
                for k, v in attribution(x, base, outputs["Tight"], outputs["CLEAR+Joint"],
                                        membership(x.N, S)).items():
                    attrib[k] += v
    result = {m: v.finish(u, detail) for m, v in summaries.items()}
    meta = dict(N=x.N, n=n, b=b.tolist(), stream=stream, K=len(grid.A), caps=list(u))
    if diagnostic:
        dom, total, within = np.array(diagnostics).T
        meta.update(dom=int(dom.sum()), total=int(total.sum()), within=int(within.min()),
                    spent=np.mean(spent, axis=0).tolist(),
                    changes=np.sum(changes, axis=0).tolist(),
                    attr={k: v.tolist() for k, v in attrib.items()})
    return dict(meta=meta, methods=result)


def stress(x, name, v):
    rng = np.random.default_rng(2026)
    if name == "mask":
        g = x.g.copy()
        g[:, 1:] *= rng.random(g[:, 1:].shape) >= v
        return replace(x, g=g)
    if name == "noise":
        loss = x.loss.copy()
        # Use a common noise draw on equivalent actions. Keep noisy loss <= g.
        keys = x.equivalence()
        flips = rng.random(loss.shape) < v
        for j in (1, 2):
            loss[:, j] ^= flips[np.arange(x.N), keys[:, j]] & x.g
        return replace(x, loss=loss)
    if name == "skew" and x.task in CLASSES:
        weights = [.75, .25] if x.task == "SST-2" else [.4, .2, .2, .2]
        counts = (x.N*np.array(weights)).astype(int)
        counts[0] += x.N-counts.sum()
        ids = np.concatenate([rng.choice(np.flatnonzero(x.gold == label), size=c)
                              for label, c in zip(CLASSES[x.task], counts)])
        return x.subset(rng.permutation(ids))
    return x


def compute_suite(x, n, cfg):
    import tracemalloc
    result = {}
    for early, late in ((5, 10), (15, 21), (25, 40), (49, 50)):
        tracemalloc.start()
        start = time.perf_counter()
        grid = Grid(x, early, late)
        prep = time.perf_counter()-start
        records = []
        for S in audits(x.N, n, "C", cfg.draws):
            t = time.perf_counter()
            w = Window(grid, S)
            t1 = time.perf_counter()
            dec = w.pass2()
            t2 = time.perf_counter()
            w.joint()
            t3 = time.perf_counter()
            records.append([100*(dec.action > 0).mean(), (t1-t)*1e3, (t3-t2)*1e3, (t2-t1)*1e3])
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        sav, cal, joint, casc = np.mean(records, axis=0)
        result[str((early+1)*(late+1))] = dict(K=len(grid.A), Saved=sav, Cal=cal,
            Joint=joint, MB=peak/1e6, Casc=casc, build_ms=prep*1e3)
        del grid, w
    return result


def run(job):
    cfg, suite, task, pair = job
    out = {}
    if suite == "synthetic":
        for k in (0., .25, .5, .75, 1.):
            out[str(k)] = evaluate(synthetic(k), 50, CORE, cfg)
        return out
    folder = cfg.data_dir
    variant = "P0"
    if suite == "prompt":
        variant = pair
        folder = getattr(cfg, variant.lower())
        pair = "Primary"
    x = load(folder, task, pair, variant)
    n = TASKS[task][1]

    def record(key, methods=("CLEAR",), data=x, count=n, **kw):
        out[str(key)] = evaluate(data, count, methods, cfg, **kw)

    if suite == "main":
        record("C", ("CLEAR",)+tuple(m for m in METHODS if m != "CLEAR"), detail=True)
    elif suite == "baseline":
        record("C", ROUTERS+MONO+GRIDS+SINGLE, detail=True)
    elif suite == "backbone":
        record("C", BACKBONE, detail=True)
    elif suite == "streams":
        record("R", ROUTERS, stream="R")
        record("B", SINGLE+("CLEAR-CB", "CLEAR-Q"), stream="B")
        record("S", FOUR, count=x.N//20, stream="S")
    elif suite == "diagnostics":
        methods = ("CLEAR", "CLEAR-1", "CLEAR+Joint", "CLEAR-CB", "Late scan")
        record("C", methods+(("Tight",) if task in CLASSES else ()), diagnostic=True)
        record("E", u=(.10, 1., 1.), detail=True)
        grid = Grid(x)
        out.update(mono=reversals(grid), quality=quality(x), oracle=oracle(x),
                   stage=x.loss[:, 1:].mean(axis=0).tolist(), power=power(x.N, n, len(grid.t1)))
    elif suite == "ablation":
        record("base", ("CLEAR", "CLEAR-CB"), detail=True)
        for label, method, options in zip(ABL, ("CLEAR-1", *["CLEAR"]*6, "CLEAR-Phased",
                "CLEAR-Q", "CLEAR-CB"), ({}, dict(data=replace(x, g=np.ones_like(x.g))),
                dict(window_kw={"reserve": 1}), dict(grid_kw={"equiv": "route"}),
                dict(window_kw={"bypass": True}), dict(window_kw={"split": "half"}),
                dict(window_kw={"split": "separate"}), {}, {}, dict(phase_kw={"floor": 0})), strict=True):
            record(label, (method,), detail=True, **options)
    elif suite == "frontier":
        for i, caps in enumerate(CAP_GRID):
            record(i, FOUR, u=caps)
    elif suite == "fraction":
        for pct in (5, 10, 15, 20, 30, 50):
            record(pct, FOUR, count=x.N*pct//100)
    elif suite == "batch":
        ids = np.random.default_rng(2026).permutation(x.N)
        for size in (150, 300, 500, 800, 1000):
            record(size, CORE[:2], x.subset(ids[:size]), size//10)
    elif suite == "shift":
        for sh in (-.2, -.1, 0., .1, .2):
            s = x.s.copy()
            s[:, 0] = np.clip(s[:, 0]+sh, 0, 1)
            record(sh, ("CLEAR", "CLEAR-CB", "CLEAR-Q"), replace(x, s=s))
    elif suite == "order":
        for key, val in ORDER:
            record(f"{key}={val}", window_kw={key: val})
    elif suite == "hyp":
        for key, kw in HYP:
            record(key, ("CLEAR-CB",), phase_kw=kw)
    elif suite == "trip":
        for k in (1, 2, 3, 5, 10):
            b = budget(n)
            b[1] = k
            record(k, ("CLEAR", "CLEAR-CB", "CLEAR-Phased"), b=b)
    elif suite == "grid":
        for key in ("cost", "row", "random", "diagonal"):
            record(key, grid_kw={"order": key})
        for key in ("sound", "route", "string"):
            record(key, grid_kw={"equiv": key})
        record("R1", u=(.10, 1., 1.))
        record("R3")
        if cfg.l0:
            from src.cache import read, index
            import re
            src = index(read(cfg.l0/f"{task}.jsonl"))
            extra = np.array([[int(bool(re.search(p, src[i]["text"].lower()))) for p in
                              (r"\b(?:the|a)\b", r"\b(?:and|or)\b")] for i in x.ids], np.int8)
            record("R5", data=replace(x, g=np.c_[x.g, extra], loss=np.concatenate(
                [x.loss, extra[:, None, :]*x.loss[:, :, :1]], axis=2)), u=(*CAPS, .03, .03))
    elif suite == "calib":
        for p in (.5, 1., 2., 4.):
            s = x.s.copy()
            s[:, 0] **= p
            record(f"p={p}", data=replace(x, s=s))
        if cfg.external:
            from src.cache import read
            ext = read(cfg.external/f"{task}.jsonl")
            if set(x.ids) & {r["id"] for r in ext}:
                raise ValueError("External calibration IDs overlap evaluation")
            s = x.s.copy()
            s[:, 0] = temperature(np.array([r["score_1"] for r in ext]),
                                  1-np.array([r["E1"] for r in ext]), s[:, 0])
            record("external", data=replace(x, s=s))
        s = x.s.copy()
        for fold in np.array_split(np.random.default_rng(2026).permutation(x.N), 5):
            train = np.setdiff1d(np.arange(x.N), fold)
            s[fold, 0] = temperature(x.s[train, 0], 1-x.loss[train, 1, 0], x.s[fold, 0])
        record("OOF", data=replace(x, s=s))
        record("Platt", select="platt")
    elif suite == "noise":
        record("uniform")
        record("skew", data=stress(x, "skew", 0))
        for sel in ("easy", "hard"):
            record(sel, select=sel)
        for key, levels in (("mask", (.05, .10, .20)), ("noise", (.02, .05, .10))):
            for v in levels:
                record(f"{key}={v}", data=stress(x, key, v), clean=x)
    elif suite == "compute":
        out = compute_suite(x, n, cfg)
    elif suite == "nonmono":
        record("C", ("Empirical grid", "Aldirawi-Grid", "Det.-Stab.", "CLEAR"))
        if task in ("FinQA", "FinanceBench"):
            import copy
            cross = copy.copy(cfg)
            cross.boot_crc = 1000
            out["boot1000"] = evaluate(x, n, ("Boot. CRC-C",), cross)
    elif suite == "transfer":
        target = load(folder, "FinanceBench")
        record("external", ("OOD",), source=target, clean=target)
    elif suite == "m3":
        record("M", stream="M", diagnostic=True)
    elif suite == "prompt":
        record("C")
    return out
