"""Experiment settings, audit streams and aggregation. No model imports."""
from dataclasses import replace
import json
import re
import time
import numpy as np
from src.core import CAPS, Grid, Window, budget, membership, phased
from src.recovery import PAPER, Router
from src.baselines import (METHODS, GRIDS, MONO, OURS, ROUTERS, SINGLE, baseline,
                           direct, logistic, power)
from tools.cache import append, index, load, read, resume
from src.scoring import TASKS, CLASSES, JOINT_TASKS, number, ok, yesno
from diagnostics import (reference, reversals, quality, oracle, synthetic, attribution,
                         temperature, financial_reversals)

CORE = ("CLEAR", "CLEAR-CB", "Late scan")
CONTROLS = ("Matched scan", "Envelope CRC")
FOUR = (*CORE, "Boot. CRC-C")
BACKBONE = ("Late scan", *OURS[1:])
CAP_GRID = (CAPS, (.1, .015, .015), (.05, .03, .03), (.05, .015, .015))
ABL = ("w/o Pass 2", "w/o Masks", "Reserve", "w/o Equiv. merge", "w/o Pass-1 window",
       "Half-budget split", "Per-policy br", "w/o Phase-A CB", "w/ Sel. gate",
       "w/o Phase-A floor")
ORDER = [("reserve", v) for v in (0, 1, 2)]+[("q", v) for v in (3, 2, 1)]+[
    ("order", v) for v in ("bonus", "late", "s1", "random", "ascending")]+[
    ("gamma", v) for v in (0., .01, .05, .10, .25)]
HYP = [("default", {})]+[(f"{k}={v}", {k: v}) for k, values in (
    ("floor", (.7, .75, .85)), ("rho", (.6, .65, .75)), ("credit", (.85, 1.3, 1.7)),
    ("alpha", (.1,)), ("mode", ("Q",)), ("gamma", (0., .1))) for v in values]
EXTRA = ("frontier", "fraction", "shift", "batch", "order", "grid", "calib", "noise",
         "hyp", "compute", "nonmono", "transfer", "trip", "m3", "synthetic", "prompt", "streams")
SUITES = ("main", "baseline", "ablation", "backbone", "diagnostics", "finance", *EXTRA)


def audits(N, n, stream, draws):
    if stream == "C":
        rng = np.random.default_rng(2026)
        for _ in range(draws):
            yield rng.permutation(N)[:n]
    else:
        start = dict(R=0, B=1000, M=3000, S=5000)[stream]
        for seed in range(start, start+min(draws, 100 if stream in "MS" else 200)):
            yield np.random.default_rng(seed).permutation(N)[:n]


def measure(x, d, n, ms, detail, mode):
    a = d.action
    losses = x.loss[np.arange(x.N), a, :3]
    tok = x.tok[:, -1].sum(axis=1)
    result = dict(saved=float((a > 0).mean()), risk=(losses.sum(axis=0)/(x.N-n)).tolist(),
                  ms=ms, final=float((a == x.M).mean()), closers=d.info.get("closers", 0),
                  skip=float(1-d.called.mean()), trip=d.trip,
                  tok=float(1-tok[d.called].sum()/tok.sum()) if tok.sum() else None)
    if d.p1 is not None:
        result["p1"] = int((d.p1 > 0).sum())
        result["changed"] = int(((d.p1 > 0) & (d.p1 != a)).sum())
    if d.widths is not None:
        result["widths"] = np.bincount(d.widths).tolist()
    if d.spent is not None:
        result["spent"] = d.spent.tolist()
    if mode in ("CB", "Q"):
        chosen = (a == 1) if mode == "CB" else (a > 0)
        result["gated"] = [int(chosen.sum()), int(losses[chosen, 0].sum())]
        result["alpha"] = d.info["alpha"]
    if detail:
        result["items"] = np.packbits(a > 0).tolist()
        result["calls"] = np.packbits(d.called).tolist()
    return result


def summarize(rows, N, n, u):
    def values(key):
        return np.array([r[key] for r in rows])

    first = rows[0]
    saved, rates = values("saved"), values("risk")
    mean_risk = rates.mean(axis=0)
    out = dict(ab_breaches=int((rates[:, 1:] > np.array(u[1:3])+1e-12).any(axis=1).sum()),
               saved=saved.mean(), risk=mean_risk.tolist(), draws=len(rows),
               rho=(mean_risk*(N-n)/(N*saved.mean())).tolist() if saved.sum() else None,
               sd=saved.std(ddof=1) if len(rows) > 1 else None, rev=None, changed=0,
               over=int((mean_risk > np.array(u[:3])+1e-12).any()),
               exceed=(rates > np.array(u[:3])+1e-12).any(axis=1).mean())
    for k in ("skip", "tok", "trip", "ms", "closers", "final"):
        out[k] = values(k).mean() if first[k] is not None else None
    if "p1" in first:
        out["changed"] = int(values("changed").sum())
        out["rev"] = out["changed"]/max(1, int(values("p1").sum()))
    if "spent" in first:
        out["spent"] = values("spent").mean(axis=0).tolist()
    if "gated" in first:
        admitted, errors = values("gated").sum(axis=0)
        out.update(gated_error=errors/admitted if admitted else None,
                   excess=(errors-first["alpha"]*admitted)/(len(rows)*(N-n)))
    if "widths" in first:
        widths = np.concatenate([np.repeat(np.arange(len(r["widths"])), r["widths"]) for r in rows])
        out.update(width=np.quantile(widths, [.5, .9, .99]).tolist(), single=(widths == 1).mean())
    if "items" in first:
        for key in ("items", "calls"):
            out[key] = np.unpackbits(values(key).astype(np.uint8), axis=1, count=N).mean(axis=0).tolist()
        out["series"] = np.column_stack((saved, rates)).tolist()
    return out


def evaluate(x, n, methods, cfg, key, *, u=CAPS, stream="C", detail=False, diagnostic=False,
             grid_kw=None, window_kw=None, phase_kw=None, b=None, select=None, clean=None,
             source=None):
    path = cfg.work/(str(key)+".jsonl")
    draws = resume(path)[:cfg.draws]
    if draws and set(draws[0]["methods"]) != set(methods):
        raise ValueError(f"{path}: methods changed, use a new --out")
    cached = len(draws)
    routers = {name: Router(x, name) for name in methods if name in PAPER}
    grid = Grid(x, **(grid_kw or {}))
    b = budget(n, u) if b is None else np.asarray(b)
    target = clean or x
    size = 0 if source is not None else n
    mode = (phase_kw or {}).get("mode")
    if diagnostic:
        # Full labels are used only for the post-hoc oracle.
        full = grid.counts(np.arange(x.N))
        releases = (grid.actions(np.arange(len(grid.t))[:, None], np.arange(x.N)) > 0).sum(axis=1)
    with path.open("a", encoding="utf-8") as log:
        for draw, S in enumerate(audits(x.N, n, stream, cfg.draws)):
            if draw < len(draws):
                continue
            if select in ("easy", "hard"):
                S = np.argsort(x.s[:, 0]*(-1 if select == "easy" else 1), kind="stable")[:n]
            if select == "platt":
                s = x.s.copy()
                s[:, 0] = logistic(s[S, :1], 1-x.loss[S, 1, 0], s[:, :1])
                grid = Grid(replace(x, s=s))
            start = time.perf_counter()
            C = grid.counts(S)
            count_ms = 1000*(time.perf_counter()-start)
            outputs, metrics = {}, {}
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
                        d = w.tight()
                    else:
                        d = w.joint()
                elif name in routers:
                    d = routers[name].run(S, b)
                elif name in ("CLEAR-CB", "CLEAR-Q", "CLEAR-Phased"):
                    kw = dict(phase_kw or {})
                    d = phased(x, S, kw.pop("mode", name.split("-")[1]), b=b, **kw)
                elif name == "OOD":
                    k = np.flatnonzero((C <= b).all(axis=1))[0]
                    a = grid.actions(k, np.arange(source.N), source)
                    d = direct(source, [], a, np.isfinite(grid.u[k]) & ((a == 0) | (a == source.M)))
                else:
                    d = baseline(name, grid, S, C, u, cfg.boot_crc)
                ms = 1000*(time.perf_counter()-start)
                if name == "CLEAR" or (name == methods[0] and name == "CLEAR-1"):
                    ms += count_ms
                if name == "CLEAR" and (diagnostic or grid_kw or key in ("R1", "R3", "R5")):
                    d.widths = w.widths()
                else:
                    d.widths = None
                outputs[name] = d
                metrics[name] = measure(target, d, size, ms, detail, mode or name.split("-")[-1])
            row = {"methods": metrics}
            if diagnostic:
                base = outputs["CLEAR"]
                refined = {m: outputs[m] for m in ("Tight", "CLEAR+Joint") if m in outputs}
                diag = reference(w, base, refined)
                if diag["dom"] or not diag["within"] or any(diag["refined_dom"].values()):
                    raise ValueError(f"{cfg.work.name}/{key}/{draw}: invalid reference {diag}")
                previous = base.action
                for name, decision in refined.items():
                    if ((previous > 0) & (decision.action != previous)).any():
                        raise ValueError(f"{x.task}/{key}/{draw}: {name} changed a release")
                    previous = decision.action
                if "Matched scan" in outputs and len(w.F) == 1:
                    if (outputs["Matched scan"].action != base.action).any():
                        raise ValueError(f"{x.task}/{key}/{draw}: full-review scan mismatch")
                eligible = ((full-C) <= budget(x.N-n, u, pad=0)).all(axis=1)
                saved = releases-(grid.actions(np.arange(len(grid.t))[:, None], S) > 0).sum(axis=1)
                diag["oracle"] = float(saved[eligible].max()/x.N)
                if "Late scan" in outputs:
                    late = outputs["Late scan"].action
                    release = base.p1 > 0
                    diag["changes"] = [int(release.sum()), int((release & (late != base.p1)).sum()),
                                       int((release & (late == 0)).sum())]
                if "Tight" in outputs:
                    diag["attr"] = attribution(x, base, outputs["Tight"], outputs["CLEAR+Joint"],
                                               membership(x.N, S))
                row["diagnostic"] = diag
            append(log, row)
            draws.append(row)

    result = {m: summarize([d["methods"][m] for d in draws], target.N, size, u) for m in methods}
    # A three-stage grid needs the complete middle score vector to set its cutoffs.
    use_middle = (*PAPER, *GRIDS, "Equal-split CRC", "Envelope CRC", "Aldirawi-Grid", "Det.-Stab.", "OOD",
                  "CLEAR", "CLEAR-1", "Tight", "CLEAR+Joint", "Stage 2 only")
    for name, stats in result.items():
        stats["skip2"] = stats["skip"] if x.M == 2 else float(name not in use_middle)
    meta = dict(N=target.N, n=size, b=b.tolist(), stream=stream, M=x.M,
                K=len(grid.t), tracks=grid.tracks, caps=list(u))
    if diagnostic:
        checks = [d["diagnostic"] for d in draws]
        groups = checks[0].get("attr", {})
        meta["refined_dom"] = {k: sum(r["refined_dom"][k] for r in checks)
                               for k in checks[0]["refined_dom"]}
        meta.update(dom=sum(r["dom"] for r in checks), total=sum(r["comparisons"] for r in checks),
                    within=min(r["within"] for r in checks),
                    spent=np.mean([r["used"] for r in checks], axis=0).tolist(),
                    oracle=np.mean([r["oracle"] for r in checks]),
                    changes=np.sum([r.get("changes", [0, 0, 0]) for r in checks], axis=0).tolist(),
                    attr={k: np.sum([r["attr"][k] for r in checks], axis=0).tolist() for k in groups})
    print(cfg.work.name, key, "draws", len(draws), "cached", min(len(draws), cached),
          "Saved", round(result[methods[0]]["saved"], 4), flush=True)
    return dict(meta=meta, methods=result)


def finance_suite(x, n, cfg):
    out = {}
    methods = ("CLEAR", *CONTROLS, "Tight", "CLEAR+Joint")
    out["original"] = evaluate(x, n, methods, cfg, "original", detail=True, diagnostic=True)
    if x.task == "FinanceBench" and cfg.numeric_gold:
        # Use the same model outputs. Only reference-dependent E and B change.
        revised = json.loads(cfg.numeric_gold.read_text(encoding="utf-8"))[x.task]
        ids = {uid: i for i, uid in enumerate(x.ids)}
        gold, loss = x.gold.copy(), x.loss.copy()
        for uid, value in revised.items():
            i = ids[uid]
            if number(gold[i]) is not None or yesno(gold[i]) or yesno(value):
                continue  # Full judge exports also contain original scalars and booleans.
            if number(value) is None:
                raise ValueError(f"{uid}: expected a numeric replacement")
            gold[i] = value
            loss[i, 1:, 0] = [not ok(p, value) for p in x.pred[i]]
            loss[i, 1:, 2] = x.g[i, 2]*loss[i, 1:, 0]
        out["normalized"] = evaluate(replace(x, gold=gold, loss=loss), n, methods, cfg,
                                     "normalized", diagnostic=True)
    if cfg.l0:
        source = index(read(cfg.l0/f"{x.task}.jsonl"))
        g, loss = x.g.copy(), x.loss.copy()
        g[:, 2] |= [int(bool(re.search(r"\bpercentages?\b", source[i]["text"], re.I))) for i in x.ids]
        loss[:, :, 2] = g[:, 2, None]*loss[:, :, 0]
        extended = replace(x, g=g, loss=loss)
        out["extended"] = evaluate(extended, n, methods, cfg, "extended", diagnostic=True)
        out["extended_paths"] = financial_reversals(Grid(extended), audits(x.N, n, "C", cfg.draws))
    out["paths"] = financial_reversals(Grid(x), audits(x.N, n, "C", cfg.draws))
    out["no_credit"] = evaluate(x, n, ("CLEAR-Phased",), cfg, "no_credit")
    for credit in (1., 1.70):
        key = f"credit={credit}"
        out[key] = evaluate(x, n, ("CLEAR-CB", "CLEAR-Q"), cfg, key,
                            phase_kw=dict(indexed=False, credit=credit))
    out["allocation"] = evaluate(x, n, ("CompCRC", "Remainder to late"), cfg, "allocation")
    return out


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
        for j in range(1, x.M+1):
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
    for sizes in ((7, 5, 5), (13, 9, 9), (17, 13, 13)):
        path = cfg.work/f"{np.prod(sizes)}.jsonl"
        records = resume(path)[:cfg.draws]
        tracemalloc.start()
        start = time.perf_counter()
        grid = Grid(x, sizes=sizes)
        prep = time.perf_counter()-start
        for i, S in enumerate(audits(x.N, n, "C", cfg.draws)):
            if i < len(records):
                continue
            t = time.perf_counter()
            w = Window(grid, S)
            t1 = time.perf_counter()
            dec = w.pass2()
            t2 = time.perf_counter()
            w.joint()
            t3 = time.perf_counter()
            records.append([100*(dec.action > 0).mean(), (t1-t)*1e3, (t3-t2)*1e3, (t2-t1)*1e3,
                            tracemalloc.get_traced_memory()[1], prep*1e3])
            with path.open("a", encoding="utf-8") as log:
                append(log, records[-1])
        tracemalloc.stop()
        peak = max(r[4] for r in records)
        sav, cal, joint, casc = np.mean(records, axis=0)[:4]
        result[str(np.prod(sizes))] = dict(K=len(grid.t), Saved=sav, Cal=cal,
            Joint=joint, MB=peak/1e6, Casc=casc, build_ms=records[0][5])
        del grid
    return result


def run(job):
    cfg, suite, task, pair = job
    out = {}
    if suite == "synthetic":
        for k in (0., .25, .5, .75, 1.):
            out[str(k)] = evaluate(synthetic(k), 50, CORE, cfg, k, diagnostic=True)
        return out
    folder = cfg.data_dir
    variant = "P0"
    if suite == "prompt":
        variant = pair
        folder = getattr(cfg, variant.lower()) or cfg.data_dir
        pair = "Primary"
    x = load(folder, task, pair, variant)
    n = TASKS[task][1]
    if pair == "Primary" and x.M != 3:
        raise ValueError("Primary requires qwen, qwen27 and terra. Rebuild with freeze.")

    def record(key, methods=("CLEAR",), data=x, count=n, **kw):
        out[str(key)] = evaluate(data, count, methods, cfg, key, **kw)

    if suite == "main":
        methods = (*PAPER, "CLEAR", "CLEAR-Phased")+tuple(m for m in METHODS if m != "CLEAR")
        methods += ("Tight",) if task in JOINT_TASKS else ()
        record("C", methods, detail=True)
        record("20", methods, count=x.N//5)
    elif suite == "baseline":
        record("C", ROUTERS+MONO+GRIDS+SINGLE, detail=True)
        record("20", ROUTERS+MONO+GRIDS+SINGLE, count=x.N//5)
    elif suite == "backbone":
        record("C", BACKBONE, detail=True, diagnostic=True)
    elif suite == "streams":
        record("R", ROUTERS, stream="R")
        record("B", SINGLE+("CLEAR-CB", "CLEAR-Q"), stream="B")
        record("S", FOUR, count=x.N//20, stream="S")
    elif suite == "finance":
        return finance_suite(x, n, cfg)
    elif suite == "diagnostics":
        methods = ("CLEAR", "CLEAR-1", "CLEAR+Joint", "CLEAR-CB", "Late scan", "Matched scan")
        record("C", methods+(("Tight",) if task in JOINT_TASKS else ()), diagnostic=True)
        record("E", u=(.10, 1., 1.), detail=True)
        grid = Grid(x)
        out.update(mono=reversals(grid), quality=quality(x), oracle=oracle(x),
                   stage=x.loss[:, 1:].mean(axis=0).tolist(), power=power(x.N, n, grid.tracks))
    elif suite == "ablation":
        record("base", ("CLEAR", "CLEAR-CB"), detail=True)
        for label, method, options in zip(ABL, ("CLEAR-1", *["CLEAR"]*6, "CLEAR-Phased",
                "CLEAR-Q", "CLEAR-CB"), ({}, dict(data=replace(x, g=np.ones_like(x.g))),
                dict(window_kw={"reserve": [0, 1, 1]}), dict(grid_kw={"equiv": "route"}),
                dict(window_kw={"bypass": True}), dict(window_kw={"split": "half"}),
                dict(window_kw={"split": "separate"}), {}, {}, dict(phase_kw={"floor": 0})), strict=True):
            record(label, (method,), detail=True, **options)
    elif suite == "frontier":
        for i, caps in enumerate(CAP_GRID):
            record(i, FOUR, u=caps)
    elif suite == "fraction":
        for pct in (5, 10, 15, 20, 30, 50):
            record(pct, FOUR+GRIDS[2:], count=x.N*pct//100)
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
            record(f"{key}={val}", window_kw={key: [0, val, val] if key == "reserve" else val})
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
            out["boot1000"] = evaluate(x, n, ("Boot. CRC-C",), cross, "boot1000")
    elif suite == "transfer":
        target = load(folder, "FinanceBench")
        record("external", ("OOD",), source=target, clean=target)
    elif suite == "m3":
        record("M", stream="M", diagnostic=True)
    elif suite == "prompt":
        record("C", ("CLEAR",)+tuple(m for m in METHODS if m != "CLEAR"), detail=True)
    return out
