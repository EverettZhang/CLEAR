"""Paper table projections. Missing runs never contribute zero to a macro average."""
from collections import defaultdict
import csv
import io
import json
from pathlib import Path
import numpy as np
from src.baselines import OURS, METHODS, power
from tools.cache import save, load
from src.scoring import FIN, TASKS
from src.core import budget
from diagnostics import bootstrap, significance
from suites import ABL, BACKBONE, CONTROLS, CORE, FOUR, CAP_GRID, HYP, ORDER

TASK = list(TASKS)
DISPLAY = ["FinQA", "FinB.", "Hotp.", "SST-2", "AG N."]
TBD = "TBD"


def pct(v):
    return TBD if v is None else round(float(v)*100, 1)


def risk(v):
    return "/".join(f"{100*x:.1f}" for x in v[:3])


def mean(records, key):
    arr = [r.get(key) for r in records]
    return None if any(x is None for x in arr) else np.mean(arr, axis=0)


def aggregate(records):
    return {"Saved": pct(mean(records, "saved")), "E/A/B": risk(mean(records, "risk")),
            "Ov.": sum(r["over"] for r in records), "P(ex.)": pct(mean(records, "exceed")),
            "Skip2": pct(mean(records, "skip2")),
            "SkipLate": pct(mean(records, "skip")), "Tok.": pct(mean(records, "tok")),
            "Rev.": pct(mean(records, "rev")) if records[0].get("rev") is not None else "—"}


def columns(records):
    return {t: pct(r["saved"]) for t, r in zip(DISPLAY, records)}


def csv_string(rows):
    out = io.StringIO()
    keys = list(dict.fromkeys(k for row in rows for k in row))
    writer = csv.DictWriter(out, keys, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def tex(rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    def escape(s):
        return "".join("\\"+c if c in "#$%&_{}" else c for c in str(s))
    body = [" & ".join(map(escape, keys))+r" \\"]
    body.extend(" & ".join(escape(r.get(k, "")) for k in keys)+r" \\" for r in rows)
    return "\n".join(body)+"\n"


class Report:
    def __init__(self, root, reps):
        self.reps = reps
        self.runs = {tuple(f.stem.split("__")): json.loads(f.read_text(encoding="utf-8"))
                     for f in sorted((root/"runs").glob("*.json"))}
        for name, run in self.runs.items():
            for key, entry in run.items():
                if not isinstance(entry, dict) or "methods" not in entry:
                    continue
                for record in entry["methods"].values():
                    record["task"] = name[1]
                meta = entry["meta"]
                revisions = sum(m["changed"] for m in entry["methods"].values())
                gain = sum(v[3] for k, v in meta.get("attr", {}).items()
                           if k in ("SST-2", "World↔Sci", "Biz↔Sport"))
                if (meta.get("dom") or any(meta.get("refined_dom", {}).values()) or
                        meta.get("within") == 0 or revisions or gain or run.get("mono", {}).get("Rev.2")):
                    raise ValueError(f"Protocol violation in {name}/{key}, inspect the raw run")
        self.tables = defaultdict(list)
        self.fig = defaultdict(list)
        self.data = json.loads((root/"settings.json").read_text(encoding="utf-8"))["data_dir"]

    def group(self, suite, pair="Primary", tasks=TASK):
        rows = [self.runs.get((suite, t, pair)) for t in tasks]
        return rows if all(rows) else []

    @staticmethod
    def get(group, key, name=None):
        return [r[str(key)]["methods"][name] if name else next(iter(r[str(key)]["methods"].values()))
                for r in group]

    def comparisons(self, label, family):
        if not family:
            return
        # Each column is a contrast. Keep the same audit index across tasks.
        deltas = np.column_stack([np.mean([np.array(x["series"])[:, 0]-np.array(y["series"])[:, 0]
                                for x, y in zip(a, b, strict=True)], axis=0) for _, a, b in family])
        item_ci = {}
        rng = np.random.default_rng(2026)
        for task in TASK:
            pairs = [(j, x, y) for j, (_, a, b) in enumerate(family)
                     for x, y in zip(a, b) if x["task"] == task]
            if not pairs:
                continue
            values = np.column_stack([np.subtract(x["items"], y["items"]) for _, x, y in pairs])
            samples = bootstrap([values], self.reps, rng)
            for col, (j, _, _) in enumerate(pairs):
                item_ci.setdefault(j, []).append(samples[:, col])
        for j, ((title, a, b), v) in enumerate(zip(family, significance(deltas, self.reps))):
            lo, hi = np.quantile(np.mean(item_ci[j], axis=0)*100, [.025, .975])
            row = dict(Method=title, Δ=round(v["delta"], 2), low=v["low"], high=v["high"],
                       CI=f"[{v['low']:.2f}, {v['high']:.2f}]", ItemCI=f"[{lo:.2f}, {hi:.2f}]",
                       p=round(v["p"], 6), Holm=round(v["Holm"], 6),
                       MCSE_pp=round(v["mcse"], 4) if v["mcse"] is not None else "—")
            if label == "finance-controls":
                row.update({"Task": a[0]["task"], "Control": title.split(" ", 1)[1],
                            "Saved": pct(b[0]["saved"]), "E/A/B": risk(b[0]["risk"])})
            self.tables[label].append(row)
            if label == "app_signif_abl":
                self.fig["abl_cb"].append(dict(Panel="a", **row))

    def main(self):
        T = self.tables
        group = self.group("main") or self.group("baseline")
        if not group:
            return
        methods = [m for m in METHODS if m in group[0]["C"]["methods"]]
        data = {m: self.get(group, "C", m) for m in methods}
        paired = np.column_stack([np.mean([np.array(r["series"])[:, 0] for r in data[m]],
                                           axis=0) for m in methods])
        boot = bootstrap([paired], self.reps)
        for j, (m, rows) in enumerate(data.items()):
            a = aggregate(rows)
            primary = dict(a)
            primary["Over"] = primary.pop("P(ex.)")
            high = self.get(group, "20", m)
            primary["Saved20"] = pct(mean(high, "saved"))
            primary["Over20"] = pct(mean(high, "exceed"))
            if not m.startswith("Stage "):
                T["main_exp"].append(dict(Method=m, **columns(rows), **primary))
            lo, hi = 100*np.quantile(boot[:, j], [.025, .975])
            for panel, keys in (("QA", DISPLAY[:3]), ("Cls", DISPLAY[3:])):
                T["all"].append({"Panel": panel, "Method": m, **{k: columns(rows)[k] for k in keys},
                                 "Mean": a["Saved"], "95% CI": f"[{lo:.2f}, {hi:.2f}]", "Ov.": a["Ov."]})
            if m in (*FOUR, "FrugalGPT", "AutoMix"):
                raw = [np.array(r["series"]) for r in rows]
                for task, series in zip(TASK+["Pooled"], raw+[np.vstack(raw)]):
                    excess = np.maximum(0., series[:, 1:4]-np.array(CAP_GRID[0]))
                    for k, dim in enumerate("EAB"):
                        p95, p99 = 100*np.quantile(excess[:, k], [.95, .99])
                        T["app_tail" if task == "Pooled" else "tail_by_task"].append(
                            {"Task": task, "Method": m, "Dim": dim, "Saved": pct(series[:, 0].mean()),
                             "P(ex.)": pct((excess.max(axis=1) > 1e-12).mean()),
                             "Q95": round(p95, 2), "Q99": round(p99, 2)})
            if m in CORE:
                err = []
                for t, r in zip(TASK, rows):
                    N, n = TASKS[t]
                    value = r["risk"][0]*(N-n)/(N*r["saved"]) if r["saved"] else None
                    err.append(value)
                    T["risk"].append({"Task": t, "Method": m, "E/A/B": risk(r["risk"]),
                                      "Rel. Err.": pct(value)})
                T["risk"].append({"Task": "Mean", "Method": m, "E/A/B": a["E/A/B"],
                                  "Rel. Err.": pct(np.mean(err)) if None not in err else "—"})
        if "CLEAR" in methods:
            self.comparisons("app_signif", [(m, data[m], data["Late scan"])
                             for m in (*OURS, "Boot. CRC-C")])
            self.cost(data)
            T["app_prompt"].append(dict(Prompt="P0", **aggregate(data["CLEAR"])))
            for variant in ["P1", "P2"]:
                group = self.group("prompt", variant)
                T["app_prompt"].append(dict(Prompt=variant, **(aggregate(self.get(group, "C", "CLEAR"))
                    if group else {k: TBD for k in aggregate(data["CLEAR"])})))

    def cost(self, data):
        path = Path(self.data)/"pricing_and_meta.json"
        meta = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        batches = [load(self.data, t) for t in TASK]
        rates = meta.get("prices_per_million", {}).get("terra")
        for m in ("Stage 1 only", "Stage 2 only", "Stage 3 only", "Late scan", "CLEAR", "CLEAR-CB"):
            rows = data[m]
            total, remote, sampling, latency = [], [], [], []
            for t, r, x in zip(TASK, rows, batches):
                calls = np.array(r["calls"])
                key = t+"/terra"
                main = calls[:, None]*x.tok[:, -1]
                early = x.tok[:, 0] if m in ("Stage 1 only", "CLEAR", "CLEAR-CB") else 0
                middle = x.tok[:, 1] if m in ("Stage 2 only", "CLEAR") else 0
                total.append((main+early+middle).mean(axis=0))
                remote.append(main.mean(axis=0))
                if key in meta.get("sampling", {}):
                    sampling.append((main+calls[:, None]*np.array(meta["sampling"][key])).mean(axis=0))
                serial = meta.get("serial_ms", {})
                if m.startswith("Stage "):
                    role = {"Stage 1 only": "qwen", "Stage 2 only": "qwen27", "Stage 3 only": "terra"}[m]
                    measurements = serial.get(t+"/"+role, [])
                    if len(measurements) >= 64:
                        latency.extend(measurements)
            def dollars(arr):
                if not rates or len(arr) != 5:
                    return TBD
                return round(float(np.mean(arr, axis=0) @ np.array([rates["in"], rates["out"]]))/1000, 5)
            measured = np.asarray(self.latency.get(m, []), dtype=float)
            if measured.size and (measured.ndim != 1 or len(measured) < 64 or
                                  np.any(measured < 0) or not np.isfinite(measured).all()):
                raise ValueError(f"{m} needs at least 64 nonnegative finite measurements")
            tin, tout = np.mean(total, axis=0)
            self.tables["app_cost"].append({"Method": m, "Saved": pct(mean(rows, "saved")),
                "Tok.": pct(mean(rows, "tok")), "In/it": round(tin, 1), "Out/it": round(tout, 1),
                "$/1k": dollars(remote), "Tot.$/1k": dollars(sampling),
                "ms/it": (round(float(np.median(measured)), 2) if measured.size else
                          round(float(np.median(latency)), 2) if len(latency) >= 320 else TBD),
                "ms_source": ("measured E2E" if measured.size else
                              "serial main" if len(latency) >= 320 else TBD),
                "CPU ms/batch": round(mean(rows, "ms"), 3), "Dcl": round(mean(rows, "closers"), 2)})

    def variants(self):
        family = []
        for pair in ("Primary", "SwapS1", "SwapS2"):
            group = self.group("backbone", pair)
            if not group and pair == "Primary":
                group = self.group("main")
            if not group:
                continue
            for m in BACKBONE:
                rows = self.get(group, "C", m)
                a = aggregate(rows)
                self.tables["app_backbone_full"].append(dict(Pair=pair, Method=m, Mean=a["Saved"], **a))
                if m in CORE:
                    self.tables["backbone_exp"].append({"Pair": pair, "Method": m, **columns(rows),
                        "Mean": a["Saved"], "Ov.": a["Ov."], "Over": a["P(ex.)"]})
                if pair != "Primary" and m in CORE[:2]:
                    family.append((pair+" "+m, rows, self.get(group, "C", "Late scan")))
        if len(family) == 4:
            self.comparisons("app_signif_swap", family)
        group = self.group("ablation")
        if not group:
            return
        family = []
        for m, labels in (("CLEAR", ABL[:7]), ("CLEAR-CB", ABL[7:])):
            full = self.get(group, "base", m)
            for name in ["Full", *labels]:
                rows = full if name == "Full" else self.get(group, name)
                a = aggregate(rows)
                self.tables["abl_clear"].append({"Block": m, "Variant": name, "All 5": a["Saved"],
                    "Δ": round(100*(mean(rows, "saved")-mean(full, "saved")), 2),
                    "Cls.": pct(mean(rows[3:], "saved")), "FinQA": pct(rows[0]["saved"]),
                    "E/A/B": a["E/A/B"]})
                if name != "Full":
                    family.append((name, rows, full))
        self.comparisons("app_signif_abl", family)

    def diagnostics(self):
        T = self.tables
        group = self.group("diagnostics")
        T["power"] = [dict(Task=t, **power(*TASKS[t], tracks)) for tracks in (117, 16) for t in TASK]
        if not group:
            return
        changes, quality, eonly, oracle = [], [], [], []
        for task, row in zip(TASK, group):
            T["power_actual"].append(dict(Task=task, **row["power"]))
            T["cpu_mono"].append(dict(Task=task, **row["mono"]))
            q = row["quality"]
            quality.append(q)
            S = row["C"]["meta"]
            N, n, b = S["N"], S["n"], np.array(S["b"])
            M = row["C"]["methods"]
            base, cb = M["CLEAR"], M["CLEAR-CB"]
            p, l, j = (M[k]["saved"] for k in ("CLEAR-1", "CLEAR", "CLEAR+Joint"))
            T["app_budget_use"].append({"Task": task, "N/n": f"{N}/{n}", "b": str(b.tolist()),
                "Effective": risk(b/(n+1)), "Cl.": risk(S["spent"]/b), "Cb.": risk(cb["spent"]/b)})
            T["app_loo_check"].append({"Task": task, "LOO": N-n, "Total": S["total"],
                "Dom.": S["dom"], "P1 rev.": base["changed"], "Bud.": S["within"],
                "Tight Dom.": S["refined_dom"].get("Tight", "—"), "Joint Dom.": S["refined_dom"]["CLEAR+Joint"],
                "Rev.1": row["mono"]["Rev.1"], "Rev.middle": row["mono"]["Rev.middle"], "Rev.2": row["mono"]["Rev.2"]})
            count, chg, revoked = S["changes"]
            changes.append([p, base["rev"], chg/max(count, 1), revoked/max(count, 1)])
            med, hi, end = base["width"]
            shares = np.array([p, l-p, j-l])
            T["cpu_window"].append({"Task": task, "Med": med, "p90": hi, "p99": end,
                "=1 (%)": pct(base["single"]), **{k: pct(v/j) if j else "—"
                for k, v in zip(["P1", "P2", "J"], shares)}})
            self.fig["mech_panels"].append(dict(Panel="b", Task=task,
                **{k: 100*v for k, v in zip(["P1", "P2", "Joint", "Review"],
                [*shares*N/(N-n), 1-j*N/(N-n)])}))
            for key, (size, inspect, to, jt, jo) in S["attr"].items():
                T["cpu_joint_attr"].append({"Pair": key, "N exposures": size,
                    **{k: pct(v/size) if size else "—" for k, v in zip(
                        ["Insp.", "T−O", "J−T", "J−O"], [inspect, to, jt, jo])}})
            e = row["E"]["methods"]["CLEAR"]
            breach = (np.array(e["series"])[:, 2:4] > .03).any(axis=1).mean()
            eonly.append([e["saved"], *e["risk"], breach, row["oracle"]])
            oracle.append(row["oracle"])
        for t, vals, eff, qual, stage in zip(TASK+["Mean"], changes+[np.mean(changes, axis=0)],
                eonly+[np.mean(eonly, axis=0)], quality+[{k: mean(quality, k) for k in quality[0]}],
                [r["stage"] for r in group]+[mean(group, "stage")]):
            T["idea_exp"].append(dict(Panel="a", Task=t, **dict(zip(
                ["P1 Rel.", "Rev.", "L. Chg.", "L. Rev."], map(pct, vals)))))
            T["app_eonly_oracle"].append({"Panel": "a", "Task": t, "E-only": pct(eff[0]),
                "E/A/B": risk(eff[1:4]), "Breach%": pct(eff[4]), "Oracle": pct(eff[5])})
            T["app_calib"].append(dict(Task=t, **{k: round(v, 4 if k.startswith("B") else 1)
                                                   for k, v in qual.items()}))
            T["stage_acc"].append({"Task": t, "S1 Acc": round(qual["A1"], 1),
                "S2 Acc": round(qual["A2"], 1), "S1 E/A/B": risk(stage[0]), "S2 E/A/B": risk(stage[1]),
                "S1 ECE": round(qual["E1"], 1), "S2 ECE": round(qual["E2"], 1),
                "S3 Acc": round(qual["A3"], 1), "S3 ECE": round(qual["E3"], 1),
                "S3 E/A/B": risk(stage[2]), "ΔAcc": round(qual["A2"]-qual["A1"], 2),
                "ΔAcc31": round(qual["A3"]-qual["A1"], 2)})
        for m in CORE:
            rows = self.get(group, "C", m)
            T["app_eonly_oracle"].append({"Panel": "b", "Method": m,
                "Saved (% Oracle)": pct(np.mean([r["saved"]/v for r, v in zip(rows, oracle)]))
                    if min(oracle)>0 else "—", "E/A/B": risk(mean(rows, "risk"))})
        for task, data in [(TASK[i], [group[i]]) for i in (0, 1, 3, 4)]+[("Mean (5)", group)]:
            a, b = (mean(self.get(data, "C", m), "saved") for m in ("CLEAR", "CLEAR+Joint"))
            T["idea_exp"].append({"Panel": "b", "Task": task, "Base": pct(a),
                                  "+Joint": pct(b), "Δ": round((b-a)*100, 2)})

    def finance(self):
        group = self.group("finance", tasks=FIN)
        family = []
        for task in FIN:
            run = self.runs.get(("finance", task, "Primary"))
            if not run:
                continue
            orig = run["original"]["methods"]
            for m in CONTROLS:
                family.append((task+" "+m, [orig["CLEAR"]], [orig[m]]))
            if task == "FinanceBench":
                for m in ("CLEAR", *CONTROLS):
                    for setting in ("original", "normalized"):
                        r = run.get(setting, {}).get("methods", {}).get(m)
                        self.tables["format"].append({"Rule": m, "Reference": setting,
                            "Saved": pct(r["saved"]) if r else TBD, "E/A/B": risk(r["risk"]) if r else TBD,
                            "Rel. err.": (pct(r["rho"][0]) if r["rho"] else "—") if r else TBD})
            for label, key in (("original", "paths"), ("extended", "extended_paths")):
                if key not in run:
                    continue
                for subset in ("Full", "Unaudited"):
                    v = run[key][subset]
                    self.tables["finance-reversals"].append({"Task": task, "Mask": label, "Set": subset,
                        "Paths": v["paths"], "+": v["positive"], "-": v["negative"],
                        "Rev. B": pct(v["reversing"]) if v["paths"] else "—",
                        "Fixed": pct(v["fixed"]) if v["paths"] else "—",
                        "Range_pp": v["range_pp"] if v["range_pp"] is not None else "—",
                        "Draws with reversal": v.get("draws_with_reversals", ""),
                        "Example": json.dumps(run[key]["examples"][subset], ensure_ascii=False)})
        if not group:
            return
        self.comparisons("finance-controls", family)
        for key, method, label in [
                ("no_credit", "CLEAR-Phased", "None"),
                *((f"credit={v}", m, name) for v in (1., 1.7)
                  for m, name in [("CLEAR-CB", "Phase A"), ("CLEAR-Q", "Both phases")]),
                ("allocation", "CompCRC", "Equal floors"),
                ("allocation", "Remainder to late", "Remainder to late")]:
            rows = self.get(group, key, method)
            self.tables["matched-ablation"].append({"Check": label, "Credit": key.split("=")[1] if "=" in key else "—",
                                                    **columns(rows), "E/A/B": risk(mean(rows, "risk"))})

    def sweeps(self):
        T = self.tables
        for pair in ("Primary", "SwapS1", "SwapS2"):
            group = self.group("frontier", pair)
            if not group:
                continue
            for i, caps in enumerate(CAP_GRID):
                for m in FOUR:
                    rows = self.get(group, i, m)
                    a = aggregate(rows)
                    r = mean(rows, "risk")
                    if pair == "Primary":
                        T["app_frontier"].append(dict(Caps=str(caps), Method=m, **a))
                    self.fig["rq1_grid"].append(dict(Pair=pair, Method=m, u_E=100*caps[0],
                        u_AB=100*caps[1], Saved=100*mean(rows, "saved"),
                        E=100*r[0], A=100*r[1], B=100*r[2], Tok=a["Tok."]))
        for suite, name in [("fraction", "app_audit_frac"), ("shift", "app_shift"),
                ("order", "cpu_order"), ("nonmono", "cpu_nonmono_baselines"),
                ("grid", "cpu_grid_equiv"), ("calib", "cpu_calib"),
                ("noise", "cpu_shift_noise"), ("hyp", "app_hyp_full"), ("trip", None)]:
            group = self.group(suite)
            if not group:
                continue
            keys = {"order": [f"{k}={v}" for k, v in ORDER], "hyp": [k for k, _ in HYP],
                    "fraction": ["5", "10", "15", "20", "30", "50"],
                    "trip": ["1", "2", "3", "5", "10"], "nonmono": ["C"],
                    "shift": ["-0.2", "-0.1", "0.0", "0.1", "0.2"]}.get(suite, list(group[0]))
            for key in keys:
                for m in group[0][key]["methods"]:
                    rows = self.get(group, key, m)
                    a = aggregate(rows)
                    if suite == "trip":
                        self.fig["abl_cb"].append(dict(Panel="b", b_A=int(key), Method=m,
                            Trip=pct(mean(rows, "trip")) if m == "CLEAR-CB" else "N/A",
                            Saved=a["Saved"]))
                        continue
                    record = dict(Setting=key, Method=m, **a)
                    if suite == "fraction":
                        record["AB_breaches"] = sum(r["ab_breaches"] for r in rows)
                    if suite == "nonmono":
                        record["Penalty"] = {"Det.-Stab.": "worst-case 1 (proxy only)",
                            "Empirical grid": "0 (uncorrected)", "CLEAR": "0 (LOO)",
                            "Aldirawi-Grid": "sqrt(log(RK)/(2n))"}[m]
                    if suite == "shift":
                        record.update({"FinQA": pct(rows[0]["saved"]), "SST-2": pct(rows[3]["saved"]),
                                       "Mean": a["Saved"]})
                    elif suite == "hyp":
                        ref = self.get(group, "default")
                        record.update(Trip=pct(mean(rows, "trip")),
                                      Δ=round(100*(mean(rows, "saved")-mean(ref, "saved")), 2))
                    elif suite == "grid":
                        record["|W| med."] = mean(rows, "width")[0]
                    elif suite == "calib":
                        record["A3"] = "No" if key in ("OOF", "Platt") else "Yes"
                    T[name].append(record)
            if suite == "grid" and "R5" not in keys:
                T[name].append(dict(Setting="R5", Saved=TBD, Reason="requires --l0"))
            if suite == "calib" and "external" not in keys:
                T[name].append(dict(Setting="external", Saved=TBD, Reason="requires --external"))
        group = self.group("batch", tasks=["FinQA", "AGNews"])
        if group:
            for key in sorted(group[0], key=int):
                n = int(key)//10
                T["cpu_batch_n"].append({"N": int(key), "n": n, "b": str(budget(n).tolist()),
                                         "Effective_A": round(100*budget(n)[1]/(n+1), 2), **{
                    m: pct(mean(self.get(group, key, m), "saved")) for m in CORE[:2]}})
        group = self.group("compute", tasks=["AGNews"])
        if group:
            for key in sorted(group[0], key=int):
                r = group[0][key]
                T["app_compute"].append({"Kmax": int(key), "Scale": round(int(key)/175, 2), "K": r["K"], "Sav.": round(r["Saved"], 1),
                    "Cal": round(r["Cal"], 3), "+J": round(r["Joint"], 3), "MB": round(r["MB"], 3),
                    "Casc": round(r["Casc"], 3), "Build": round(r["build_ms"], 3)})
        group = self.group("synthetic", tasks=["Synthetic"])
        if group:
            for key, data in sorted(group[0].items(), key=lambda kv: float(kv[0])):
                M = data["methods"]
                T["app_kappa"].append({"kappa": float(key), "CLEAR": pct(M["CLEAR"]["saved"]),
                    "Late": pct(M["Late scan"]["saved"]), "CL. E/A/B": risk(M["CLEAR"]["risk"]),
                    "Lt. E/A/B": risk(M["Late scan"]["risk"])})
                for m, r in M.items():
                    self.fig["mech_panels"].append(dict(Panel="a", kappa=float(key), Method=m,
                                                         Saved=100*r["saved"]))
        for suite, task, pair, key, title in (
                *(("m3", t, "Primary", "M", "M3 "+t) for t in TASK),
                ("transfer", "FinQA", "Primary", "external", "OOD FinQA→FinB."),
                ("diagnostics", "FinanceBench", "Primary", "C", "In-domain FinB.")):
            group = self.group(suite, pair, [task])
            if group:
                r = group[0][key]
                d = r["methods"]["OOD" if suite == "transfer" else "CLEAR"]
                T["app_m3_ood"].append({"Setting": title, "Saved": pct(d["saved"]),
                    "Final": pct(d["final"]), "E/A/B": risk(d["risk"]), "Skip": pct(d["skip"]),
                    "LOO": r["meta"].get("dom", "—")})
        # Always export partial runs, including single tasks and individual sweeps.
        for (suite, task, pair), data in self.runs.items():
            if suite == "compute":
                continue
            for setting, entry in data.items():
                if not isinstance(entry, dict) or "methods" not in entry:
                    continue
                methods, meta = entry["methods"], entry["meta"]
                tag = dict(Task=task, Pair=pair, Suite=suite, Setting=setting)
                if suite == "streams" or (suite == "nonmono" and setting == "boot1000"):
                    for m, r in methods.items():
                        T["stream_detail"].append(dict(Task=task, Stream=setting, Method=m,
                                                       Draws=r["draws"], **aggregate([r])))
                if "dom" in meta:
                    clear = methods["CLEAR"]
                    # The rounded cap induces exactly the same integer budget.
                    T["headroom"].append(dict(**tag, N=meta["N"], n=meta["n"],
                        Saved=pct(clear["saved"]), Oracle=pct(meta["oracle"]),
                        Conservatism_pp=round(100*(meta["oracle"]-clear["saved"]), 3),
                        Rounding_pp=0, LOO=meta["total"], Dom=meta["dom"],
                        BudgetOK=meta["within"], Revisions=clear["changed"],
                        Slack_pp=risk(np.array(meta["b"])/(meta["n"]+1)-clear["risk"])))
                cis = {}
                if "series" in next(iter(methods.values())):
                    series = np.column_stack([np.array(r["series"])[:, 0] for r in methods.values()])
                    ci = 100*np.quantile(bootstrap([series], self.reps), [.025, .975], axis=0)
                    cis = dict(zip(methods, ci.T))
                for m, r in methods.items():
                    limits = cis.get(m)
                    T["per_task"].append(dict(**tag, Method=m,
                        SD=pct(r["sd"]), Draws=r["draws"], **aggregate([r]),
                        CI95=("" if limits is None else f"[{limits[0]:.2f}, {limits[1]:.2f}]"),
                        Released_EAB=risk(r["rho"]) if r["rho"] else "—",
                        Gated_error=pct(r["gated_error"]) if "gated_error" in r else "",
                        Signed_excess=r.get("excess", "")))

    def export(self, folder, human=None, latency=None):
        self.latency = json.loads(latency.read_text(encoding="utf-8")) if latency else {}
        self.main()
        self.variants()
        self.diagnostics()
        self.finance()
        self.sweeps()
        if human:
            self.tables["app_human"] = json.loads(human.read_text(encoding="utf-8"))
        labels = []
        for kind, prefix, datasets in (("tables", "tab", self.tables), ("figures", "fig", self.fig)):
            for name, rows in sorted(datasets.items()):
                if not rows:
                    continue
                path = folder/kind/name
                save(path.with_suffix(".csv"), csv_string(rows))
                if kind == "tables":
                    save(path.with_suffix(".tex"), tex(rows))
                partial = any(TBD in row.values() for row in rows)
                labels.append(dict(Label=f"{prefix}:{name}", File=f"{kind}/{name}.csv",
                                   Rows=len(rows), Status="partial" if partial else "computed"))
        save(folder/"index.csv", csv_string(labels))
