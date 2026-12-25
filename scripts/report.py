"""Paper table projections. Missing runs never contribute zero to a macro average."""
import csv
import io
import json
from pathlib import Path
import numpy as np
from src.baselines import OURS, METHODS, power
from src.cache import pin, load
from src.scoring import TASKS
from diagnostics import bootstrap, significance
from suites import ABL, BACKBONE, CORE, FOUR, CAP_GRID, HYP, ORDER

TABLES = """main_exp backbone_exp abl_clear idea_exp all risk app_budget_use app_loo_check
app_frontier app_backbone_full stage_acc app_kappa app_eonly_oracle app_tail app_m3_ood
app_shift cpu_mono cpu_nonmono_baselines cpu_window app_audit_frac cpu_batch_n cpu_order
app_compute cpu_grid_equiv cpu_calib cpu_shift_noise app_hyp_full cpu_joint_attr app_cost
app_calib app_signif app_signif_swap app_signif_abl app_prompt app_human""".split()
FIGURES = ("rq1_grid", "abl_cb", "mech_panels")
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
            "Skip2": pct(mean(records, "skip")), "Tok.": pct(mean(records, "tok")),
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


def serialize(x):
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(repr(x))


class Report:
    def __init__(self, root, reps):
        self.root = root
        self.reps = reps
        self.runs = {tuple(f.stem.split("__")): json.loads(f.read_text(encoding="utf-8"))
                     for f in sorted((root/"runs").glob("*.json"))}
        self.tables = {name: [] for name in TABLES}
        self.fig = {name: [] for name in FIGURES}
        self.settings = json.loads((root/"settings.json").read_text(encoding="utf-8"))
        self.data = self.settings.get("data_dir")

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
        items = [np.column_stack([np.subtract(a[i]["items"], b[i]["items"]) for _, a, b in family])
                 for i in range(5)]
        for (title, a, b), v in zip(family, significance(items, self.reps)):
            sd = np.array([np.array(x["series"])[:, 0]-np.array(y["series"])[:, 0]
                           for x, y in zip(a, b)])
            row = dict(Method=title, Δ=round(v["delta"], 2),
                       CI=f"[{v['low']:.2f}, {v['high']:.2f}]",
                       p=round(v["p"], 6), Holm=round(v["Holm"], 6),
                       SD_pp=round(float(sd.mean(axis=0).std(ddof=0)*100), 2),
                       step_low=round(v["step_low"], 2), step_high=round(v["step_high"], 2))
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
        boot = bootstrap([np.column_stack([data[m][i]["items"] for m in methods])
                          for i in range(5)], self.reps)
        T["tail_by_task"] = []
        for j, (m, rows) in enumerate(data.items()):
            a = aggregate(rows)
            primary = dict(a)
            primary["Over"] = primary.pop("Ov.")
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
                T["app_prompt"].append(dict(Prompt=variant, **(aggregate(self.get(group, "C"))
                    if group else {k: TBD for k in aggregate(data["CLEAR"])})))

    def cost(self, data):
        path = Path(self.data)/"pricing_and_meta.json"
        meta = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        batches = [load(self.data, t) for t in TASK]
        rates = meta.get("prices_per_million", {}).get("terra")
        for m in ("Stage 1 only", "Stage 2 only", "Late scan", "CLEAR", "CLEAR-CB"):
            rows = data[m]
            total, remote, sampling, latency = [], [], [], []
            for t, r, x in zip(TASK, rows, batches):
                calls = np.array(r["calls"])
                key = t+"/terra"
                main = calls[:, None]*x.tok[:, 1]
                total.append((main+x.tok[:, 0]*(m not in ("Stage 2 only", "Late scan"))).mean(axis=0))
                remote.append(main.mean(axis=0))
                if key in meta.get("sampling", {}):
                    sampling.append((main+calls[:, None]*np.array(meta["sampling"][key])).mean(axis=0))
                serial = meta.get("serial_ms", {})
                if m in ("Stage 1 only", "Stage 2 only"):
                    measurements = serial.get(t+("/qwen" if m == "Stage 1 only" else "/terra"), [])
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
                        "Mean": a["Saved"], "Ov.": a["Ov."], "P(ex.)": a["P(ex.)"]})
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
        T["power"] = [dict(Task=t, **power(*TASKS[t])) for t in TASK]
        if not group:
            return
        T["power_actual"] = []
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
                "Rev.1": row["mono"]["Rev.1"], "Rev.2": row["mono"]["Rev.2"]})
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
                "ΔAcc": round(qual["A2"]-qual["A1"], 2)})
        for m in CORE:
            rows = self.get(group, "C", m)
            T["app_eonly_oracle"].append({"Panel": "b", "Method": m,
                "Saved (% Oracle)": pct(np.mean([r["saved"]/v for r, v in zip(rows, oracle)]))
                    if min(oracle)>0 else "—", "E/A/B": risk(mean(rows, "risk"))})
        for task, data in [("SST-2", group[3:4]), ("AGNews", group[4:]), ("Mean (5)", group)]:
            a, b = (mean(self.get(data, "C", m), "saved") for m in ("CLEAR", "CLEAR+Joint"))
            T["idea_exp"].append({"Panel": "b", "Task": task, "Base": pct(a),
                                  "+Joint": pct(b), "Δ": round((b-a)*100, 2)})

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
                T["cpu_batch_n"].append({"N": int(key), "n": int(key)//10, **{
                    m: pct(mean(self.get(group, key, m), "saved")) for m in CORE[:2]}})
        group = self.group("compute", tasks=["AGNews"])
        if group:
            for key in sorted(group[0], key=int):
                r = group[0][key]
                T["app_compute"].append({"Kmax": int(key), "K": r["K"], "Sav.": round(r["Saved"], 1),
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
                ("m3", "FinQA", "M3", "M", "M3 FinQA"), ("m3", "SST-2", "M3", "M", "M3 SST-2"),
                ("transfer", "FinQA", "Primary", "external", "OOD FinQA→FinB."),
                ("diagnostics", "FinanceBench", "Primary", "C", "In-domain FinB.")):
            group = self.group(suite, pair, [task])
            if group:
                r = group[0][key]
                d = r["methods"]["OOD" if suite == "transfer" else "CLEAR"]
                T["app_m3_ood"].append({"Setting": title, "Saved": pct(d["saved"]),
                    "Final": pct(d["final"]), "E/A/B": risk(d["risk"]), "Skip": pct(d["skip"]),
                    "LOO": r["meta"].get("dom", "—")})
        for (suite, task, pair), data in self.runs.items():
            if suite == "streams" or (suite == "nonmono" and "boot1000" in data):
                for k, v in data.items():
                    if suite == "nonmono" and k != "boot1000":
                        continue
                    for m, r in v["methods"].items():
                        T.setdefault("stream_detail", []).append(dict(Task=task, Stream=k,
                            Method=m, Draws=r["draws"], **aggregate([r])))
        # Retain useful per-task rows even for explicitly partial runs.
        for (suite, task, pair), data in self.runs.items():
            if suite not in ("main", "baseline", "backbone", "ablation"):
                continue
            for k, v in data.items():
                for m, r in v["methods"].items():
                    T.setdefault("per_task", []).append(dict(Task=task, Pair=pair, Suite=suite,
                        Setting=k, Method=m, SD=pct(r["sd"]), Draws=r["draws"], **aggregate([r])))

    def export(self, folder, human=None, latency=None):
        self.latency = json.loads(latency.read_text(encoding="utf-8")) if latency else {}
        self.main()
        self.variants()
        self.diagnostics()
        self.sweeps()
        if human:
            self.tables["app_human"] = json.loads(human.read_text(encoding="utf-8"))
        labels = []
        for kind, datasets in (("tables", self.tables), ("figures", self.fig)):
            for name, values in datasets.items():
                path = folder/kind/name
                rows = values or [{"Status": TBD}]
                pin(path.with_suffix(".csv"), csv_string(rows))
                if kind == "tables":
                    pin(path.with_suffix(".json"), json.dumps(rows, ensure_ascii=False,
                        allow_nan=False, default=serialize, indent=2))
                    pin(path.with_suffix(".tex"), tex(rows))
                labels.append(dict(Label=("tab:" if kind == "tables" else "fig:")+name,
                    File=f"{kind}/{name}.csv", Rows=len(values), Status=(
                    TBD if not values else "partial" if any(TBD in r.values() for r in rows)
                    else "computed")))
        pin(folder/"index.csv", csv_string(labels))
        pin(folder/"export.json", json.dumps(dict(bootstrap=self.reps, settings=self.settings,
                                                     latency=self.latency),
                                             ensure_ascii=False, indent=2))
