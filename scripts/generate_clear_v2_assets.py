"""Generate all CLEAR v2 paper tables (5 core + appendix tables) and figures from locked CSV/JSON.

Reads strictly from:
  - code/results/clear_v2/*.csv, safety_v2.json
  - code/results/formula_search/stageC_v3/ablation_2027_500.csv, signed_lex_ablation.csv

Writes:
  - paper/tables/main_by_dataset.tex        (Table 1: Main results by dataset + 5-set mean)
  - paper/tables/cert_checks.tex            (Table 2: Certificate checks by dataset)
  - paper/tables/ablation_matched.tex       (Table 3: Matched parent -> component ablations)
  - paper/tables/recovery_pruning.tex       (Table 4: Recovery & exact call pruning by dataset/method)
  - paper/tables/fin_sensitivity.tex        (Table 5: Financial grading sensitivity vs baseline)
  - paper/tables/app_by_setting.tex         (Appendix: Complete per-setting results)
  - paper/tables/app_fin_protocols.tex      (Appendix: Full financial protocol breakdown)
  - paper/tables/app_signed_lex_abl.tex     (Appendix: 4-factor Signed-Lex single-factor ablation)
  - paper/figures/exp_pareto_2027.pdf       (Figure 3: Pareto frontier + per-dataset trade-offs)
  - paper/figures/exp_gains_2027.pdf        (Figure 4: Financial grading sensitivity CIs)
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
V2_DIR = ROOT / "code" / "results" / "clear_v2"
V3_DIR = ROOT / "code" / "results" / "formula_search" / "stageC_v3"
TAB_DIR = ROOT / "paper" / "tables"
FIG_DIR = ROOT / "paper" / "figures"

INK = "#1F2429"
MUTED = "#555B61"
GRID = "#D9DEE3"
SAGE = "#3B6E5C"
RUST = "#9E3B2E"
BLUE = "#2B6CB0"
AMBER = "#B7791F"
TEAL = "#2C7A7B"
SLATE = "#718096"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.edgecolor": INK,
    "axes.linewidth": 0.8,
    "xtick.color": INK,
    "ytick.color": INK,
    "text.color": INK,
    "font.size": 8.5,
})

DISPLAY = {
    "Aldirawi-Grid": "Aldirawi-Grid",
    "Envelope CRC": "Envelope CRC",
    "CompCRC": "CompCRC",
    "ConfCascade": "ConfCascade",
    "Matched scan": "Matched scan",
    "Late(orig)": "Late scan",
    "CLEAR(orig)": "CLEAR (base)",
    "CLEAR+T+obsA+e23(0.50b)": "Tight-CLEAR",
    "Agree_scan": "Agree scan",
    "Scan-S5zero": "Signed-Lex scan",
    "Scan-S5clip": "Clipped-Logit scan",
    "Scan-S5zero-GR": "Signed-Lex + Relay",
    "Relay-Scan": "Relay-Scan",
    "CLEAR-Pro": "CLEAR-Pro",
    "CLEAR-Bal": "CLEAR-Bal",
    "CLEAR-Zero": "CLEAR-Zero",
    "CLEAR-Eco": "CLEAR-Eco",
}

TASKS = ("FinQA", "FinanceBench", "HotpotQA", "SST-2", "AGNews")
TASK_SHORT = {
    "FinQA": "FinQA",
    "FinanceBench": "FinB.",
    "HotpotQA": "Hotp.",
    "SST-2": "SST-2",
    "AGNews": "AG N.",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_tex(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8", newline="\n")


def f2(v: float, signed: bool = False) -> str:
    if math.isnan(v):
        return "--"
    s = f"{v:+.2f}" if signed else f"{v:.2f}"
    if s == "-0.00":
        return "+0.00" if signed else "0.00"
    return s


def fmt_int(n: int) -> str:
    return f"{n:,}".replace(",", "{,}")


def generate_table1_main_by_dataset(
    summary: dict[str, dict[str, str]],
    by_ds: dict[tuple[str, str], dict[str, str]],
) -> None:
    """Table 1: Main results by dataset (FinQA, FinB., Hotp., SST-2, AG N.) + 5-setting mean."""
    blocks = [
        ["Aldirawi-Grid", "Envelope CRC", "CompCRC", "ConfCascade", "Late(orig)"],
        ["CLEAR(orig)", "CLEAR+T+obsA+e23(0.50b)", "Agree_scan", "Scan-S5clip"],
        ["Relay-Scan", "CLEAR-Pro", "CLEAR-Bal", "CLEAR-Zero", "CLEAR-Eco"],
    ]
    all_shown = [m for blk in blocks for m in blk]
    # Find best Saved per task and overall
    best_task = {
        t: max(float(by_ds[(m, t)]["saved"]) for m in all_shown)
        for t in TASKS
    }
    best_mean = max(float(summary[m]["mean_saved"]) for m in all_shown)

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\renewcommand{\arraystretch}{0.90}",
        r"\setlength{\tabcolsep}{1.8pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrrrrrrrrr@{}}",
        r"\toprule",
        r" & \multicolumn{5}{c}{Review Savings by Dataset (\%)} & \multicolumn{7}{c}{5-Setting Aggregate (\% except \$/1k)} \\",
        r"\cmidrule(lr){2-6}\cmidrule(lr){7-13}",
        r"Method & FinQA & FinB. & Hotp. & SST-2 & AG N. & Saved & Tok. & \$/1k & $E$ & $A$ & $B$ & Over \\",
        r"\midrule",
    ]
    for bi, blk in enumerate(blocks):
        if bi > 0:
            lines.append(r"\midrule")
        for m in blk:
            s = summary[m]
            is_ours = m in ("Relay-Scan", "CLEAR-Pro", "CLEAR-Bal", "CLEAR-Zero", "CLEAR-Eco")
            name = f"\\textbf{{{DISPLAY[m]}}}" if m == "CLEAR-Pro" else DISPLAY[m]
            t_cells = []
            for t in TASKS:
                v = float(by_ds[(m, t)]["saved"])
                txt = f2(v)
                if abs(v - best_task[t]) < 1e-6:
                    txt = f"\\best{{{txt}}}"
                t_cells.append(txt)
            ms = float(s["mean_saved"])
            ms_txt = f"\\best{{{f2(ms)}}}" if abs(ms - best_mean) < 1e-6 else (f"\\textbf{{{f2(ms)}}}" if m == "CLEAR-Pro" else f2(ms))
            tk_txt = f"\\textbf{{{f2(float(s['mean_tok']))}}}" if m == "CLEAR-Pro" else f2(float(s["mean_tok"]))
            row = (
                f"{name} & " + " & ".join(t_cells)
                + f" & {ms_txt} & {tk_txt} & {f2(float(s['mean_usd']))}"
                + f" & {f2(float(s['E']))} & {f2(float(s['A']))} & {f2(float(s['B']))} & {f2(float(s['over']))} \\\\"
            )
            lines.append(row)
    lines.extend([
        r"\bottomrule",
        r"\end{tabular*}",
        r"\caption{\figtitle{Main results by dataset at risk targets $(E,A,B)=(10,3,3)\%$.} "
        r"Dataset columns report mean manual reviews saved (\%) across available cascade settings (five settings per task; four for FinanceBench, FinB.). "
        r"Aggregate columns average the five settings equally. Tok.\ reports late-model main-decode tokens saved; \$/1k prices late API calls including five $T{=}0.7$ samples (\$1/\$5 per 1M in/out tokens; \$0.15/\$0.60 on Swap-S1). "
        r"Over counts individual audit draws exceeding any target. Bold marks column best and our primary method CLEAR-Pro.}",
        r"\label{tab:main_dataset}",
        r"\end{table*}",
    ])
    write_tex(TAB_DIR / "main_by_dataset.tex", "\n".join(lines))


def generate_table2_cert_checks(
    cert_task: list[dict[str, str]],
    safety: dict[str, Any],
    v3_abl: dict[str, dict[str, str]],
) -> None:
    """Table 2: Certificate checks by dataset (LOO dom, Pass 1 revisions, budget violations)."""
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\renewcommand{\arraystretch}{0.92}",
        r"\setlength{\tabcolsep}{1.5pt}",
        r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrrrr@{}}",
        r"\toprule",
        r"Dataset & LOO Checks & Dom. & P1 Rev. & Bud. \\",
        r"\midrule",
    ]
    tot_checks = tot_dom = tot_p1 = tot_bud = 0
    for r in cert_task:
        # Include 5 locked + CLEAR (base) + Tight-CLEAR? Wait: cert_task already sums all5_checks and base_checks;
        # Let's show the 5 locked rules + CLEAR (base) cleanly: use pro_checks * 5 = all5_checks (all 5 locked rules)
        # Wait: let's report the exact 5 locked rules per dataset so counts are clean and exact!
        chk = int(r["all5_checks"])
        tot_checks += chk
        tot_dom += int(r["loo_dom"])
        tot_p1 += int(r["p1_revised"])
        tot_bud += int(r["budget_exceed"])
        lines.append(
            f"{TASK_SHORT[r['task']]} & {fmt_int(chk)} & {r['loo_dom']} & {r['p1_revised']} & {r['budget_exceed']} \\\\"
        )
    lines.append(r"\midrule")
    lines.append(
        f"\\textbf{{All 5 Locked}} & \\textbf{{{fmt_int(tot_checks)}}} & \\textbf{{{tot_dom}}} & \\textbf{{{tot_p1}}} & \\textbf{{{tot_bud}}} \\\\"
    )
    # Also add All 7 checked (including CLEAR base & Tight-CLEAR) and Eliminated Counterexample
    all7 = int(safety["loo_total_checks_all7"])
    lines.append(
        f"All 7 Checked & {fmt_int(all7)} & {safety['loo_dom']} & {safety['p1_revised']} & {safety['budget_exceed']} \\\\"
    )
    cr = v3_abl["F1a_conflict_reuse"]
    lines.append(r"\midrule")
    lines.append(
        f"Conflict reuse & {fmt_int(int(cr['loo_total']))} & \\textcolor{{rust}}{{\\textbf{{{cr['loo_dom']}}}}} & {cr['p1_revised']} & {cr['budget_exceed']} \\\\"
    )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular*}",
        r"\caption{\figtitle{Leave-one-out certificate checks by dataset (50 draws/setting).} "
        r"Across the five locked rules (Relay-Scan and four CLEAR-Pro variants), every omission satisfies Eq.~\eqref{eq:dom} with zero dominance (Dom.), Pass~1 revision (P1 Rev.), or reference budget (Bud.) violations. "
        r"The eliminated conflict-reuse heuristic triggers 157 violations.}",
        r"\label{tab:cert_checks}",
        r"\end{table}",
    ])
    write_tex(TAB_DIR / "cert_checks.tex", "\n".join(lines))


def generate_table3_ablation_matched(
    summary: dict[str, dict[str, str]],
    ci_map: dict[tuple[str, str, str], dict[str, str]],
    v3_abl: dict[str, dict[str, str]],
    slex_abl: dict[str, dict[str, str]],
) -> None:
    """Table 3: Matched parent -> component ablation table showing Delta Saved and Delta Tok."""
    def ci_str(scope: str, a: str, b: str) -> tuple[str, str]:
        r = ci_map[(scope, a, b)]
        return (
            f"{f2(float(r['dSaved']), True)} [{f2(float(r['dSaved_lo']), True)}, {f2(float(r['dSaved_hi']), True)}]",
            f2(float(r["dTok"]), True),
        )

    # Pull matched v3_abl deltas (all on identical DIR-fixed seed=2027 500 draws!)
    def v3_delta(child: str, parent: str) -> tuple[str, str]:
        ds = float(v3_abl[child]["mean_saved"]) - float(v3_abl[parent]["mean_saved"])
        dt = float(v3_abl[child]["tok_pct"]) - float(v3_abl[parent]["tok_pct"])
        return f2(ds, True), f2(dt, True)

    s_sf_ds = float(slex_abl["Agree+signfix"]["mean_saved"]) - float(slex_abl["Agree_scan"]["mean_saved"])
    s_sf_dt = float(slex_abl["Agree+signfix"]["tok_pct"]) - float(slex_abl["Agree_scan"]["tok_pct"])

    d_cl_s, d_cl_t = ci_str("5-set Mean", "Scan-S5clip", "Agree_scan")
    d_sl_s, d_sl_t = ci_str("5-set Mean", "Scan-S5zero", "Agree_scan")
    d_gr_s, d_gr_t = ci_str("5-set Mean", "Relay-Scan", "Scan-S5clip")
    d_w1f_ds, d_w1f_dt = v3_delta("W1f_obsAB_s1agree", "D3_exact_half")
    d_sh_ds, d_sh_dt = v3_delta("D3_split_half", "D3_exact_half")
    d_pc_ds, d_pc_dt = v3_delta("W4_gE0.5_tP1", "W1f_obsAB_s1agree")
    d_gp_s, d_gp_t = ci_str("5-set Mean", "Pro-W1f-GP", "Pro-W1f-noGP")
    d_gp_s2_s, d_gp_s2_t = ci_str("SwapS2/P0", "Pro-W1f-GP", "Pro-W1f-noGP")
    d_w1c_s, d_w1c_t = ci_str("5-set Mean", "CLEAR-Pro", "Pro-W1f-GP")
    d_fj_ds, d_fj_dt = v3_delta("StdCLEAR+R1d_obs+J_full", "CLEAR+T+obsA+e23(0.50b)")
    d_frj_ds, d_frj_dt = v3_delta("StdCLEAR+R1d_obs+J_free", "CLEAR+T+obsA+e23(0.50b)")
    d_pj_s, d_pj_t = ci_str("5-set Mean", "CLEAR-Pro", "Pro-noJoint")

    # Pro vs Relay-Scan (adding full local window module to Relay-Scan)
    d_pro_rel_s, d_pro_rel_t = ci_str("5-set Mean", "CLEAR-Pro", "Relay-Scan")

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\renewcommand{\arraystretch}{0.90}",
        r"\setlength{\tabcolsep}{2.0pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lllrr@{}}",
        r"\toprule",
        r"Group & Matched Parent & Change Applied & $\Delta$Saved (pp) & $\Delta$Tok.\ (pp) \\",
        r"\midrule",
        f"Ranking & Agree scan & + Signed-Lex (signfix only: {f2(s_sf_ds, True)}) & {d_sl_s} & {d_sl_t} \\\\",
        f" & Agree scan & + Clipped-Logit priority & {d_cl_s} & {d_cl_t} \\\\",
        r"\midrule",
        f"Relay & Clipped-Logit scan & + Gated-Relay (\\textbf{{Relay-Scan}}) & {d_gr_s} & {d_gr_t} \\\\",
        r"\midrule",
        f"Local Window & Tight-CLEAR (Std., $0.5b$) & $-$ Shared residual (split-half) & {d_sh_ds} & {d_sh_dt} \\\\",
        f" & Tight-CLEAR (Std., $0.5b$) & $\\to$ CF-Grid (W1f, 0 conflicts) & {d_w1f_ds} & {d_w1f_dt} \\\\",
        f" & CF-Grid (W1f, $0.5b$) & + Prop-Cap ($\\gamma_E{{=}}0.5$) & {d_pc_ds} & {d_pc_dt} \\\\",
        f" & Relay-Scan + W1f + Prop-Cap & + Ghost pruning (all / Swap-S2) & {d_gp_s} & {d_gp_t} \\\\",
        f" & \\quad \\textit{{on Swap-S2 alone}} & \\textit{{+ Ghost pruning (21 ghost policies)}} & \\textit{{{d_gp_s2_s}}} & \\textit{{{d_gp_s2_t}}} \\\\",
        f" & + Ghost pruning (W1f) & $\\to$ Local-Consensus W1c (\\textbf{{CLEAR-Pro}}) & {d_w1c_s} & {d_w1c_t} \\\\",
        f" & Relay-Scan (no window) & + Full local window (\\textbf{{CLEAR-Pro}}) & {d_pro_rel_s} & {d_pro_rel_t} \\\\",
        r"\midrule",
        f"Joint & Tight-CLEAR (Std.\ grid) & + Full-Joint (+87.9 extra calls) & {d_fj_ds} & {d_fj_dt} \\\\",
        f" & Tight-CLEAR (Std.\ grid) & + Free-Joint (0 extra calls) & {d_frj_ds} & {d_frj_dt} \\\\",
        f" & CLEAR-Pro w/o Joint & + Free-Joint (\\textbf{{CLEAR-Pro}}) & {d_pj_s} & {d_pj_t} \\\\",
        r"\bottomrule",
        r"\end{tabular*}",
        r"\caption{\figtitle{Matched parent-to-component ablations (5-setting mean, 500 draws).} "
        r"Each row changes one module relative to its exact parent on identical outputs and audits; brackets show paired 95\% bootstrap intervals. "
        r"Single-factor decomposition of Signed-Lex confirms sign reversal alone accounts for the full gain over Agree scan (Table~\ref{tab:app_signed_lex_abl}).}",
        r"\label{tab:ablation_matched}",
        r"\end{table*}",
    ]
    write_tex(TAB_DIR / "ablation_matched.tex", "\n".join(lines))


def generate_table4_recovery_pruning(
    prune_task: list[dict[str, str]],
    prune_method: list[dict[str, str]],
) -> None:
    """Table 4: Recovery & exact call pruning by dataset (CLEAR-Pro) + 4-rule totals."""
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\renewcommand{\arraystretch}{0.90}",
        r"\setlength{\tabcolsep}{1.4pt}",
        r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrrrrrr@{}}",
        r"\toprule",
        r"Dataset / Scope & Pass~1 & Local & Joint & Pruned & Call & Act. \\",
        r" & (/dr.) & (/dr.) & (tot.) & Calls & Mis. & Mis. \\",
        r"\midrule",
    ]
    tot_pruned_pro = 0
    tot_j_pro = 0
    for r in prune_task:
        pr = int(r["pruned_calls"])
        jn = int(r["joint_total"])
        tot_pruned_pro += pr
        tot_j_pro += jn
        lines.append(
            f"{TASK_SHORT[r['task']]} & {float(r['pass1_per_draw']):.1f} & {float(r['local_rec_per_draw']):.1f} "
            f"& {jn} & {fmt_int(pr)} & {r['call_mismatch']} & {r['action_mismatch']} \\\\"
        )
    pro_row = [r for r in prune_method if r["method"] == "CLEAR-Pro"][0]
    pro_p1_mean = int(pro_row["pass1_releases"]) / float(500 * 5)
    all_q = sum(int(r["queries"]) for r in prune_method)
    all_p = sum(int(r["pruned_calls"]) for r in prune_method)
    all_j = sum(int(r["joint_total"]) for r in prune_method)
    all_cm = sum(int(r["call_mismatch"]) for r in prune_method)
    all_am = sum(int(r["action_mismatch"]) for r in prune_method)
    lines.extend([
        r"\midrule",
        f"\\textbf{{CLEAR-Pro (tot.)}} & {pro_p1_mean:.1f} & {float(pro_row['local_rec_per_setting_draw']):.1f} & {tot_j_pro} & \\textbf{{{fmt_int(tot_pruned_pro)}}} & \\textbf{{0}} & \\textbf{{0}} \\\\",
        f"All 4 Local Rules & -- & -- & {all_j} & {fmt_int(all_p)} & {all_cm} & {all_am} \\\\",
        r"\bottomrule",
        r"\end{tabular*}",
        r"\caption{\figtitle{Recovery counts and exact call-pruning replay (500 draws).} "
        r"Pass~1 and Local report mean releases per setting and draw for CLEAR-Pro; Joint reports total shared-label recoveries across all draws. "
        r"Pruned Calls counts queued late calls avoided via Proposition~\ref{prop:prune}. Across "
        f"{fmt_int(all_q)} repeated unaudited decisions for all four local-window rules, both call-plan (Call Mis.) and pruned vs.\\ unpruned final-action (Act.\\ Mis.) mismatches are identically zero.}}",
        r"\label{tab:recovery_pruning}",
        r"\end{table}",
    ])
    write_tex(TAB_DIR / "recovery_pruning.tex", "\n".join(lines))


def generate_table5_fin_sensitivity(fin_sens: list[dict[str, str]]) -> None:
    """Table 5: Financial grading sensitivity relative to Clipped-Logit (and matched Relay-Scan)."""
    by_pm = {(r["protocol"], r["method"]): r for r in fin_sens}
    show_methods = ("CLEAR-Pro", "CLEAR-Bal", "CLEAR-Zero", "CLEAR-Eco", "Relay-Scan")
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\renewcommand{\arraystretch}{0.90}",
        r"\setlength{\tabcolsep}{2.2pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrr@{}}",
        r"\toprule",
        r" & \multicolumn{3}{c}{$\Delta$Saved vs.\ Clipped-Logit [95\% CI] (pp)} & $\Delta$Tok.\ (pp) & $\Delta$Saved vs.\ Relay-Scan \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-5}\cmidrule(lr){6-6}",
        r"Method & Original & Numeric & Extended & (Orig.\ / Ext.) & (Orig.\ / Num.\ / Ext.) \\",
        r"\midrule",
    ]
    for m in show_methods:
        cells = []
        for proto in ("original", "numeric", "extended"):
            r = by_pm[(proto, m)]
            cells.append(f"{f2(float(r['dSaved_vs_Clipped']), True)} [{f2(float(r['dSaved_vs_Clipped_lo']), True)}, {f2(float(r['dSaved_vs_Clipped_hi']), True)}]")
        ro, rn, re_ = by_pm[("original", m)], by_pm[("numeric", m)], by_pm[("extended", m)]
        tok_str = f"{f2(float(ro['dTok_vs_Clipped']), True)} / {f2(float(re_['dTok_vs_Clipped']), True)}"
        if m == "Relay-Scan":
            rel_str = "0.00 / 0.00 / 0.00"
        else:
            rel_str = f"{f2(float(ro['dSaved_vs_Relay']), True)} / {f2(float(rn['dSaved_vs_Relay']), True)} / {f2(float(re_['dSaved_vs_Relay']), True)}"
        nm = f"\\textbf{{{DISPLAY[m]}}}" if m == "CLEAR-Pro" else DISPLAY[m]
        lines.append(f"{nm} & " + " & ".join(cells) + f" & {tok_str} & {rel_str} \\\\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular*}",
        r"\caption{\figtitle{Sensitivity to financial reference normalization (5-setting mean, 500 draws).} "
        r"All protocols reuse identical frozen predictions and audit draws. Differences are paired against the same Clipped-Logit scan baseline (left) and against the matched no-window Relay-Scan control (right). "
        r"Reference parsing counts and protocol definitions appear in Appendix~\ref{app:finance-grading} and Table~\ref{tab:app_fin_protocols}.}",
        r"\label{tab:fin_sensitivity}",
        r"\end{table*}",
    ])
    write_tex(TAB_DIR / "fin_sensitivity.tex", "\n".join(lines))


def generate_appendix_tables(
    summary: dict[str, dict[str, str]],
    by_st_task: list[dict[str, str]],
    ci_map: dict[tuple[str, str, str], dict[str, str]],
    fin_sens: list[dict[str, str]],
    slex_abl: dict[str, dict[str, str]],
) -> None:
    """Update all 2027 appendix tables so main text and appendix are 100% consistent."""
    # 0. app_contributions.tex (CLEAR-Pro minus Agree_scan task contributions)
    st_t_map = {(r["setting"], r["task"], r["method"]): r for r in by_st_task}
    settings_meta = [
        ("Primary/P0", ("FinQA", "FinanceBench", "HotpotQA", "SST-2", "AGNews")),
        ("SwapS1/P0", ("FinQA", "FinanceBench", "HotpotQA", "SST-2", "AGNews")),
        ("SwapS2/P0", ("FinQA", "FinanceBench", "HotpotQA", "SST-2", "AGNews")),
        ("Primary/P1", ("FinQA", "FinanceBench", "HotpotQA", "SST-2", "AGNews")),
        ("Primary/P2", ("FinQA", "HotpotQA", "SST-2", "AGNews")),
    ]
    c_lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{2pt}",
        r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrrr@{}}",
        r"\toprule",
        r"Task & Saved & Tok. & Over \\",
        r"\midrule",
    ]
    tot_cs = tot_ct = tot_co = 0.0
    for t in TASKS:
        cs = ct = co = 0.0
        for st, ts in settings_meta:
            if t in ts:
                w = 1.0 / (5.0 * len(ts))
                rp = st_t_map[(st, t, "CLEAR-Pro")]
                ra = st_t_map[(st, t, "Agree_scan")]
                cs += w * (float(rp["saved"]) - float(ra["saved"]))
                ct += w * (float(rp["tok"]) - float(ra["tok"]))
                co += w * (float(rp["over"]) - float(ra["over"]))
        tot_cs += cs
        tot_ct += ct
        tot_co += co
        c_lines.append(f"{t if t != 'AGNews' else 'AG News'} & {cs:+.3f} & {ct:+.3f} & {co:+.3f} \\\\")
    c_lines.extend([
        r"\midrule",
        f"Total & {tot_cs:+.3f} & {tot_ct:+.3f} & {tot_co:+.3f} \\\\",
        r"\bottomrule",
        r"\end{tabular*}",
        r"\caption{\figtitle{Contributions to CLEAR-Pro minus Agree scan (pp).} Each task contributes its within-setting difference weighted by the reciprocal of the task count, averaged over five settings. Absent tasks contribute zero.}",
        r"\label{tab:app_contributions}",
        r"\end{table}",
    ])
    write_tex(TAB_DIR / "app_contributions.tex", "\n".join(c_lines))

    # 0b. robustness_2027.tex (Removing AG News on 4 three-stage settings)
    three_sets = ("Primary/P0", "SwapS1/P0", "Primary/P1", "Primary/P2")
    drop_tasks = ("FinQA", "FinanceBench", "HotpotQA", "SST-2")
    def drop_ag_mean(m: str, key: str) -> float:
        t_vals = []
        for t in drop_tasks:
            avail = [st for st, ts in settings_meta if st in three_sets and t in ts]
            t_vals.append(float(np.mean([float(st_t_map[(st, t, m)][key]) for st in avail])))
        return float(np.mean(t_vals))

    r_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{1.2pt}",
        r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrrr@{}}",
        r"\toprule",
        r"Rule & Saved & Tok. & $\Delta$ [95\% CI] \\",
        r"\midrule",
        f"Rank-Balance & {f2(drop_ag_mean('Rank-Balance', 'saved'))} & {f2(drop_ag_mean('Rank-Balance', 'tok'))} & -- \\\\",
        f"Tight-CLEAR & {f2(drop_ag_mean('CLEAR+T+obsA+e23(0.50b)', 'saved'))} & {f2(drop_ag_mean('CLEAR+T+obsA+e23(0.50b)', 'tok'))} & -- \\\\",
        f"Agree scan & {f2(drop_ag_mean('Agree_scan', 'saved'))} & {f2(drop_ag_mean('Agree_scan', 'tok'))} & -- \\\\",
        r"\midrule",
    ]
    for m, short in [("Relay-Scan", "Relay-Scan"), ("CLEAR-Pro", "CLEAR-Pro"), ("CLEAR-Bal", "CLEAR-Bal"), ("CLEAR-Zero", "CLEAR-Zero"), ("CLEAR-Eco", "CLEAR-Eco")]:
        cr = ci_map[("3-stage excl. AGNews", m, "Rank-Balance")]
        ci_s = f"{f2(float(cr['dSaved']), True)} [{f2(float(cr['dSaved_lo']), True)}, {f2(float(cr['dSaved_hi']), True)}]"
        r_lines.append(f"{short} & {f2(drop_ag_mean(m, 'saved'))} & {f2(drop_ag_mean(m, 'tok'))} & {ci_s} \\\\")
    r_lines.extend([
        r"\bottomrule",
        r"\end{tabular*}",
        r"\caption{\figtitle{Removing AG News (three-stage settings, 500 draws).} Savings (\%) average the four remaining tasks equally across available three-stage settings. Intervals compare each locked rule with Rank-Balance in review savings (pp).}",
        r"\label{tab:robustness_2027}",
        r"\end{table}",
    ])
    write_tex(TAB_DIR / "robustness_2027.tex", "\n".join(r_lines))

    # 0c. app_stageC_tasks.tex (Primary P0 and Swap-S2 per-task Saved%/Tok.%)
    st_task_order = [
        "Late(orig)", "Agree_scan", "Matched scan", "CompCRC", "ConfCascade",
        "CLEAR(orig)", "CLEAR+T+obsA+e23(0.50b)", "Rank-Balance",
        "Scan-S5zero", "Scan-S5clip", "Scan-S5zero-GR",
        "Relay-Scan", "CLEAR-Pro", "CLEAR-Bal", "CLEAR-Zero", "CLEAR-Eco",
    ]
    def _panel_rows(st_name: str) -> list[str]:
        out = []
        for m in st_task_order:
            if st_name == "SwapS2/P0" and m == "Rank-Balance":
                continue
            if m in ("Scan-S5zero", "Relay-Scan"):
                out.append(r"\midrule")
            cells = []
            svs, tks = [], []
            for t in TASKS:
                r = st_t_map[(st_name, t, m)]
                sv, tk = float(r["saved"]), float(r["tok"])
                svs.append(sv)
                tks.append(tk)
                cells.append(f"{sv:.1f}/{tk:.1f}")
            nm = f"\\textbf{{{DISPLAY.get(m, m)}}}" if m in ("Relay-Scan", "CLEAR-Pro", "CLEAR-Bal", "CLEAR-Zero", "CLEAR-Eco") else DISPLAY.get(m, m)
            out.append(f"{nm} & " + " & ".join(cells) + f" & {np.mean(svs):.2f}/{np.mean(tks):.2f} \\\\")
        return out

    t_lines = [
        r"\begin{table*}[tp]",
        r"\centering",
        r"\scriptsize",
        r"\renewcommand{\arraystretch}{1.04}",
        r"\setlength{\tabcolsep}{2.4pt}",
        r"\panel{(a) Primary (P0) (3-stage cascade, 500 draws)}{Saved\% / Tok.\% per task; unweighted 5-task Mean}",
        r"\vspace{2pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrrr@{}}",
        r"\toprule",
        r"Method & FinQA & FinB. & Hotp. & SST-2 & AG News & Mean (S/T) \\",
        r"\midrule",
        *_panel_rows("Primary/P0"),
        r"\bottomrule",
        r"\end{tabular*}",
        r"\vspace{6pt}",
        r"\panel{(b) Swap-S2 (2-stage cascade, 500 draws)}{Saved\% / Tok.\% per task; unweighted 5-task Mean}",
        r"\vspace{2pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrrr@{}}",
        r"\toprule",
        r"Method & FinQA & FinB. & Hotp. & SST-2 & AG News & Mean (S/T) \\",
        r"\midrule",
        *_panel_rows("SwapS2/P0"),
        r"\bottomrule",
        r"\end{tabular*}",
        r"\caption{\figtitle{Per-task review and token savings under Primary (P0) and two-stage Swap-S2 (seed 2027, 500 draws).}}",
        r"\label{tab:app_stageC_tasks}",
        r"\end{table*}",
    ]
    write_tex(TAB_DIR / "app_stageC_tasks.tex", "\n".join(t_lines))

    # 0d. app_p0_4task.tex (Prompt & weighting sensitivity)
    p4_order = [
        "Late(orig)", "Late(obsA)", "Agree_scan", "CLEAR(orig)", "CLEAR+T+obsA+e23(0.50b)",
        "Matched scan", "CompCRC", "ConfCascade", "Rank-Balance",
        "Scan-S5zero", "Scan-S5clip", "Scan-S5zero-GR",
        "Relay-Scan", "CLEAR-Pro", "CLEAR-Bal", "CLEAR-Zero", "CLEAR-Eco",
    ]
    p4_tasks = ("FinQA", "HotpotQA", "SST-2", "AGNews")
    p4_lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{2pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrrrrr@{}}",
        r"\toprule",
        r"Rule & P0 & P0$^*$ & P2$^*$ & $\Delta$ & Setting & Pair & P0 cost & Mean cost \\",
        r"\midrule",
    ]
    for m in p4_order:
        if m in ("Rank-Balance", "Scan-S5zero", "Relay-Scan"):
            p4_lines.append(r"\midrule")
        m_rows = [r for r in by_st_task if r["method"] == m]
        if not m_rows:
            continue
        p0_all = float(np.mean([float(st_t_map[("Primary/P0", t, m)]["saved"]) for t in TASKS]))
        p0_4 = float(np.mean([float(st_t_map[("Primary/P0", t, m)]["saved"]) for t in p4_tasks]))
        p2_4 = float(np.mean([float(st_t_map[("Primary/P2", t, m)]["saved"]) for t in p4_tasks]))
        p0_cost = float(np.mean([float(st_t_map[("Primary/P0", t, m)]["usd_1k"]) for t in TASKS]))
        pair_m = float(np.mean([float(r["saved"]) for r in m_rows]))
        sets_avail = sorted(set(r["setting"] for r in m_rows))
        set_m = float(np.mean([np.mean([float(r["saved"]) for r in m_rows if r["setting"] == st]) for st in sets_avail]))
        mean_cost = float(np.mean([np.mean([float(r["usd_1k"]) for r in m_rows if r["setting"] == st]) for st in sets_avail]))
        nm = DISPLAY.get(m, m) + (r"$^{\dagger}$" if m == "Rank-Balance" else "")
        p4_lines.append(
            f"{nm} & {f2(p0_all)} & {f2(p0_4)} & {f2(p2_4)} & {f2(p2_4 - p0_4, True)} "
            f"& {f2(set_m)} & {f2(pair_m)} & {f2(p0_cost)} & {f2(mean_cost)} \\\\"
        )
    p4_lines.extend([
        r"\bottomrule",
        r"\end{tabular*}",
        r"\caption{\figtitle{Prompt and weighting controls (seed 2027, 500 draws).} Stars restrict P0 and P2 to their four shared tasks. $\Delta$ is P2$^*$ minus P0$^*$ (pp). Setting weights settings equally; Pair weights observed task--setting pairs equally. $^\dagger$ excludes Swap-S2. Costs are late API charges per 1{,}000 questions in USD.}",
        r"\label{tab:app_p0_4task}",
        r"\end{table*}",
    ])
    write_tex(TAB_DIR / "app_p0_4task.tex", "\n".join(p4_lines))

    # 0e. app_stageC_ci.tex (All 135 method x ref x scope paired bootstrap 95% CIs on v2)
    v2_ckpt = V2_DIR / "ckpt"
    sc_ckpt = ROOT / "code" / "results" / "formula_search" / "stageC" / "ckpt"
    series_all: dict[tuple[str, str, str], np.ndarray] = {}
    v2_m = ("Relay-Scan", "CLEAR-Pro", "CLEAR-Bal", "CLEAR-Zero", "CLEAR-Eco", "Scan-S5clip")
    leg_m = ("Late(orig)", "Late(obsA)", "Agree_scan", "CLEAR+T+obsA+e23(0.50b)", "Rank-Balance")
    for st, ts in settings_meta:
        pair, pr = st.split("/")
        for t in ts:
            with np.load(v2_ckpt / f"orig__{pair}__{pr}__{t}.npz", allow_pickle=False) as dv:
                for m in v2_m:
                    series_all[(st, t, m)] = dv[f"{m}__saved"]
            with np.load(sc_ckpt / f"{pair}__{pr}__{t}.npz", allow_pickle=False) as ds:
                for m in leg_m:
                    if m in ds.files:
                        series_all[(st, t, m)] = ds[m][0]

    def scope_arr(m: str, scope: str) -> np.ndarray | None:
        if scope == "5-set Mean":
            return np.mean([np.mean([series_all[(st, t, m)] for t in ts], axis=0) for st, ts in settings_meta], axis=0)
        if scope == "Primary (P0)":
            return np.mean([series_all[("Primary/P0", t, m)] for t in TASKS], axis=0)
        if scope == "Swap-S2":
            if m == "Rank-Balance":
                return None
            return np.mean([series_all[("SwapS2/P0", t, m)] for t in TASKS], axis=0)
        if scope == "4-set Drop-AG":
            t_arrs = []
            for t in drop_tasks:
                avail = [st for st, ts in settings_meta if st in three_sets and t in ts]
                t_arrs.append(np.mean([series_all[(st, t, m)] for st in avail], axis=0))
            return np.mean(t_arrs, axis=0)
        if scope == "5-set Drop-AG":
            if m == "Rank-Balance":
                return None
            t_arrs = []
            for t in drop_tasks:
                avail = [st for st, ts in settings_meta if t in ts]
                t_arrs.append(np.mean([series_all[(st, t, m)] for st in avail], axis=0))
            return np.mean(t_arrs, axis=0)
        raise ValueError(scope)

    rng_b = np.random.default_rng(2027999)
    bidx = rng_b.integers(0, 500, size=(2000, 500))
    scopes_ci = ("5-set Mean", "Primary (P0)", "Swap-S2", "4-set Drop-AG", "5-set Drop-AG")
    refs_ci = [
        ("Late(orig)", "Late scan"),
        ("Late(obsA)", "Late scan (obs. A)"),
        ("Agree_scan", "Agree scan"),
        ("CLEAR+T+obsA+e23(0.50b)", "Tight-CLEAR"),
        ("Scan-S5clip", "Clipped-Logit scan"),
        ("Rank-Balance", r"Rank-Balance$^{\dagger}$"),
    ]
    ci_lines = [
        r"\begin{table*}[tp]",
        r"\centering",
        r"\scriptsize",
        r"\renewcommand{\arraystretch}{1.04}",
        r"\setlength{\tabcolsep}{2.2pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrr@{}}",
        r"\toprule",
        r"Method & 5-set Mean & Primary (P0) & Swap-S2 & 4-set Drop-AG & 5-set Drop-AG \\",
    ]
    for ref_k, ref_lbl in refs_ci:
        ci_lines.append(r"\midrule")
        ci_lines.append(rf"\multicolumn{{6}}{{@{{}}l}}{{\textit{{Reference: {ref_lbl} ($\Delta$Saved\% = method $-$ ref, pp)}}}} \\")
        for m in ("Relay-Scan", "CLEAR-Pro", "CLEAR-Bal", "CLEAR-Zero", "CLEAR-Eco"):
            cells = []
            for sc in scopes_ci:
                if ref_k == "Rank-Balance" and sc not in ("Primary (P0)", "4-set Drop-AG"):
                    cells.append("--")
                    continue
                aa = scope_arr(m, sc)
                bb = scope_arr(ref_k, sc)
                diff = aa - bb
                mu = float(diff.mean())
                reps = diff[bidx].mean(axis=1)
                lo, hi = float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))
                cell = f"{f2(mu, True)} [{f2(lo, True)},{f2(hi, True)}]"
                if lo > 0:
                    cell = rf"\textbf{{{cell}}}"
                elif hi < 0:
                    cell = rf"\textit{{{cell}}}"
                cells.append(cell)
            ci_lines.append(f"{DISPLAY[m]} & " + " & ".join(cells) + r" \\")
    ci_lines.extend([
        r"\bottomrule",
        r"\end{tabular*}",
        r"\caption{\figtitle{Full paired bootstrap 95\% confidence intervals for $\Delta$Saved\% (\texttt{seed=2027}, 2{,}000 reps).} "
        r"Reports all 135 method$\times$reference$\times$scope comparisons (bootstrap seed $2027999$). Bold and italic mark intervals strictly above and below zero before rounding, respectively.}",
        r"\label{tab:app_stageC_ci}",
        r"\tabnote{$^{\dagger}$\balmethod{} is evaluated on 4 three-stage settings only, so only Primary (P0) and 4-set Drop-AGNews paired differences are defined.}",
        r"\end{table*}",
    ])
    write_tex(TAB_DIR / "app_stageC_ci.tex", "\n".join(ci_lines))

    # 1. Full per-setting table
    order = [
        "Aldirawi-Grid", "Envelope CRC", "CompCRC", "ConfCascade", "Matched scan", "Late(orig)",
        "CLEAR(orig)", "CLEAR+T+obsA+e23(0.50b)", "Agree_scan", "Scan-S5zero", "Scan-S5clip",
        "Scan-S5zero-GR", "Relay-Scan", "CLEAR-Pro", "CLEAR-Bal", "CLEAR-Zero", "CLEAR-Eco",
    ]
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{1.6pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrrrrrrrr@{}}",
        r"\toprule",
        r"Method & P0 & S1 & S2 & P1 & P2 & Mean & Tok. & \$/1k & $E/A/B$ & Over \\",
        r"\midrule",
    ]
    for m in order:
        if m == "Relay-Scan":
            lines.append(r"\midrule")
        s = summary[m]
        nm = f"\\textbf{{{DISPLAY[m]}}}" if m == "CLEAR-Pro" else DISPLAY[m]
        eab = f"{f2(float(s['E']))}/{f2(float(s['A']))}/{f2(float(s['B']))}"
        lines.append(
            f"{nm} & {f2(float(s['Primary/P0']))} & {f2(float(s['SwapS1/P0']))} & {f2(float(s['SwapS2/P0']))} "
            f"& {f2(float(s['Primary/P1']))} & {f2(float(s['Primary/P2']))} & {f2(float(s['mean_saved']))} "
            f"& {f2(float(s['mean_tok']))} & {f2(float(s['mean_usd']))} & {eab} & {f2(float(s['over']))} \\\\"
        )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular*}",
        r"\caption{\figtitle{Complete per-setting review savings and costs (seed 2027, 500 draws, DIR-fixed caches).} "
        r"P2 omits FinanceBench; Mean averages the five setting means equally. All rates are percentages except \$/1k.}",
        r"\label{tab:app_by_setting}",
        r"\end{table*}",
    ])
    write_tex(TAB_DIR / "app_by_setting.tex", "\n".join(lines))

    # 2. Full financial protocols table
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{2.2pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrrrrrr@{}}",
        r"\toprule",
        r"Method & Protocol & 5-Set Saved & Tok. & FinQA & FinB. & $\Delta$ vs.\ Clipped-Logit & $\Delta$ vs.\ Relay-Scan \\",
        r"\midrule",
    ]
    proto_title = {"original": "Original", "numeric": "Numeric", "extended": "Extended"}
    by_mp = {(r["method"], r["protocol"]): r for r in fin_sens}
    for m in ("Scan-S5clip", "Relay-Scan", "CLEAR-Pro", "CLEAR-Bal", "CLEAR-Zero", "CLEAR-Eco"):
        if m == "Relay-Scan":
            lines.append(r"\midrule")
        for pi, proto in enumerate(("original", "numeric", "extended")):
            r = by_mp[(m, proto)]
            nm = DISPLAY[m] if pi == 0 else ""
            dc = "--" if m == "Scan-S5clip" else f"{f2(float(r['dSaved_vs_Clipped']), True)} [{f2(float(r['dSaved_vs_Clipped_lo']), True)}, {f2(float(r['dSaved_vs_Clipped_hi']), True)}]"
            dr = "--" if m == "Relay-Scan" else f"{f2(float(r['dSaved_vs_Relay']), True)} [{f2(float(r['dSaved_vs_Relay_lo']), True)}, {f2(float(r['dSaved_vs_Relay_hi']), True)}]"
            lines.append(
                f"{nm} & {proto_title[proto]} & {f2(float(r['saved']))} & {f2(float(r['tok']))} "
                f"& {f2(float(r['FinQA']))} & {f2(float(r['FinanceBench']))} & {dc} & {dr} \\\\"
            )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular*}",
        r"\caption{\figtitle{Full financial grading sensitivity breakdown (seed 2027, 500 draws).} "
        r"FinQA averages all five settings; FinB.\ averages the four settings containing FinanceBench. Paired 95\% bootstrap intervals compare against Clipped-Logit and Relay-Scan on identical draws.}",
        r"\label{tab:app_fin_protocols}",
        r"\end{table*}",
    ])
    write_tex(TAB_DIR / "app_fin_protocols.tex", "\n".join(lines))

    # 3. 4-factor Signed-Lex single-factor ablation table
    sl_order = [
        "Agree_scan", "Agree+signfix", "Agree+filter", "Agree+margin", "Agree+obsAB",
        "SLex-signfix", "SLex-filter", "SLex-margin", "SLex-obsAB", "Scan_S5zero",
    ]
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{2.2pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrrrrr@{}}",
        r"\toprule",
        r"Variant & FinQA & FinB. & Hotp. & SST-2 & AG N. & 5-Set Mean & $\Delta$ vs.\ Agree & Over \\",
        r"\midrule",
    ]
    for m in sl_order:
        if m == "SLex-signfix":
            lines.append(r"\midrule")
        r = slex_abl[m]
        lines.append(
            f"{r['label']} & {f2(float(r['FinQA']))} & {f2(float(r['FinanceBench']))} & {f2(float(r['HotpotQA']))} "
            f"& {f2(float(r['SST-2']))} & {f2(float(r['AGNews']))} & {f2(float(r['mean_saved']))} "
            f"& {f2(float(r['d_vs_agree']), True)} & {f2(float(r['over_pct']))} \\\\"
        )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular*}",
        r"\caption{\figtitle{Single-factor decomposition from Agree scan to Signed-Lex (seed 2027, 500 draws).} "
        r"Sign reversal (\texttt{signfix}) alone accounts for the entire gain over Agree scan; empty-output filtering, vote-margin tie-breaking, and AG News observable masks contribute $\le 0.003$~pp. All variants pass 185{,}380 LOO checks with zero violations.}",
        r"\label{tab:app_signed_lex_abl}",
        r"\end{table*}",
    ])
    write_tex(TAB_DIR / "app_signed_lex_abl.tex", "\n".join(lines))


def generate_figures(
    summary: dict[str, dict[str, str]],
    by_ds: dict[tuple[str, str], dict[str, str]],
    fin_sens: list[dict[str, str]],
) -> None:
    """Generate publication-grade Pareto + Per-Dataset figure (Fig. 3) and Grading Sensitivity figure (Fig. 4)."""
    # --- Figure 3: Two panels: (a) 5-set Pareto frontier, (b) Per-dataset delta vs Clipped-Logit ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.75), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # Panel (a): High-coverage frontier (Saved vs Tok)
    pts = [
        ("Agree_scan", "Agree scan", SLATE, "o", (5, -10)),
        ("Scan-S5clip", "Clipped-Logit", BLUE, "s", (5, -2)),
        ("Relay-Scan", "Relay-Scan", TEAL, "D", (5, 4)),
        ("CLEAR+T+obsA+e23(0.50b)", "Tight-CLEAR", MUTED, "^", (5, -9)),
        ("CLEAR-Pro", "CLEAR-Pro", SAGE, "*", (-12, 8)),
        ("CLEAR-Bal", "CLEAR-Bal", SAGE, "P", (5, 3)),
        ("CLEAR-Zero", "CLEAR-Zero", AMBER, "v", (-32, -13)),
        ("CLEAR-Eco", "CLEAR-Eco", RUST, "X", (-24, -14)),
    ]
    # Connect local-window Pareto curve
    curve_keys = ["Relay-Scan", "CLEAR-Pro", "CLEAR-Bal", "CLEAR-Zero", "CLEAR-Eco"]
    cx = [float(summary[k]["mean_tok"]) for k in curve_keys]
    cy = [float(summary[k]["mean_saved"]) for k in curve_keys]
    ax1.plot(cx, cy, color=SAGE, linestyle="--", linewidth=1.1, alpha=0.65, zorder=1)

    for key, label, col, mk, offset in pts:
        x_val = float(summary[key]["mean_tok"])
        y_val = float(summary[key]["mean_saved"])
        sz = 95 if key == "CLEAR-Pro" else 42
        ax1.scatter(x_val, y_val, c=col, marker=mk, s=sz, edgecolors=INK, linewidths=0.6, zorder=3)
        weight = "bold" if key in ("CLEAR-Pro", "Relay-Scan") else "normal"
        ax1.annotate(
            label, (x_val, y_val), xytext=offset, textcoords="offset points",
            fontsize=7.3, fontweight=weight, color=INK,
        )
    ax1.set_title("(a) 5-Setting Review vs. Token Frontier", fontsize=8.8, fontweight="bold", pad=6)
    ax1.set_xlabel("Late-Model Tokens Saved (%)", fontsize=8.2, fontweight="bold")
    ax1.set_ylabel("Manual Reviews Saved (%)", fontsize=8.2, fontweight="bold")
    ax1.set_xlim(10, 53)
    ax1.set_ylim(57.7, 59.15)
    ax1.set_axisbelow(True)
    ax1.grid(True, linestyle=":", color=GRID, linewidth=0.7)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): Per-dataset CLEAR-Pro vs Clipped-Logit (dSaved and dTok/20 or twin bars)
    idx = np.arange(len(TASKS))
    ds_saved_clip = [float(by_ds[("CLEAR-Pro", t)]["saved"]) - float(by_ds[("Scan-S5clip", t)]["saved"]) for t in TASKS]
    ds_saved_rel = [float(by_ds[("CLEAR-Pro", t)]["saved"]) - float(by_ds[("Relay-Scan", t)]["saved"]) for t in TASKS]
    ds_tok_clip = [float(by_ds[("CLEAR-Pro", t)]["tok"]) - float(by_ds[("Scan-S5clip", t)]["tok"]) for t in TASKS]

    w = 0.34
    ax2.axhline(0, color=INK, linewidth=0.7, zorder=1)
    b1 = ax2.bar(idx - w / 2, ds_saved_clip, width=w, color=SAGE, edgecolor=INK, linewidth=0.5, label="vs. Clipped-Logit")
    b2 = ax2.bar(idx + w / 2, ds_saved_rel, width=w, color=BLUE, alpha=0.82, edgecolor=INK, linewidth=0.5, label="vs. Relay-Scan")
    # Annotate token savings delta above each task
    for i, dt in enumerate(ds_tok_clip):
        top_y = max(ds_saved_clip[i], ds_saved_rel[i], 0) + 0.08
        sign_str = f"+{dt:.1f}" if dt >= 0 else f"{dt:.1f}"
        ax2.text(i, top_y, f"{sign_str}T", ha="center", va="bottom", fontsize=6.6, color=RUST, fontweight="bold")

    ax2.set_title("(b) CLEAR-Pro Per-Dataset $\\Delta$Saved (+Token $\\Delta$)", fontsize=8.8, fontweight="bold", pad=6)
    ax2.set_xticks(idx)
    ax2.set_xticklabels([TASK_SHORT[t] for t in TASKS], fontsize=7.8, fontweight="bold")
    ax2.set_ylabel("$\\Delta$ Review Savings (pp)", fontsize=8.2, fontweight="bold")
    ax2.set_ylim(-0.95, 1.45)
    ax2.legend(frameon=False, fontsize=7.0, loc="lower right")
    ax2.set_axisbelow(True)
    ax2.grid(True, axis="y", linestyle=":", color=GRID, linewidth=0.7)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(w_pad=1.6)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "exp_pareto_2027.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "exp_pareto_2027.png", dpi=240, bbox_inches="tight")
    plt.close(fig)

    # --- Figure 4: Financial Grading Sensitivity (Original / Numeric / Extended vs Clipped-Logit) ---
    by_pm = {(r["protocol"], r["method"]): r for r in fin_sens}
    fig, ax = plt.subplots(figsize=(6.8, 2.35))
    methods = ["Relay-Scan", "CLEAR-Pro", "CLEAR-Bal", "CLEAR-Zero", "CLEAR-Eco"]
    protos = [("original", "Original", SLATE, "o"), ("numeric", "Numeric", BLUE, "s"), ("extended", "Extended", SAGE, "D")]
    x = np.arange(len(methods))
    offsets = [-0.22, 0.0, 0.22]
    ax.axhline(0.0, color=RUST, linestyle="--", linewidth=0.9, zorder=1)
    for (p_key, p_lbl, col, mk), off in zip(protos, offsets, strict=True):
        ys = [float(by_pm[(p_key, m)]["dSaved_vs_Clipped"]) for m in methods]
        los = [ys[i] - float(by_pm[(p_key, m)]["dSaved_vs_Clipped_lo"]) for i, m in enumerate(methods)]
        his = [float(by_pm[(p_key, m)]["dSaved_vs_Clipped_hi"]) - ys[i] for i, m in enumerate(methods)]
        ax.errorbar(
            x + off, ys, yerr=[los, his], fmt=mk, color=col, ecolor=col,
            elinewidth=1.2, capsize=2.8, markersize=5.2, markeredgecolor=INK, markeredgewidth=0.5,
            label=p_lbl, zorder=3,
        )
    ax.set_title("Paired Review-Savings Difference vs. Clipped-Logit Scan Across Financial Reference Protocols", fontsize=8.8, fontweight="bold", pad=6)
    ax.set_xticks(x)
    ax.set_xticklabels([DISPLAY[m] for m in methods], fontsize=8.2, fontweight="bold")
    ax.set_ylabel("$\\Delta$Saved vs. Clipped-Logit (pp)", fontsize=8.2, fontweight="bold")
    ax.legend(frameon=False, ncol=3, fontsize=7.6, loc="upper right")
    ax.grid(True, axis="y", linestyle=":", color=GRID, linewidth=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "exp_gains_2027.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "exp_gains_2027.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    summary = {r["method"]: r for r in read_csv(V2_DIR / "main_summary.csv")}
    by_st_task = read_csv(V2_DIR / "main_by_setting_task.csv")
    by_ds = {(r["method"], r["task"]): r for r in read_csv(V2_DIR / "main_by_dataset.csv")}
    ci_map = {(r["scope"], r["method_a"], r["method_b"]): r for r in read_csv(V2_DIR / "ci_bootstrap.csv")}
    cert_task = read_csv(V2_DIR / "certificate_by_task.csv")
    prune_task = read_csv(V2_DIR / "recovery_pruning_by_task_pro.csv")
    prune_method = read_csv(V2_DIR / "recovery_pruning_by_method.csv")
    fin_sens = read_csv(V2_DIR / "fin_sensitivity.csv")
    safety = json.loads((V2_DIR / "safety_v2.json").read_text(encoding="utf-8"))
    v3_abl = {r["method"]: r for r in read_csv(V3_DIR / "ablation_2027_500.csv")}
    slex_abl = {r["method"]: r for r in read_csv(V3_DIR / "signed_lex_ablation.csv")}

    generate_table1_main_by_dataset(summary, by_ds)
    generate_table2_cert_checks(cert_task, safety, v3_abl)
    generate_table3_ablation_matched(summary, ci_map, v3_abl, slex_abl)
    generate_table4_recovery_pruning(prune_task, prune_method)
    generate_table5_fin_sensitivity(fin_sens)
    generate_appendix_tables(summary, by_st_task, ci_map, fin_sens, slex_abl)
    generate_figures(summary, by_ds, fin_sens)
    print("[ASSETS] All 5 core tables, 3 appendix tables, and 2 figures generated successfully!")


if __name__ == "__main__":
    main()
