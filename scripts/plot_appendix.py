"""Supplementary plots from the official replay and separate control experiments."""
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from src.replay import PAPER

EXTRA = PAPER.parents[1] / 'artifacts/supplement'
FIG_OUT = PAPER / 'rendered/figures/appendix'

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.edgecolor": "#1A1A1A",
    "axes.linewidth": 0.65,
    "axes.facecolor": "#FFFFFF",
    "figure.facecolor": "#FFFFFF",
    "grid.color": "#E5E8EC",
    "grid.linewidth": 0.45,
    "xtick.color": "#1A1A1A",
    "ytick.color": "#1A1A1A",
    "xtick.major.width": 0.55,
    "ytick.major.width": 0.55,
    "xtick.major.size": 2.6,
    "ytick.major.size": 2.6,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "axes.labelsize": 6.9,
    "axes.titlesize": 7.2,
    "axes.titleweight": "bold",
    "axes.labelweight": "bold",
    "legend.fontsize": 6.2,
    "legend.frameon": False,
})

C_INK = "#1A1A1A"
C_MUTED = "#555B61"
C_CLEAR = "#7F8F9F"
C_CLEAR_E = "#4A5866"
C_BAL = "#3274A1"
C_BAL_E = "#1E4B6B"
C_PRO = "#D9712A"
C_PRO_E = "#994610"
C_BT = "#8D99A6"
C_BTHI = "#00796B"
C_BTHI_E = "#004D40"
C_CRC = "#6C5B7B"
C_ABST = "#9E3B2E"
C_RED = "#B23A3A"
C_LTT = "#B0BEC5"
C_EMP = "#B58900"


def save_pdf(fig, stem: str):
    pdf_p = FIG_OUT / f"{stem}.pdf"
    fig.savefig(pdf_p, format="pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(pdf_p.name)


def supplemental(name):
    with (EXTRA / name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def fig1_5seeds():
    rows = supplemental('five_seeds.csv')
    methods = ["CRC (envelope)", "Conformal Abstention", "Budget transfer", "CLEAR", "CLEAR-Bal", "CLEAR-Pro"]
    labels = ["CRC (env.)", "Conf. Abst.", "Budget trans.", "CLEAR", "CLEAR-Bal", "CLEAR-Pro"]
    colors = [C_CRC, C_ABST, C_BT, C_CLEAR, C_BAL, C_PRO]
    y = np.arange(len(methods))[::-1]

    fig, axes = plt.subplots(1, 5, figsize=(6.30, 1.98), sharey=True,
                             gridspec_kw={"width_ratios": [1, 1, 1, 1, 1.15], "wspace": 0.14})
    metrics = [("Acc", "(a) Acc (%)"), ("RS", "(b) RS (%)"), ("TS", "(c) TS (%)"), ("H", "(d) H"), ("Viol.", "(e) Viol./24")]
    for ax, (key, title) in zip(axes, metrics):
        ax.grid(axis="x", zorder=0)
        ax.set_axisbelow(True)
        for idx, (m, c) in enumerate(zip(methods, colors)):
            vals = np.array([float(r[key]) for r in rows if r["method"] == m])
            yi = y[idx]
            if key == "Viol.":
                offsets = np.linspace(-0.20, 0.20, 5)
                ax.scatter(vals, yi + offsets, s=11, color=c, edgecolor=C_INK, linewidth=0.35, alpha=0.85, zorder=3)
                ax.plot([vals.mean()], [yi], marker="D", markersize=4.2, color="#FFFFFF", markeredgecolor=C_INK, markeredgewidth=0.9, zorder=4)
                ax.text(6.65, yi, f"{vals.mean():.1f}", va="center", ha="right", fontsize=5.6, color=C_INK, fontweight="bold")
            else:
                mu, sd = vals.mean(), vals.std(ddof=1)
                ax.errorbar([mu], [yi], xerr=[[sd], [sd]], fmt="o", markersize=3.8, color=c,
                            markeredgecolor=C_INK, markeredgewidth=0.4, ecolor=C_INK, elinewidth=0.8, capsize=2.0, zorder=3)
                ax.scatter(vals, np.full(5, yi), s=5, color=c, alpha=0.35, zorder=2)
                ax.text(mu, yi + 0.25, f"{mu:.1f}", ha="center", va="bottom", fontsize=5.5, color=C_INK)
        ax.set_title(title, pad=4)
        ax.set_ylim(-0.6, len(methods) - 0.35)
        if key == "Viol.":
            ax.set_xlim(-0.4, 6.9)
            ax.set_xticks([0, 2, 4])
            ax.text(6.65, len(methods) - 0.42, "Mean", ha="right", va="bottom", fontsize=5.1, color=C_MUTED, style="italic")
        elif key == "Acc":
            ax.set_xlim(87.8, 92.0)
            ax.set_xticks([88, 90, 92])
        elif key == "RS":
            ax.set_xlim(32, 74)
            ax.set_xticks([35, 50, 65])
        elif key == "TS":
            ax.set_xlim(18, 66)
            ax.set_xticks([20, 40, 60])
        elif key == "H":
            ax.set_xlim(8, 65)
            ax.set_xticks([15, 35, 55])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=6.4)
    axes[0].tick_params(axis="y", length=0)
    save_pdf(fig, "fig_app_5seeds")


def fig2_comparator():
    caps = list(csv.DictReader((PAPER / "caps.csv").open(encoding="utf8")))
    sm = {(r["task"], r["method"]): r for r in csv.DictReader((PAPER / "summary.csv").open(encoding="utf8"))}
    bthi = {r['method']: r for r in supplemental('observable_bounds.csv')}
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(6.30, 2.08),
                                        gridspec_kw={"width_ratios": [1.22, 1.05, 1.0], "wspace": 0.34})
    # Panel (a): TS vs RS frontier for BT_g (lambda=0..100%) and BT_hi (lambda=0,0.5,1) + CLEAR family
    ax1.grid(True, zorder=0)
    xs_g = [float(r["Tok"]) for r in caps]
    ys_g = [float(r["Rev"]) for r in caps]
    ax1.plot(xs_g, ys_g, "--o", color=C_BT, markersize=3.2, linewidth=1.0, label="BT task mask ($\\lambda$)", zorder=2)
    for r, dx, dy in zip(caps, [1.0, 0.8, 0.8, -0.5, 0.8, -1.5], [-2.1, 0.9, -2.5, 1.4, 0.9, -2.6]):
        lam = int(round(float(r["share"])))
        if lam in (0, 50, 100):
            ax1.text(float(r["Tok"]) + dx, float(r["Rev"]) + dy, f"{lam}%", fontsize=5.3, color=C_MUTED)
    pts_h = [(float(bthi[k]["TS"]), float(bthi[k]["RS"]), lbl) for k, lbl in [("BT_hi_0", "0%"), ("BT_hi", "50%"), ("BT_hi_1", "100%")]]
    ax1.plot([p[0] for p in pts_h], [p[1] for p in pts_h], "-s", color=C_BTHI, markersize=3.4, linewidth=1.05, label="BT + $h_i$ ($\\lambda$)", zorder=3)
    for tx, ty, lbl in pts_h:
        off = (1.3, 0.6) if lbl != "100%" else (-1.8, 1.4)
        ax1.text(tx + off[0], ty + off[1], lbl, fontsize=5.3, color=C_BTHI_E)
    for m, lbl, col, ec, mk, off in [
        ("CLEAR", "CLEAR", C_CLEAR, C_CLEAR_E, "s", (-1.0, -3.4)),
        ("CLEAR-Balance", "CLEAR-Bal", C_BAL, C_BAL_E, "^", (-11.0, 1.2)),
        ("CLEAR-Pro", "CLEAR-Pro", C_PRO, C_PRO_E, "o", (-11.0, -3.4)),
    ]:
        tx, ty = float(sm[("Overall", m)]["Tok"]), float(sm[("Overall", m)]["Rev"])
        ax1.scatter([tx], [ty], s=32, color=col, edgecolor=ec, linewidth=0.7, marker=mk, zorder=5)
        ax1.text(tx + off[0], ty + off[1], lbl, fontsize=5.7, fontweight="bold", color=ec)
    ax1.set_xlim(-3, 66)
    ax1.set_ylim(34.5, 73)
    ax1.set_xlabel("Token savings, TS (%)")
    ax1.set_ylabel("Review savings, RS (%)")
    ax1.set_title("(a) Early-budget split $\\lambda$ & $h_i$", pad=4)
    ax1.legend(loc="lower left", fontsize=5.4, handlelength=1.4, borderpad=0.1)

    # Panel (b): Any exceedance (%) vs Acc (%)
    ax2.grid(True, zorder=0)
    b_pts = [
        ("BT_g", "BT$_g$", C_BT, C_INK, "o", (0.7, -0.52)),
        ("BT_hi", "BT$_h$ (50%)", C_BTHI, C_BTHI_E, "s", (-0.8, 0.22)),
        ("BT_hi_0", "BT$_h$ (0%)", C_BTHI, C_BTHI_E, "s", (0.0, 0.36)),
        ("CLEAR", "CLEAR", C_CLEAR, C_CLEAR_E, "s", (0.7, -0.45)),
        ("CLEAR_Bal", "CLEAR-Bal", C_BAL, C_BAL_E, "^", (0.75, 0.30)),
        ("CLEAR_Pro", "CLEAR-Pro", C_PRO, C_PRO_E, "o", (0.7, -0.48)),
    ]
    for k, lbl, col, ec, mk, off in b_pts:
        xv = float(bthi[k]["Any"])
        name = {"CLEAR_Bal": "CLEAR-Balance", "CLEAR_Pro": "CLEAR-Pro"}.get(k, k)
        yv = float(sm["Overall", name]["Acc"] if k.startswith("CLEAR") else bthi[k]["Acc"])
        ax2.scatter([xv], [yv], s=28, color=col, edgecolor=ec, linewidth=0.7, marker=mk, zorder=4)
        ax2.text(xv + off[0], yv + off[1], lbl, fontsize=5.35, color=ec if k not in ("BT_g",) else C_INK,
                 fontweight="bold" if k.startswith("CLEAR") else "normal",
                 ha="center" if off[0] == 0 else ("right" if off[0] < 0 else "left"), va="center")
    ax2.set_xlim(22, 39)
    ax2.set_ylim(85.8, 91.7)
    ax2.set_xlabel("Any-limit exceedance (%) $\\downarrow$")
    ax2.set_ylabel("Accuracy (%) $\\uparrow$")
    ax2.set_title("(b) Accuracy vs. audit exceedance", pad=4)

    # Panel (c): Paired gain over BT_hi (lambda=0.50) with 95% CI
    ax3.grid(axis="x", zorder=0)
    names = ["CLEAR", "CLEAR-Bal", "CLEAR-Pro"]
    y3 = np.arange(len(names))[::-1]
    paired = supplemental('observable_paired.csv')
    dr = [[float(r[k]) for k in ('dRev', 'Rev_low', 'Rev_high')] for r in paired]
    dt = [[float(r[k]) for k in ('dTok', 'Tok_low', 'Tok_high')] for r in paired]
    h = 0.28
    for i in range(3):
        m_r, lo_r, hi_r = dr[i]
        m_t, lo_t, hi_t = dt[i]
        ax3.barh(y3[i] + h/2, m_r, height=h*0.9, color=C_BAL, edgecolor=C_BAL_E, linewidth=0.45,
                 xerr=[[m_r-lo_r],[hi_r-m_r]], error_kw={"elinewidth":0.6,"capsize":1.5,"ecolor":C_INK}, zorder=3,
                 label="$\\Delta$RS (pp)" if i == 0 else None)
        ax3.barh(y3[i] - h/2, m_t, height=h*0.9, color=C_PRO, edgecolor=C_PRO_E, linewidth=0.45,
                 xerr=[[m_t-lo_t],[hi_t-m_t]], error_kw={"elinewidth":0.6,"capsize":1.5,"ecolor":C_INK}, zorder=3,
                 label="$\\Delta$TS (pp)" if i == 0 else None)
        ax3.text(hi_r + 0.8, y3[i] + h/2, f"+{m_r:.1f}", va="center", fontsize=5.6, color=C_BAL_E, fontweight="bold")
        ax3.text(hi_t + 0.8, y3[i] - h/2, f"+{m_t:.1f}", va="center", fontsize=5.6, color=C_PRO_E, fontweight="bold")
    ax3.set_yticks(y3)
    ax3.set_yticklabels(names, fontsize=6.2)
    ax3.set_xlim(0, 44)
    ax3.set_xticks([0, 10, 20, 30, 40])
    ax3.set_xlabel("Gain over BT$_h$ (pp)")
    ax3.set_title("(c) Paired gains vs. BT+$h_i$", pad=4)
    ax3.legend(loc="upper right", fontsize=5.4, handlelength=1.1, bbox_to_anchor=(1.01, 1.01))
    ax3.tick_params(axis="y", length=0)

    for ax in (ax1, ax2, ax3):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    save_pdf(fig, "fig_app_comparator")


def fig3_ltt_tau_rev():
    tr = [r for r in csv.DictReader((PAPER / "tradeoff.csv").open(encoding="utf8")) if r["tau"] != "NA"]
    fc = {float(r["tau"]): r for r in csv.DictReader((PAPER / "forecast.csv").open(encoding="utf8"))}
    rv = list(csv.DictReader((PAPER / "reversals.csv").open(encoding="utf8")))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(6.30, 2.02),
                                        gridspec_kw={"width_ratios": [1.18, 1.15, 0.90], "wspace": 0.44})

    # Panel (a): Single-risk E-only (E<=10% and E<=15%)
    ax1.grid(axis="y", zorder=0)
    lbls = ["LTT", "CRC", "BT", "CLEAR", "LTT", "CRC", "BT", "CLEAR"]
    single = supplemental('single_risk.csv')
    rs_v = [float(r['RS']) for r in single]
    ts_v = [float(r['TS']) for r in single]
    x = np.array([0, 1, 2, 3, 4.7, 5.7, 6.7, 7.7])
    w = 0.36
    ax1.bar(x - w/2, rs_v, width=w, color=C_BAL, edgecolor=C_BAL_E, linewidth=0.4, label="RS (%)", zorder=3)
    ax1.bar(x + w/2, ts_v, width=w, color=C_PRO, edgecolor=C_PRO_E, linewidth=0.4, label="TS (%)", zorder=3)
    for xi, rv_i in zip(x, rs_v):
        if xi in (0, 3, 4.7, 7.7):
            ax1.text(xi - w/2, rv_i + 1.8, f"{rv_i:.0f}", ha="center", va="bottom", fontsize=5.2, color=C_BAL_E, fontweight="bold")
    ax1.axvline(3.85, color="#C8CFD6", linestyle="--", linewidth=0.6)
    ax1.text(1.5, 98.5, "$E\\leq 10\\%$", ha="center", fontsize=6.0, color=C_INK, fontweight="bold")
    ax1.text(6.2, 98.5, "$E\\leq 15\\%$", ha="center", fontsize=6.0, color=C_INK, fontweight="bold")
    ax1.text(0, 90.0, single[0]["active"], ha="center", fontsize=4.9, color=C_MUTED)
    ax1.text(4.7, 78.5, single[4]["active"], ha="center", fontsize=4.9, color=C_MUTED)
    ax1.set_xticks(x)
    ax1.set_xticklabels(lbls, fontsize=5.2, rotation=22)
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Savings (%)")
    ax1.set_title("(a) Single-risk $E$-only LTT", pad=4)
    ax1.legend(loc="upper center", fontsize=5.1, handlelength=1.0, ncol=2, bbox_to_anchor=(0.50, 1.005),
               frameon=False)

    # Panel (b): Forecast error & stop rate vs tau
    ax2.grid(True, zorder=0)
    taus = [float(r["tau"]) for r in tr]
    mae = [float(fc[t]["mae"]) for t in taus]
    bias = [float(fc[t]["signed"]) for t in taus]
    gap = [abs(float(r["retention_pct"]) - 100*float(r["tau"])) for r in tr]
    stop = [float(fc[t]["stopped"]) for t in taus]
    ax2.plot(taus, mae, "-o", color=C_PRO, markersize=3.0, linewidth=1.05, label="MAE (pp)")
    ax2.plot(taus, bias, "-s", color=C_BAL, markersize=2.8, linewidth=1.0, label="Bias (pp)")
    ax2.plot(taus, gap, ":^", color=C_CLEAR_E, markersize=2.8, linewidth=0.95, label="$|$Gap$|$ (pp)")
    ax2.set_ylim(-1, 42)
    ax2.set_xlim(0.47, 1.03)
    ax2.set_xticks([0.5, 0.7, 0.9, 1.0])
    ax2.set_xlabel("Target $\\tau$")
    ax2.set_ylabel("Forecast error / gap (pp)")
    ax2r = ax2.twinx()
    ax2r.plot(taus, stop, "--d", color=C_BTHI, markersize=2.6, linewidth=0.95, label="Stop (%)")
    ax2r.set_ylim(0, 112)
    ax2r.set_ylabel("Draws stopped (%)", color=C_BTHI_E)
    ax2r.tick_params(axis="y", colors=C_BTHI_E, labelsize=6.0)
    ax2r.spines["top"].set_visible(False)
    ax2r.spines["right"].set_color(C_BTHI)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="center left", fontsize=5.0, handlelength=1.1, ncol=2,
               bbox_to_anchor=(0.01, 0.50), frameon=True, facecolor="white", edgecolor="none", framealpha=0.90)

    # Panel (c): Reversals across 731 sweeps
    ax3.grid(axis="x", zorder=0)
    rks = ["E", "B", "A", "Any"]
    rev_pct = []
    max_reb = []
    for rk in rks:
        sub = [r for r in rv if r["risk"] == rk]
        sw = sum(int(r["sweeps"]) for r in sub)
        rev_pct.append(100.0 * sum(int(r["reversals"]) for r in sub) / sw)
        max_reb.append(max(float(r["rebound"]) for r in sub))
    yr = np.arange(len(rks))
    cols_r = [C_CLEAR, C_PRO, C_BAL, C_INK]
    ax3.barh(yr, rev_pct, height=0.55, color=cols_r, edgecolor=C_INK, linewidth=0.4, zorder=3)
    for yi, pct, mx in zip(yr, rev_pct, max_reb):
        ax3.text(pct + 0.6, yi, f"{pct:.1f}% (max {mx:.1f})", va="center", ha="left", fontsize=5.15, color=C_INK)
    ax3.set_yticks(yr)
    ax3.set_yticklabels(rks, fontsize=6.4)
    ax3.set_xlim(0, 39)
    ax3.set_xticks([0, 10, 20])
    ax3.set_xlabel("Sweeps with reversal (%)")
    ax3.set_title("(c) Non-monotone (731 sweeps)", pad=4)
    ax3.tick_params(axis="y", length=0)

    for ax in (ax1, ax2, ax3):
        ax.spines["top"].set_visible(False)
        if ax is not ax2:
            ax.spines["right"].set_visible(False)
    ax2.set_title("(b) CLEAR-Pro forecast & stop", pad=4)
    save_pdf(fig, "fig_app_ltt_tau_rev")


def fig4_sens_full():
    sw = list(csv.DictReader((PAPER / "sweep.csv").open(encoding="utf8")))
    by_k = {(r["method"], r["factor"], float(r["scale"])): r for r in sw}

    fig, axes = plt.subplots(2, 4, figsize=(6.30, 2.75), gridspec_kw={"hspace": 0.56, "wspace": 0.34})
    # Row 1: Any-limit exceedance (%) across audit, u_E, u_A, u_B (not shown in Fig 6!)
    r1_specs = [
        ("audit", [0.5, 0.75, 1, 1.25, 1.5], ["0.5", "0.75", "1", "1.25", "1.5"], "(a) Audit size ($\\times n_0$)"),
        ("E", [0.5, 0.75, 1, 1.25, 1.5], ["5", "7.5", "10", "12.5", "15"], "(b) $u_E$ limit (%)"),
        ("A", [0.5, 0.75, 1, 1.25, 1.5], ["1.5", "2.25", "3", "3.75", "4.5"], "(c) $u_A$ limit (%)"),
        ("B", [0.5, 0.75, 1, 1.25, 1.5], ["1.5", "2.25", "3", "3.75", "4.5"], "(d) $u_B$ limit (%)"),
    ]
    for ax, (fk, xs, xl, title) in zip(axes[0], r1_specs):
        ax.grid(True, zorder=0)
        for m, col, ec, mk in [("CLEAR", C_CLEAR, C_CLEAR_E, "s"), ("CLEAR-Balance", C_BAL, C_BAL_E, "^"), ("CLEAR-Pro", C_PRO, C_PRO_E, "o")]:
            ys = [float(by_k[(m, fk, float(s))]["Any"]) for s in xs]
            ax.plot(xs, ys, f"-{mk}", color=col, markeredgecolor=ec, markersize=3.0, linewidth=1.0, zorder=3)
        ax.set_xticks(xs)
        ax.set_xticklabels(xl, fontsize=5.6)
        ax.set_ylim(10, 38)
        ax.set_yticks([15, 25, 35])
        ax.set_title(title, pad=3.5, fontsize=6.6)
        if fk == "audit":
            ax.set_ylabel("Any exceed (%)")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Row 2: dRS & dTS (pp) for the 4 factors NOT shown in Fig 6!
    r2_specs = [
        ("A", "CLEAR", [0.5, 0.75, 1, 1.25, 1.5], ["1.5", "2.25", "3", "3.75", "4.5"], "(e) $u_A$ — CLEAR"),
        ("cap", "CLEAR", [0.5, 0.75, 1.0], ["0.5", "0.75", "1"], "(f) Base cap — CLEAR"),
        ("length", "CLEAR-Balance", [0.0, 1.0, 2.0], ["0", "1", "2"], "(g) Length wt. — Bal"),
        ("k", "CLEAR-Pro", [0.5, 1.0, 2.0], ["0.5", "1", "2"], "(h) Neighbors — Pro"),
    ]
    for ax, (fk, m, xs, xl, title) in zip(axes[1], r2_specs):
        ax.grid(True, zorder=0)
        ax.axhline(0, color="#6E7A86", linewidth=0.55)
        ys_r = [float(by_k[(m, fk, float(s))]["dRev"]) for s in xs]
        ys_t = [float(by_k[(m, fk, float(s))]["dTok"]) for s in xs]
        ax.plot(xs, ys_r, "-o", color=C_BAL, markeredgecolor=C_BAL_E, markersize=3.0, linewidth=1.05, label="$\\Delta$RS (pp)")
        ax.plot(xs, ys_t, "--o", color=C_PRO, markerfacecolor="#FFFFFF", markeredgecolor=C_PRO_E, markersize=3.0, linewidth=1.05, label="$\\Delta$TS (pp)")
        ax.set_xticks(xs)
        ax.set_xticklabels(xl, fontsize=5.8)
        if fk == "cap":
            ax.set_ylim(-24, 6)
            ax.set_yticks([-20, -10, 0])
        elif fk == "length":
            ax.set_ylim(-10, 7)
            ax.set_yticks([-8, -4, 0, 4])
        else:
            ax.set_ylim(-6, 4)
            ax.set_yticks([-4, -2, 0, 2])
        ax.set_title(title, pad=3.5, fontsize=6.6)
        if fk == "A":
            ax.set_ylabel("Change (pp)")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Shared compact legend above figure
    handles = [
        Line2D([0], [0], color=C_CLEAR, marker="s", markeredgecolor=C_CLEAR_E, markersize=3.5, label="CLEAR (Row 1)"),
        Line2D([0], [0], color=C_BAL, marker="^", markeredgecolor=C_BAL_E, markersize=3.5, label="CLEAR-Bal (Row 1)"),
        Line2D([0], [0], color=C_PRO, marker="o", markeredgecolor=C_PRO_E, markersize=3.5, label="CLEAR-Pro (Row 1)"),
        Line2D([0], [0], color=C_BAL, marker="o", markeredgecolor=C_BAL_E, markersize=3.2, label="$\\Delta$RS pp (Row 2)"),
        Line2D([0], [0], color=C_PRO, linestyle="--", marker="o", markerfacecolor="#FFFFFF", markeredgecolor=C_PRO_E, markersize=3.2, label="$\\Delta$TS pp (Row 2)"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=5, fontsize=5.8, bbox_to_anchor=(0.51, 1.03), columnspacing=1.0, handlelength=1.4)
    save_pdf(fig, "fig_app_sens_full")


def fig5_tail():
    rows = list(csv.DictReader((PAPER / "tail.csv").open(encoding="utf8")))
    by_k = {(r["risk"], r["method"]): r for r in rows}
    methods = ["CLEAR", "CLEAR-Balance", "CLEAR-Pro", "Budget-transfer cascade", "Cost-aware routing", "Worst-case loss", "Conformal Abstention"]
    labels = ["CLEAR", "CLEAR-Bal", "CLEAR-Pro", "Budget trans.", "Emp. grid", "CRC (env.)", "Conf. Abst."]
    y = np.arange(len(methods))[::-1]

    fig, axes = plt.subplots(1, 3, figsize=(6.30, 2.05), sharey=True, gridspec_kw={"wspace": 0.16})
    specs = [("E", 10.0, 22.5, "(a) Risk $E$ (cap 10%)"), ("A", 3.0, 22.5, "(b) Risk $A$ (cap 3%)"), ("B", 3.0, 17.5, "(c) Risk $B$ (cap 3%)")]
    for ax, (rk, cap, xmax, title) in zip(axes, specs):
        ax.grid(axis="x", zorder=0)
        ax.axvline(cap, color=C_RED, linestyle="--", linewidth=0.8, zorder=1)
        for i, m in enumerate(methods):
            r = by_k[(rk, m)]
            mu, p95, p99, exc = float(r["mean"]), float(r["p95"]), float(r["p99"]), float(r["frequency"])
            yi = y[i]
            col = C_BAL if m == "CLEAR-Balance" else (C_PRO if m == "CLEAR-Pro" else (C_CLEAR if m == "CLEAR" else C_BT))
            ec = C_BAL_E if m == "CLEAR-Balance" else (C_PRO_E if m == "CLEAR-Pro" else C_INK)
            # Thin whisker mean -> p99, thick bar mean -> p95, dot mean, diamond p99
            ax.plot([mu, p99], [yi, yi], color=ec, linewidth=0.85, zorder=2)
            ax.plot([mu, p95], [yi, yi], color=col, linewidth=3.4, solid_capstyle="butt", zorder=3)
            ax.scatter([mu], [yi], s=18, color=col, edgecolor=C_INK, linewidth=0.5, zorder=4)
            ax.scatter([p99], [yi], s=10, marker="|", color=C_INK, linewidth=1.1, zorder=4)
            ax.text(xmax - 0.35, yi, f"{exc:.1f}%", va="center", ha="right", fontsize=5.3,
                    color=C_RED if exc >= 10 else C_MUTED, fontweight="bold" if exc >= 10 else "normal")
        ax.set_xlim(0, xmax)
        ax.set_ylim(-0.6, len(methods) - 0.35)
        ax.set_xlabel("Residual risk across draws (%)")
        ax.set_title(title, pad=4)
        ax.text(xmax - 0.35, len(methods) - 0.42, "Exc.", ha="right", va="bottom", fontsize=5.2, color=C_MUTED, style="italic")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=6.4)
    axes[0].tick_params(axis="y", length=0)
    leg = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=C_BAL, markeredgecolor=C_INK, markersize=3.8, label="Mean"),
        Line2D([0], [0], color=C_BAL, linewidth=3.2, label="Mean–P95"),
        Line2D([0], [0], color=C_INK, linewidth=0.9, marker="|", markersize=4.5, label="P95–P99"),
        Line2D([0], [0], color=C_RED, linestyle="--", linewidth=0.85, label="Target limit"),
    ]
    fig.legend(handles=leg, loc="upper center", ncol=4, fontsize=5.8, bbox_to_anchor=(0.53, 1.07), columnspacing=1.2)
    save_pdf(fig, "fig_app_tail")


def fig6_subgroups():
    rows = list(csv.DictReader((PAPER / "subgroups.csv").open(encoding="utf8")))
    by_k = {(r["group"], r["method"]): r for r in rows}
    groups = ["Finance flagged", "Finance other", "Hotpot A", "Hotpot B", "Hotpot neither", "World", "Sports", "Business", "Sci/Tech"]
    ylbls = [f"{g} ({float(by_k[(g,'CLEAR')]['share']):.0f}%)" for g in groups]
    y = np.arange(len(groups))[::-1]

    fig, axes = plt.subplots(1, 3, figsize=(6.30, 2.28), sharey=True, gridspec_kw={"wspace": 0.14})
    specs = [("coverage", 104, "(a) Coverage (%)"), ("contribution", 8.2, "(b) Contrib. $R_E$ (%)"), ("conditional", 27, "(c) Release error Err. (%)")]
    offs = [0.22, 0.0, -0.22]
    for ax, (col_k, xmax, title) in zip(axes, specs):
        ax.grid(axis="x", zorder=0)
        for m, col, ec, dy in zip(["CLEAR", "CLEAR-Balance", "CLEAR-Pro"], [C_CLEAR, C_BAL, C_PRO], [C_CLEAR_E, C_BAL_E, C_PRO_E], offs):
            vals = [float(by_k[(g, m)][col_k]) for g in groups]
            ax.barh(y + dy, vals, height=0.20, color=col, edgecolor=ec, linewidth=0.35, label={"CLEAR":"CLEAR","CLEAR-Balance":"CLEAR-Bal","CLEAR-Pro":"CLEAR-Pro"}[m], zorder=3)
        ax.set_xlim(0, xmax)
        ax.set_ylim(-0.6, len(groups) - 0.35)
        ax.set_title(title, pad=4)
        ax.axhline(6.5, color="#CFD6DD", linewidth=0.5)
        ax.axhline(3.5, color="#CFD6DD", linewidth=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(ylbls, fontsize=6.1)
    axes[0].tick_params(axis="y", length=0)
    axes[0].set_xticks([0, 25, 50, 75, 100])
    axes[1].set_xticks([0, 2, 4, 6, 8])
    axes[2].set_xticks([0, 10, 20])
    axes[0].legend(loc="upper center", ncol=3, fontsize=5.8, bbox_to_anchor=(1.60, 1.19), columnspacing=1.2)
    save_pdf(fig, "fig_app_subgroups")


def fig7_timing():
    rows = list(csv.DictReader((PAPER / "timing.csv").open(encoding="utf8")))
    tasks = [r["task"].replace("FinanceBench", "FinB.").replace("AGNews", "AG News") for r in rows]
    y = np.arange(len(tasks))[::-1]
    h = 0.25

    fig, ax = plt.subplots(figsize=(3.03, 1.56))
    ax.grid(axis="x", zorder=0)
    p1 = np.array([float(r["pass1"]) for r in rows])
    p2 = np.array([float(r["pass2"]) for r in rows])
    bal = np.array([float(r["bal"]) for r in rows])
    pruned = np.array([float(r["pruned_recovery"]) for r in rows])
    sched = np.array([float(r["forecast_stop"]) for r in rows])
    pro_tot = np.array([float(r["pro"]) for r in rows])
    mib = [int(round(float(r["peak"]))) for r in rows]

    ax.barh(y + h, p1, height=h*0.88, color=C_CLEAR, edgecolor=C_CLEAR_E, linewidth=0.35, label="Base Pass 1", zorder=3)
    ax.barh(y + h, p2, left=p1, height=h*0.88, color="#C5D0DA", edgecolor=C_CLEAR_E, linewidth=0.35, label="Base Pass 2", zorder=3)
    ax.barh(y, bal, height=h*0.88, color=C_BAL, edgecolor=C_BAL_E, linewidth=0.35, label="CLEAR-Bal", zorder=3)
    ax.barh(y - h, pruned, height=h*0.88, color=C_PRO, edgecolor=C_PRO_E, linewidth=0.35, label="Pro scan", zorder=3)
    ax.barh(y - h, sched, left=pruned, height=h*0.88, color="#F3B88E", edgecolor=C_PRO_E, linewidth=0.35, label="Pro sched.", zorder=3)
    for yi, pt, mm in zip(y, pro_tot, mib):
        ax.text(11.05, yi, f"{mm} MiB", va="center", ha="right", fontsize=5.2, color=C_MUTED)
    ax.set_yticks(y)
    ax.set_yticklabels(tasks, fontsize=6.2)
    ax.set_xlim(0, 11.4)
    ax.set_xlabel("Median CPU time per audit (ms)")
    ax.tick_params(axis="y", length=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", ncol=3, fontsize=5.0, bbox_to_anchor=(0.48, 1.24), columnspacing=0.7, handlelength=0.9)
    save_pdf(fig, "fig_app_timing")


def render_appendix():
    FIG_OUT.mkdir(parents=True, exist_ok=True)
    fig1_5seeds()
    fig2_comparator()
    fig3_ltt_tau_rev()
    fig4_sens_full()
    fig5_tail()
    fig6_subgroups()
    fig7_timing()
