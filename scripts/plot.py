"""Render the three quantitative figures from generate_tables.py CSV files."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "font.size": 9, "axes.titleweight": "bold", "axes.labelweight": "bold",
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
colors = {"CLEAR": "#3b6e5c", "CLEAR-CB": "#1f2429", "Late scan": "#727d91",
          "Boot. CRC-C": "#9e3b2e"}


def frontier(rows):
    fig, grid = plt.subplots(3, 3, figsize=(6.6, 6.9), layout="constrained")
    for i, pair in enumerate(("Primary", "SwapS1", "SwapS2")):
        a, b, c = grid[i]
        a.set_ylabel(pair)
        for ax in grid[i]:
            ax.set_box_aspect(1)
        b.plot([1.5, 3], [1.5, 3], ":", color="0.6", lw=1)
        for (method, color), marker in zip(colors.items(), "os^D"):
            data = [r for r in rows if r["Pair"] == pair and r["Method"] == method]
            style = dict(color=color, marker=marker, ms=4, lw=1.15)
            for cap, ls in ((3, "-"), (1.5, "--")):
                selection = sorted((float(r["u_E"]), float(r["Saved"])) for r in data
                                   if float(r["u_AB"]) == cap)
                a.plot(*zip(*selection), ls=ls, label=method if cap == 3 else None, **style)
            for cap, ls in ((10, "-"), (5, "--")):
                for coord in ("A", "B"):
                    selection = sorted((float(r["u_AB"]), float(r[coord])) for r in data
                                       if float(r["u_E"]) == cap)
                    b.plot(*zip(*selection), ls=ls, mfc=color if coord == "A" else "white", **style)
            c.plot([float(r["Saved"]) for r in data], [float(r["Tok"]) for r in data],
                   ls="none", **style)
        a.set_xticks([5, 10])
        b.set_xticks([1.5, 3])
    for j, (title, label) in enumerate(zip(
            ("(a) Saved (%)", "(b) Risk A / B (%)", "(c) Late tokens saved (%)"),
            ("Error cap (%)", "Specialist cap (%)", "Saved (%)"))):
        grid[0, j].set_title(title, fontsize=10)
        grid[-1, j].set_xlabel(label)
    fig.legend(*grid[0, 0].get_legend_handles_labels(), ncol=4, loc="outside lower center", frameon=False)
    fig.suptitle("Dashed lines fix the other cap at its lower value. Filled A, open B.", fontsize=9)
    return fig


def ablation(rows):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.3, 3.3), layout="constrained")
    changes = [r for r in rows if r["Panel"] == "a"]
    for i, r in enumerate(changes):
        col = colors["CLEAR" if i < 7 else "CLEAR-CB"]
        a.hlines(i, float(r["step_low"]), float(r["step_high"]), color=col)
        a.plot(float(r["Δ"]), i, "o", ms=4, color=col)
    a.axvline(0, ls=":", color="0.5")
    a.set_yticks(range(len(changes)), [r["Method"] for r in changes], fontsize=8)
    a.invert_yaxis()
    a.set_title("(a) Ablation")
    a.set_xlabel("Δ Saved (pp), Holm 95% CI")
    cb = [r for r in rows if r["Panel"] == "b" and r["Method"] == "CLEAR-CB"]
    b.plot([int(r["b_A"]) for r in cb], [float(r["Trip"]) for r in cb],
           "o-", color=colors["CLEAR-CB"])
    b.set_xticks([1, 2, 3, 5, 10])
    b.set_xlabel("Specialist budget A")
    b.set_title("(b) CLEAR-CB trip rate (%)")
    return fig


def mechanism(rows):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7, 3.3), layout="constrained")
    for method, color in colors.items():
        data = [r for r in rows if r["Panel"] == "a" and r["Method"] == method]
        if data:
            a.plot([float(r["kappa"]) for r in data], [float(r["Saved"]) for r in data],
                   "o-", ms=4, color=color, label=method)
    a.set_xlabel("Error overlap")
    a.set_title("(a) Saved (%)")
    a.legend(fontsize=8, frameon=False)
    tasks = [r for r in rows if r["Panel"] == "b"]
    base = np.zeros(len(tasks))
    for name, color in zip(("P1", "P2", "Joint", "Review"), ("#3b6e5c", "#84b29d", "#9e3b2e", "#d9dfe4")):
        val = np.array([float(r[name]) for r in tasks])
        b.bar(range(len(tasks)), val, bottom=base, color=color, label=name)
        base += val
    b.set_xticks(range(len(tasks)), [r["Task"] for r in tasks], rotation=23, ha="right")
    b.set_title("(b) Release shares (%)")
    b.legend(ncol=2, fontsize=8, loc="lower center", bbox_to_anchor=(.5, 1.1), frameon=False)
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, help="The figures directory from generate_tables.py")
    args = p.parse_args()
    for key, draw in (("rq1_grid", frontier), ("abl_cb", ablation), ("mech_panels", mechanism)):
        path = args.folder/(key+".csv")
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if (key == "rq1_grid" and len(rows) != 48) or (key != "rq1_grid" and
                {r["Panel"] for r in rows} != {"a", "b"}):
            print("Incomplete panels, skipped", key)
            continue
        fig = draw(rows)
        for ax in fig.axes:
            ax.grid(axis="y", alpha=.2, ls="--")
            ax.set_axisbelow(True)
        for ext in (".pdf", ".png"):
            fig.savefig(path.with_suffix(ext), dpi=240)
        plt.close(fig)
        print(path.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
