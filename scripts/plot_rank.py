"""Render the paper's paired differences and relabeled appendix panels."""
import csv
from pathlib import Path

import _env
import numpy as np
import plot
from matplotlib import pyplot as plt
from diagnostics import bootstrap
from src.scoring import TASKS

root = Path(__file__).resolve().parents[2]
results = root / "code/results/crc_fixed/original/paper_P0_200"
out = root / "paper/figures"
panels = root / "code/results/crc_fixed/paper_tables/figures"


def read(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def paired():
    rows = read(results/"draws.csv")
    tasks = list(TASKS)
    def matrix(method, metric):
        entries = {(r["task"], int(r["draw"])): float(r[metric]) for r in rows if r["method"] == method}
        values = np.array([[entries[t, i] for t in tasks] for i in range(200)])
        return np.column_stack((values, values.mean(1)))
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(4.95, 2.30), layout="constrained")
    for ax, metric, sign, title, ticks in zip(
            axes, ("saved", "usd"), (1, -1),
            ("Review saved (pp)", "API savings ($/1k)"), ([-2, 0, 4, 8, 12], [-2, 0, 4, 8, 12])):
        delta = sign*(matrix("Rank-Balance", metric)-matrix("CLEAR-Rank", metric))
        mean = delta.mean(0)
        lo, hi = np.quantile(bootstrap([delta], 10000), [.025, .975], axis=0)
        ax.axvline(0, color="#7a8084", lw=.8, ls="--")
        ax.axhspan(-.48, .48, color="#edf2ef")
        ax.axhline(.53, color="#bcc8c2", lw=.6)
        for j, v in enumerate(mean):
            ax.errorbar(v, 5-j, xerr=[[v-lo[j]], [hi[j]-v]], fmt="D" if j == 5 else "o",
                        color="#254e42" if j == 5 else ("#3b6e5c" if v > 0 else "#9e3b2e"),
                        ms=5, capsize=2.3, lw=1.45)
        ax.set_title(title, fontsize=11)
        ax.set_xticks(ticks)
        ax.set_ylim(-.5, 5.6)
        ax.tick_params(axis="y", length=0, labelsize=10.5)
        ax.tick_params(axis="x", labelsize=10)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_color("#7a8084")
        ax.grid(axis="x", color="#dddddd", lw=.45)
        ax.set_axisbelow(True)
    axes[0].set_yticks(range(5, -1, -1), ["FinQA", "FinanceBench", "HotpotQA", "SST-2", "AG News", "Mean"])
    axes[0].set_xlim(-3.5, 12.8)
    axes[1].set_xlim(-3.5, 14.5)
    fig.savefig(out/"exp_rank.pdf")
    plt.close(fig)


def appendix():
    fig = plot.frontier(read(panels/"rq1_grid.csv"))
    fig.set_size_inches(5.15, 5.65)
    fig._suptitle.remove()
    fig.legends[0].remove()
    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, [s.replace("CLEAR-CB", "Early gate") for s in labels],
               ncol=4, loc="outside lower center", frameon=False, columnspacing=.85,
               handletextpad=.3, handlelength=1.6, borderaxespad=0)
    for i, ax in enumerate(fig.axes):
        if i < 3:
            ax.set_title(["(a) Saved (%)", "(b) Risk A, B (%)", "(c) Tokens saved (%)"][i], fontsize=10)
        if i % 3 == 0:
            ax.set_ylabel(["Primary", "Swap S1", "Swap S2"][i//3])
            ax.set_yticks([10, 30, 50])
        elif i % 3 == 1:
            ax.set_yticks([0, 1, 2, 3])
        else:
            ax.set_yticks([0, 40, 80])
            ax.set_xticks([20, 40])
        if i < 6:
            ax.tick_params(labelbottom=False)
        ax.grid(axis="y", alpha=.22, ls="--")
    fig.savefig(out/"exp_frontier_grid.pdf")
    plt.close(fig)
    fig = plot.ablation(read(panels/"abl_cb.csv"))
    fig.set_size_inches(5.2, 2.68)
    a, b = fig.axes
    a.set_title("(a) Ablations")
    a.set_xlabel("Saved change (pp)")
    a.set_yticks(range(10), ["No Pass 2", "No masks", "Reserve", "No merge", "No window",
                            "Half split", "Per policy", "No credit", "Dual gate", "No floor"])
    b.set_title("(b) Early gate stops (%)")
    b.set_xlabel("Budget $b_A$")
    fig.savefig(out/"exp_abl_cb.pdf")
    plt.close(fig)
    data = read(panels/"mech_panels.csv")
    if {r["Panel"] for r in data} != {"a", "b"}:
        raise ValueError("Run both synthetic and diagnostics before exporting the mechanism figure")
    fig = plot.mechanism(data)
    fig.set_size_inches(5.35, 2.94)
    a, b = fig.axes
    handles, labels = a.get_legend_handles_labels()
    a.legend(handles, [s.replace("CLEAR-CB", "Early gate") for s in labels],
             frameon=False, loc="center right", fontsize=8, handlelength=1.2)
    a.set_xticks([0, .5, 1])
    a.set_yticks([64, 68, 72, 76])
    b.set_xticks(range(5), ["FinQA", "FinB.", "Hotp.", "SST-2", "AG N."], rotation=25, ha="right")
    b.set_title("(b) Release shares (%)")
    b.legend_.remove()
    fig.legend(b.get_legend_handles_labels()[0], ["Pass 1", "Pass 2", "Tight / Joint", "Review"],
               loc="outside upper center", frameon=False, ncol=4, columnspacing=1, handlelength=1.4)
    fig.savefig(out/"exp_mech_panels.pdf")
    plt.close(fig)


if __name__ == "__main__":
    paired()
    appendix()
