"""Builds the 3-panel figure from results.json and trajectories.npz."""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

d = sys.argv[1] if len(sys.argv) > 1 else "."
res = json.load(open(f"{d}/results.json"))["full_coverage"]
tr = np.load(f"{d}/trajectories.npz")
K = [0, 1, 2, 3, 4, 6, 8]

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
STYLE = {  # categorical slots 1-4 (validated), plus marker/linestyle as secondary encoding
    "MV": dict(color="#2a78d6", marker="o", ls="-", label="Majority vote"),
    "CW": dict(color="#eb6834", marker="s", ls="-", label="Consensus credibility (AFCC-style)"),
    "DS": dict(color="#1baf7a", marker="^", ls="-", label="Dawid-Skene"),
    "WL": dict(color="#eda100", marker="D", ls="--", label="Whitelist (reference)"),
}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Liberation Serif", "TeX Gyre Termes", "DejaVu Serif"],
    "mathtext.fontset": "custom", "mathtext.rm": "Liberation Serif", "mathtext.it": "Liberation Serif:italic",
    "pdf.fonttype": 42, "ps.fonttype": 42,  # TrueType embedding (AAAI forbids Type 3 fonts)
    "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.linewidth": 0.6,
})

fig, axes = plt.subplots(1, 3, figsize=(7.0, 1.95))


def asr_panel(ax, strategy, title):
    for a, st in STYLE.items():
        m = [res[f"{strategy}|{k}|{a}"]["asr_mean"] for k in K]
        s = [res[f"{strategy}|{k}|{a}"]["asr_std"] for k in K]
        ax.errorbar(K, m, yerr=s, color=st["color"], marker=st["marker"],
                    ls=st["ls"], lw=1.4, ms=3.6, capsize=0, elinewidth=0.8,
                    markeredgecolor="white", markeredgewidth=0.5,
                    label=st["label"])
    ax.set_title(title, color=INK, loc="left")
    ax.set_xlabel("pseudo-fact-checkers $k$")
    ax.set_ylim(-0.03, 1.05)
    ax.set_xticks(K)
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)


asr_panel(axes[0], "camouflage", "(a) Camouflage strategy")
axes[0].set_ylabel("attack success rate\non target claims")
asr_panel(axes[1], "naive", "(b) Naive inversion")

ax = axes[2]
hon, syb = tr["hon"], tr["syb"]
x = np.arange(1, hon.shape[1] + 1)
for arr, col, lab, ls in [(hon, "#2a78d6", "established (mean)", "-"),
                          (syb, "#eb6834", "pseudo (mean)", "-")]:
    m, s = arr.mean(0), arr.std(0)
    ax.fill_between(x, m - s, m + s, color=col, alpha=0.18, lw=0)
    ax.plot(x, m, color=col, lw=1.4, ls=ls)
    xi = 600
    ax.text(x[xi], m[xi] + (-0.02 if col == "#eb6834" else -0.035),
            lab, color=INK, ha="center", va="top", fontsize=7)
ax.set_title("(c) Credibility, camouflage, $k{=}4$", color=INK, loc="left")
ax.set_xlabel("claims processed")
ax.set_ylabel("consensus credibility")
ax.set_ylim(0.45, 1.04)
ax.grid(axis="y", color=GRID, lw=0.5)
ax.set_axisbelow(True)
for sp in ["top", "right"]:
    ax.spines[sp].set_visible(False)

h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=4, frameon=False,
           bbox_to_anchor=(0.5, 1.04), handlelength=2.2, columnspacing=1.4)
fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=1.2)
fig.savefig(f"{d}/fig_sim.pdf", bbox_inches="tight")
fig.savefig(f"{d}/fig_sim.png", dpi=200, bbox_inches="tight")
print("saved")
