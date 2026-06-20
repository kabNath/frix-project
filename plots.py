"""
plots.py — generate FRIX result figures for the README.

Run:  python plots.py
Outputs: figures/is_by_method.png  (two-asset: BTC | ETH)
         figures/training_ablation.png

Numbers below are the final post-fix evaluation results (87 held-out windows
per asset, realistic friction with adverse selection). Edit them if you re-run.
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

os.makedirs("figures", exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 140, "font.size": 11,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6,
})

C_CLASSIC = "#6b7280"; C_BEST = "#1f3a5f"; C_LLM = "#c97b1e"
C_DRL = "#2a8c82"; C_LINE = "#b3322c"

BTC = [
    ("TWAP",              5.13, 0.0,  "classical"),
    ("VWAP",              5.13, 0.0,  "classical"),
    ("POV",               5.34, 0.0,  "classical"),
    ("Almgren-\nChriss",  5.05, 0.0,  "best"),
    ("Submit-\nand-leave",5.10, 0.0,  "classical"),
    ("LLM",               5.22, 0.0,  "llm"),
    ("PPO",               5.67, 0.36, "drl"),
    ("SAC",               5.56, 0.12, "drl"),
]
ETH = [
    ("Submit-\nand-leave",4.80, 0.0,  "best"),
    ("TWAP",              4.90, 0.0,  "classical"),
    ("VWAP",              4.90, 0.0,  "classical"),
    ("POV",               4.99, 0.0,  "classical"),
    ("Almgren-\nChriss",  5.09, 0.0,  "classical"),
    ("PPO",               5.87, 1.15, "drl"),
    ("SAC",               5.95, 0.74, "drl"),
]
FAM_COL = {"classical": C_CLASSIC, "best": C_BEST, "llm": C_LLM, "drl": C_DRL}


def draw_panel(ax, rows, best_val, best_label, title, ylim):
    methods = [r[0] for r in rows]; IS = [r[1] for r in rows]
    ERR = [r[2] for r in rows]; COL = [FAM_COL[r[3]] for r in rows]
    x = np.arange(len(methods))
    ax.bar(x, IS, yerr=ERR, color=COL, capsize=4, edgecolor="white",
           linewidth=0.8, zorder=3)
    ax.axhline(best_val, color=C_LINE, ls="--", lw=1.4, zorder=2,
               label=f"best baseline = {best_label} ({best_val:.2f})")
    ax.set_xticks(x); ax.set_xticklabels(methods, fontsize=8.5)
    ax.set_ylabel("Implementation shortfall (bps)"); ax.set_ylim(*ylim)
    ax.set_title(title, fontsize=11.5, loc="left")
    for xi, v, e in zip(x, IS, ERR):
        ax.text(xi, v + (e if e else 0) + (ylim[1]-ylim[0])*0.012, f"{v:.2f}",
                ha="center", va="bottom", fontsize=8, color="#333")
    ax.legend(loc="upper left", frameon=False, fontsize=8.5)


fig, (axL, axR) = plt.subplots(1, 2, figsize=(13.2, 4.8))
draw_panel(axL, BTC, 5.05, "Almgren-Chriss",
           "BTC/USDT - no method beats the baseline", (4.9, 6.2))
draw_panel(axR, ETH, 4.80, "Submit-and-leave",
           "ETH/USDT - deep RL is significantly worse", (4.4, 7.3))

legend_handles = [
    Patch(color=C_CLASSIC, label="Classical"),
    Patch(color=C_BEST,    label="Best classical (per asset)"),
    Patch(color=C_LLM,     label="LLM-augmented (BTC only)"),
    Patch(color=C_DRL,     label="Deep RL (+/-std, 5 seeds)"),
]
fig.legend(handles=legend_handles, loc="lower center", frameon=False,
           fontsize=9, ncol=4, bbox_to_anchor=(0.5, -0.02))
fig.suptitle("Execution cost by method - lower is better;  "
             "no method beats the best classical baseline on either asset",
             fontsize=12.5, x=0.5, y=1.02)
fig.tight_layout()
fig.savefig("figures/is_by_method.png", bbox_inches="tight")
print("wrote figures/is_by_method.png")

timesteps = [20_000, 100_000]; ppo = [5.07, 5.06]; sac = [5.01, 5.04]; best = 5.05
fig, ax = plt.subplots(figsize=(7.2, 4.4))
ax.plot(timesteps, ppo, "o-", color=C_DRL, lw=2, ms=7, label="PPO (seed 0)")
ax.plot(timesteps, sac, "s--", color="#7b4fa3", lw=2, ms=7, label="SAC (seed 0)")
ax.axhline(best, color=C_LINE, ls="--", lw=1.4, label=f"Almgren-Chriss = {best:.2f} bps")
for t, v in zip(timesteps, ppo):
    ax.text(t, v + 0.012, f"{v:.2f}", ha="center", fontsize=8.5, color=C_DRL)
for t, v in zip(timesteps, sac):
    ax.text(t, v - 0.025, f"{v:.2f}", ha="center", fontsize=8.5, color="#7b4fa3")
ax.set_xscale("log"); ax.set_xticks(timesteps); ax.set_xticklabels(["20k", "100k"])
ax.set_xlabel("Training timesteps (log scale)")
ax.set_ylabel("Implementation shortfall (bps)"); ax.set_ylim(4.9, 5.2)
ax.set_title("Training-length ablation - IS is flat from 20k->100k\n"
             "the null is not an undertraining artifact (plateau)",
             fontsize=12, loc="left")
ax.legend(loc="upper right", frameon=False, fontsize=9)
fig.tight_layout()
fig.savefig("figures/training_ablation.png", bbox_inches="tight")
print("wrote figures/training_ablation.png")
