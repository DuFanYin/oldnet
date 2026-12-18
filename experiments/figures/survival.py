"""The odds of completing when nodes are killed at once, as survival-odds computes them exactly (survival_odds.svg)."""
import subprocess

import matplotlib.pyplot as plt

from emulator import ROOT, git_version
from experiments import BUILD
from experiments.figures.style import INK2, MARK, S, end_labels, footer, save

STAGES, P = 14, 16      # the layout: 224 shards
STORES = (3, 5, 8)      # shards a node stores


def numbers(mode, N, c, args):
    """survival-odds --odds or --most for N nodes each storing c shards: {argument: the number it gives}"""
    out = subprocess.run([str(BUILD / "survival-odds"), "--stages", str(STAGES), "--P", str(P), mode, str(N), str(c),
                          *map(str, args)], capture_output=True, text=True, check=True).stdout
    return {float(a): float(v) for a, v in (line.split() for line in out.splitlines())}


def fig_survival_odds():
    S_ = STAGES * P
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    ax = axes[0]
    for color, N in zip(S, (256, 512, 1024, 2048), strict=True):
        ks = sorted({round(N * i / 100) for i in range(0, 100)})
        odds = numbers("--odds", N, 5, ks)
        ax.plot([100 * k / N for k in ks], [odds[k] for k in ks], color=color)
        ax.annotate(f"{N}", (100 * (1 - S_ / N), 0), xytext=(2, 6), textcoords="offset points", fontsize=9,
                    color=color)
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("% of the nodes killed at once")
    ax.set_ylabel("odds the requests can be completed")
    ax.set_title("Each node storing 5 shards: 256, 512, 1024, 2048 nodes")
    ax = axes[1]
    Ns = [256, 320, 384, 448, 512, 640, 768, 896, 1024, 1280, 1536, 2048, 2560, 3072, 4096]
    ax.plot(Ns, [100 * (1 - S_ / N) for N in Ns], color=INK2, lw=1.2, ls="--")
    items = [(Ns[-1], 100 * (1 - S_ / Ns[-1]), "every node left is needed")]
    for color, c in zip(S, STORES, strict=False):
        ys = [100 * numbers("--most", N, c, [0.9])[0.9] / N for N in Ns]
        ax.plot(Ns, ys, color=color, **MARK)
        items.append((Ns[-1], ys[-1], f"{c} shards a node"))
    ax.set_xscale("log", base=2)
    ax.set_xticks([256, 512, 1024, 2048, 4096])
    ax.set_xticklabels(["256", "512", "1024", "2048", "4096"])
    ax.minorticks_off()
    ax.set_ylim(0, 100)
    ax.set_xlabel("nodes")
    ax.set_ylabel("% that can be killed, 90% odds")
    ax.set_title("More nodes: a larger fraction can be killed")
    end_labels(ax, items)
    footer(fig, f"computed, survival-odds (S = {S_} shards, ring storage; {git_version(ROOT)})")
    fig.tight_layout()
    save(fig, "survival_odds")
