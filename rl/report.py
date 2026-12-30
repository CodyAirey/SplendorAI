"""
Charts for docs/training/README.md:   python -m rl.report v2 v1 exploit_copy exploit_fresh
(main run, the run that was stopped, and the two exploiters). Run rl.analyse and rl.ablate first.
"""
import csv
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rl.train import RUNS

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "training")
BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#bbbbbb", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .8,
                     "axes.axisbelow": True, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "lines.linewidth": 2, "lines.solid_capstyle": "round", "legend.frameon": False})


def log(run):
    with open(os.path.join(RUNS, run, "log.csv"), newline="") as f:
        return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]


def games_axis(ax):
    ax.set_xscale("log")
    ax.set_xticks([3e3, 1e4, 1e5, 1e6, 3e6], ["3k", "10k", "100k", "1M", "3M"])
    ax.minorticks_off()
    ax.set_xlabel("games played (log scale)")


def end_label(ax, x, y, s, dy=0):
    ax.annotate(s, (x[-1], y[-1]), xytext=(7, dy), textcoords="offset points", va="center", fontsize=9, annotation_clip=False)


def lines(ax, x, series, pct=False, labels=True):
    for (name, y, colour) in series:
        ax.plot(x, y, color=colour, label=name)
    if len(series) > 1:
        ax.legend(fontsize=9)
    if pct:
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, 0))


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=130, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def main():
    main_run, bad_run, *exploiters = sys.argv[1:]
    os.makedirs(OUT, exist_ok=True)
    good, bad = log(main_run), log(bad_run)
    x, xb = [r["games"] for r in good], [r["games"] for r in bad]
    with open(os.path.join(RUNS, main_run, "analysis.json")) as f:
        an = json.load(f)
    gx = an["games"]

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    lines(ax[0], x, [("Training loss", [r["loss"] for r in good], BLUE)])
    ax[0].set_title("Training loss (cross-entropy)")
    for a, key, title in ((ax[1], "brier", "Error predicting the winner, on new games"), (ax[2], "bias", "Overconfidence: predicted minus actual wins")):
        a.plot(x, [r[key] for r in good], color=BLUE, label="Final run")
        a.plot(xb, [r[key] for r in bad], color=ORANGE, marker="o", ms=4, label="Stopped run")
        a.plot(xb[-1], bad[-1][key], "X", color=ORANGE, ms=11, mec="white")
        a.set_title(title)
        a.legend(fontsize=9)
    ax[2].axhline(0, color=MUTED, lw=1)
    ax[2].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, 0))
    for a in ax:
        games_axis(a)
    save(fig, "loss.png")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for n, c, dy in ((2, BLUE, 0), (3, ORANGE, 4), (4, AQUA, -6)):
        y = [r[f"vs_rules_{n}p"] for r in good]
        ax[0].plot(x, y, color=c, label=f"{n} players (even = {1 / n:.0%})")
        end_label(ax[0], x, y, f"{y[-1]:.0%}", dy)
    ax[0].legend(fontsize=9)
    ax[0].set_title("Win rate against the hand-written bot")
    ax[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, 0))
    ax[0].set_ylim(0, 1.02)
    ax[1].plot(gx, an["elo"], color=BLUE, marker="o", ms=6)
    ax[1].set_title("Strength (Elo) from a round robin of snapshots")
    end_label(ax[1], gx, an["elo"], f"{an['elo'][-1]:.0f}")
    for a in ax:
        games_axis(a)
    save(fig, "strength.png")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for a, n in zip(ax, ("2", "4")):
        h = an["habits"][n]
        for key, name, c in (("style_nobles", "2+ nobles", BLUE), ("style_big", "2+ level 3 cards, no nobles", ORANGE), ("style_rush", "12 cards or fewer", AQUA)):
            a.plot(gx, [v[key] for v in h], color=c, marker="o", ms=5, label=name)
        a.set_title(f"How {n}-player games are won")
        a.set_ylim(0, 1.02)
        a.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, 0))
        games_axis(a)
    ax[0].set_ylabel("share of winners (styles can overlap)")
    ax[0].legend(fontsize=9)
    save(fig, "strategy.png")

    fig, ax = plt.subplots(1, 4, figsize=(14, 3.5))
    for a, key, title in zip(ax, ("returned", "first_buy", "no_gold_reserve", "buy_reserved"),
                             ("Tokens handed back", "Round of first purchase", "Reserves with no gold left", "Reserved cards later bought")):
        for n, c in (("2", BLUE), ("4", AQUA)):
            a.plot(gx, [v[key] for v in an["habits"][n]], color=c, marker="o", ms=4, label=f"{n} players")
        a.set_title(title)
        a.set_ylim(bottom=0)
        games_axis(a)
    ax[0].set_ylabel("per player, per game")
    ax[0].legend(fontsize=9)
    save(fig, "habits.png")

    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls=(0, (4, 3)), label="Perfect")
    for n, c in (("2p", BLUE), ("4p", AQUA)):
        p = an[f"calibration_{n}"]
        ax.plot([q[0] for q in p], [q[1] for q in p], color=c, marker="o", ms=6, label=f"{n[0]} players")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, 0))
    ax.set(title="Predicted against actual win rate", xlabel="network's estimate", ylabel="how often it then won")
    ax.legend(fontsize=9)
    save(fig, "calibration.png")

    with open(glob.glob(os.path.join(RUNS, main_run, "*_ablation.json"))[0]) as f:
        ab = json.load(f)
    names = list(ab["results"])[::-1]
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
    for a, n in zip(ax, (2, 4)):
        d = [ab["results"][k][str(n)] - 1 / n for k in names]
        err = 1.96 * (1 / n * (1 - 1 / n) / ab["games"]) ** .5
        a.axvspan(-err, err, color="#eeeeee", zorder=0)
        a.barh(names, d, height=.5, color=BLUE)
        a.axvline(0, color=MUTED, lw=1)
        for i, v in enumerate(d):
            a.annotate(f"{v:+.1%}", (min(v, 0), i), xytext=(-5, 0), textcoords="offset points", ha="right", va="center", fontsize=9)
        a.set_xlim(-.32, .06)
        a.set_title(f"Change in win rate, {n} players")
        a.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, 0))
        a.grid(axis="y", visible=False)
    ax[0].set_ylabel("Forbidden from...")
    save(fig, "ablation.png")

    if exploiters:
        fig, ax = plt.subplots(figsize=(6.4, 4))
        for run, name, c in zip(exploiters, ("Started as a copy of Hard", "Started from nothing"), (BLUE, ORANGE)):
            r = log(run)
            ax.plot([q["minutes"] for q in r], [q["vs_past"] for q in r], color=c, marker="o", ms=5, label=name)
        ax.axhline(.5, color=MUTED, lw=1, ls=(0, (4, 3)))
        ax.annotate("even with Hard", (0, .5), xytext=(2, 4), textcoords="offset points", fontsize=9, color=MUTED)
        ax.set(title="Exploiters' win rate against the frozen Hard AI", xlabel="minutes trained only to beat Hard", ylim=(0, .75), xlim=(0, None))
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, 0))
        ax.legend(fontsize=9)
        save(fig, "exploiters.png")
    print("wrote", sorted(os.listdir(OUT)))


if __name__ == "__main__":
    main()
