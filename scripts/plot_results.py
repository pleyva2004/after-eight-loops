"""Draw the README figure from the held-out full-vocabulary scores."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
ink, muted, grid = "#132940", "#495f72", "#dce5ea"
blue, green, orange = "#2859aa", "#06776b", "#b64c28"


def main():
    with (ROOT / "outputs/P5/forecast_by_depth.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    scores = [r for r in rows if r["measure"] == "full-vocabulary top-1 accuracy"]
    counts = {r["measure"].split(": ")[1]: int(r["events"])
              for r in rows if r["measure"].startswith("full-vocabulary top-1: ")}
    assert sum(counts.values()) == int(scores[0]["n"])
    y = [float(r["value"]) for r in scores]
    error = [[float(r["value"]) - float(r["ci_low"]) for r in scores],
             [float(r["ci_high"]) - float(r["value"]) for r in scores]]

    fig, (a, b) = plt.subplots(1, 2, figsize=(11.8, 4.3), width_ratios=[1.2, 1])
    fig.subplots_adjust(left=.075, right=.96, top=.80, bottom=.245, wspace=.24)
    for ax in (a, b):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelcolor=muted, pad=7, labelsize=11)
        ax.set_axisbelow(True)
    title = dict(loc="left", color=ink, fontsize=15, fontweight="bold", pad=18)
    a.set_title("Top-1 accuracy by loop", **title)
    a.set_ylim(.3, 1.045)
    a.set_yticks([.4, .6, .8, 1])
    a.yaxis.set_major_formatter(PercentFormatter(1, 0))
    a.grid(axis="y", color=grid)
    x = range(len(scores))
    a.set_xticks(x, [r["depth"] for r in scores])
    a.set_xlim(-.86, len(scores) - .14)
    a.errorbar(x, y, yerr=error, fmt="o-", color=blue, ms=8, lw=2.4,
               ecolor="#8da9d2", elinewidth=1.8, capsize=5, capthick=1.8)
    offsets = [(-9, 0), (-9, 4), (-9, -10), (-9, 10), (9, 0)]
    for i, (value, offset) in enumerate(zip(y, offsets, strict=True)):
        a.annotate(f"{value:.1%}", (i, value), xytext=offset,
                   textcoords="offset points", color=ink,
                   ha="left" if offset[0] > 0 else "right", va="center",
                   fontsize=10.5, fontweight="bold",
                   bbox=dict(facecolor="white", edgecolor="none", pad=.3))

    b.set_title("What changed from loop 8 to 32?", **title)
    b.set_xlim(0, 1.2 * max(counts["corrected"], counts["regressed"]))
    b.set_ylim(-.65, 1.83)
    b.set_xticks([])
    b.set_yticks([])
    for i, key, label, color in [(1, "corrected", "Wrong → correct", green),
                                 (0, "regressed", "Correct → wrong", orange)]:
        n = counts[key]
        b.barh(i, n, height=.32, color=color)
        b.text(0, i + .27, label, color=ink, fontsize=12, va="bottom")
        b.text(n + .7, i, str(n), fontsize=15, fontweight="bold", color=color, va="center")
    b.text(0, -.58, f'{counts["unchanged right"]} stayed correct  ·  '
           f'{counts["unchanged wrong"]} stayed wrong', fontsize=11, color=muted)
    fig.text(.075, .055, f'Huginn-0125   /   {scores[0]["n"]} held-out runs   /   '
             'Full vocabulary   /   Whiskers show 95% bootstrap intervals by template family',
             color=muted, fontsize=10)
    fig.savefig(ROOT / "paper/loop-results.png", dpi=180, facecolor="white")


if __name__ == "__main__":
    main()
