"""Figures for phase P2: one multi-page vector PDF."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D

# Okabe-Ito colours, readable on white
BLUE, ORANGE, GREEN, PINK, GREY = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#8c8c8c"
AXIS_COLORS = [BLUE, ORANGE, GREEN, PINK]
AXIS_STYLES = ["-", "--", "-.", ":"]
PAGE = (8.5, 11)

plt.rcParams.update({"font.size": 11, "axes.titlesize": 11, "axes.grid": True,
                     "grid.alpha": 0.3, "legend.fontsize": 9, "figure.facecolor": "white",
                     "axes.facecolor": "white", "pdf.fonttype": 42})


def phase_page(pdf, name, W, starts, traj, sets):
    quarter = name == "quarter_turn"
    fig, ax = plt.subplots(figsize=(8.5, 9))
    stride = 4 if quarter else 1
    for sid, h0 in starts:
        s = traj[sid]
        axis = sid.startswith("axis")
        for r in range(stride):
            ax.plot(s[r::stride, 0], s[r::stride, 1], color=ORANGE if axis else GREY,
                    lw=1.2 if axis else 0.6, alpha=0.9 if axis else 0.55, zorder=3 if axis else 1)
        ax.plot(s[:, 0], s[:, 1], ".", color=ORANGE if axis else GREY, ms=2.5, zorder=2)
    g = np.array([h for sid, h in starts if sid.startswith("grid")])
    a = np.array([h for sid, h in starts if sid.startswith("axis")])
    ax.plot(g[:, 0], g[:, 1], "o", mfc="none", mec=BLUE, ms=5, zorder=4)
    ax.plot(a[:, 0], a[:, 1], "s", color=ORANGE, ms=5, zorder=5)
    handles = [Line2D([], [], marker="o", ls="", mfc="none", mec=BLUE, label="grid starts"),
               Line2D([], [], marker="s", ls="", color=ORANGE, label="axis starts (near 0)"),
               Line2D([], [], color=GREY, label="trajectory from a grid start"),
               Line2D([], [], color=ORANGE, label="trajectory from an axis start")]
    marks = {"origin": ("*", "black", 14), "axis cycle": ("D", PINK, 9),
             "corner cycle": ("X", GREEN, 11)}
    for key, pts in sets.items():
        mk, col, ms = marks[key]
        label = "origin (fixed point)" if key == "origin" else f"{key} (period {len(pts)})"
        if quarter and key == "origin":
            label += ", repelling"
        elif key == "axis cycle":
            label += ", saddle"
        elif key == "corner cycle":
            label += ", attracting"
        ax.plot(pts[:, 0], pts[:, 1], mk, color=col, ms=ms, mec="black", mew=0.6, zorder=6)
        handles.append(Line2D([], [], marker=mk, ls="", color=col, mec="black", ms=8, label=label))
    ax.set_xlabel(r"$h_1$")
    ax.set_ylabel(r"$h_2$")
    lim = max(1.0, 1.05 * max(np.abs(s).max() for s in traj.values()))
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    note = "lines join every 4th state; dots are all states" if quarter else "lines join successive states"
    ax.set_title(f"Phase portrait, {name}: W = [[{W[0,0]:g}, {W[0,1]:g}], [{W[1,0]:g}, {W[1,1]:g}]]\n"
                 f"all 85 starts, t = 0..200; {note}")
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2)
    # fixed margins: tight_layout clips the title and legend around an equal-aspect axes
    fig.subplots_adjust(left=0.12, right=0.96, top=0.93, bottom=0.2)
    pdf.savefig(fig)
    plt.close(fig)


def components_page(pdf, name, starts, traj, t_max=60):
    axis = [(sid, h) for sid, h in starts if sid.startswith("axis")]
    fig, axes = plt.subplots(4, 2, figsize=PAGE, sharex=True)
    t = np.arange(t_max + 1)
    for row, (sid, h0) in enumerate(axis):
        for c in range(2):
            ax = axes[row, c]
            ax.plot(t, traj[sid][:t_max + 1, c], color=AXIS_COLORS[row], marker=".", ms=4, lw=1)
            ax.set_ylabel(rf"$h_{c + 1}$")
            ax.set_title(f"{sid}: h0 = ({h0[0]:g}, {h0[1]:g}), component {c + 1}")
            ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 3))
    for c in range(2):
        axes[-1, c].set_xlabel("step t")
    fig.suptitle(f"Components against t from the four axis starts, {name}\n"
                 f"(first {t_max} of 200 steps)")
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def nonnormal_page(pdf, info, gain, starts):
    d = info["nonnormal"]
    n = np.arange(1, len(d["norms"]) + 1)
    rho = abs(d["eig"][0])
    fig, axes = plt.subplots(3, 1, figsize=PAGE)
    ax = axes[0]
    ax.semilogy(n, d["norms"], "o-", color=BLUE, ms=4, label=r"$\|W^n\|_2$")
    ax.semilogy(n, rho ** n, "s--", color=ORANGE, ms=4, label=rf"$|\lambda|^n$, $|\lambda|$ = {rho:g}")
    ax.semilogy(n, d["sv"][0] ** n, ":", color=GREEN, lw=2,
                label=rf"$\sigma_{{\max}}^n$, $\sigma_{{\max}}$ = {d['sv'][0]:.4f}")
    ax.axhline(1, color="black", lw=0.8)
    ax.set_ylim(1e-5, 1e4)
    ax.set_xlabel("power n")
    ax.set_ylabel("size (log)")
    ax.set_title(f"Powers of W: peak {d['peak']:.4f} at n = {d['peak_n']}")
    ax.legend()
    sub = gain[gain["matrix"] == "nonnormal"]
    for ax, log_scale in zip(axes[1:], (False, True)):
        for i, (sid, h0) in enumerate([s for s in starts if s[0].startswith("axis")]):
            g = sub[sub.start_id == sid]
            ax.plot(g.t, g.product_norm, ls=AXIS_STYLES[i], color=AXIS_COLORS[i],
                    label=f"{sid} product norm")
            ax.plot(g.t, g.measured_max_ratio, "o", mfc="none", mec=AXIS_COLORS[i], ms=3 + i,
                    label=f"{sid} measured")
        ax.set_xlabel("step t")
        ax.set_ylabel("gain")
        if log_scale:
            ax.set_yscale("log")
            ax.set_title("Same gain, log scale, t = 1..60")
        else:
            ax.set_xlim(0, 20)
            ax.set_title("Gain of a small change: Jacobian product vs perturbed run, t = 1..20")
            ax.legend(ncol=2)
    fig.suptitle("nonnormal: |eigenvalue| = 0.7 < 1, yet small changes are amplified first")
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def quarter_page(pdf, traj, sets, tol):
    fig, axes = plt.subplots(3, 1, figsize=PAGE, gridspec_kw={"height_ratios": [1.5, 1, 1]})
    ax = axes[0]
    for key, col, mk, ls in (("axis cycle", PINK, "D", "--"), ("corner cycle", GREEN, "X", "-")):
        pts = sets[key]
        closed = np.vstack([pts, pts[:1]])
        ax.plot(closed[:, 0], closed[:, 1], ls, color=col, lw=1)
        ax.plot(pts[:, 0], pts[:, 1], mk, color=col, ms=10, mec="black",
                label=f"{key} ({'saddle' if key == 'axis cycle' else 'attracting'}, period 4)")
        for i in range(4):
            # off the midpoint: the square's edge midpoints are the other cycle's points
            ax.annotate("", xy=0.68 * pts[i] + 0.32 * pts[(i + 1) % 4],
                        xytext=0.76 * pts[i] + 0.24 * pts[(i + 1) % 4],
                        arrowprops=dict(arrowstyle="->", color="black", lw=1))
    ax.plot(0, 0, "*", color="black", ms=14, label="origin (repelling)")
    ax.set_aspect("equal")
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_xlabel(r"$h_1$")
    ax.set_ylabel(r"$h_2$")
    ax.set_title("Periodic orbits and the order in which their points are visited\n(the connecting lines are not trajectories)")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    floor = 1e-17
    for ax, sid, desc in ((axes[1], "axis1", "axis1, h0 = (0.01, 0)"),
                          (axes[2], "grid60", "grid60, h0 = (0.45, 0.45)")):
        s = traj[sid]
        for k, col, ls in zip((1, 2, 3, 4), AXIS_COLORS, AXIS_STYLES):
            dist = np.linalg.norm(s[k:] - s[:-k], axis=1)
            ax.semilogy(np.arange(len(dist)), np.maximum(dist, floor), ls=ls, color=col,
                        lw=4.5 if k == 1 else 1.6, label=f"k = {k}")
        ax.axhline(tol, color="black", lw=0.8)
        ax.text(198, tol * 2, "tolerance 1e-10", ha="right", fontsize=8)
        ax.set_ylim(floor / 3, 10)
        ax.set_xlabel("step t")
        ax.set_ylabel(r"$|h_{t+k}-h_t|$")
        ax.set_title(f"Return distances, {desc} (values below 1e-17 drawn at 1e-17)")
        ax.legend(ncol=2, loc="lower left")
    fig.suptitle("quarter_turn: two period-4 orbits; only the 4-step return distance vanishes\n"
                 "(k = 1 and k = 3 distances coincide)")
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def quarter_gain_page(pdf, gain, starts):
    sub = gain[gain["matrix"] == "quarter_turn"]
    fig, ax = plt.subplots(figsize=(8.5, 6))
    for i, (sid, h0) in enumerate([s for s in starts if s[0].startswith("axis")]):
        g = sub[sub.start_id == sid]
        ax.semilogy(g.t, g.product_norm, ls=AXIS_STYLES[i], color=AXIS_COLORS[i],
                    label=f"{sid} product norm")
        ax.semilogy(g.t, g.measured_max_ratio, "o", mfc="none", mec=AXIS_COLORS[i], ms=3 + i,
                    label=f"{sid} measured")
    t = np.arange(1, int(sub.t.max()) + 1)
    ax.semilogy(t, 1.2 ** t, color="black", lw=0.8, label=r"$1.2^t$")
    ax.set_xlabel("step t")
    ax.set_ylabel("gain of a small change (log)")
    ax.set_title("quarter_turn, the four axis starts: the largest gain of a small change grows 1.2-fold per step\n"
                 "although the state itself settles on the axis cycle (the four curves coincide)")
    ax.legend(ncol=3)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def make_all(path, matrices, starts, traj, sets, info, gain, tol):
    with PdfPages(path, metadata={"CreationDate": None, "ModDate": None}) as pdf:
        for name, W in matrices.items():
            phase_page(pdf, name, W, starts, traj[name], sets[name])
            components_page(pdf, name, starts, traj[name])
        nonnormal_page(pdf, info, gain, starts)
        quarter_gain_page(pdf, gain, starts)
        quarter_page(pdf, traj["quarter_turn"], sets["quarter_turn"], tol)
