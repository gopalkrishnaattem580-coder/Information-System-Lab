"""figures.py - the README figures, drawn from the files in results/."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.tri import Triangulation

from dam_response import BASE_EL, CONCRETE, ROCK, SEC
from features import OUT
from fem import DamModel

BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID, BG = "#0b0b0b", "#52514e", "#e1e0d9", "#fcfcfb"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": BG, "axes.facecolor": BG, "axes.titlelocation": "left",
                     "axes.titlesize": 11, "axes.titleweight": "bold", "lines.linewidth": 2})


def save(fig, name):
    fig.savefig(OUT / name, dpi=160, bbox_inches="tight")
    plt.close(fig)


def dam_section():
    m = DamModel(SEC, CONCRETE, ROCK, nx=14, ny=26, grade=1.6)
    u = m.solve(m.weight() + m.upstream_water(108 - BASE_EL) + m.downstream_water(52 - BASE_EL))
    s, X = m.stress(u)
    inside = X[1] > 0
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.6), layout="constrained")
    P, T = m.mesh.p, m.mesh.t
    for a in ax:
        a.set_aspect("equal")
        a.set(xlim=(-45, 110), ylim=(-45, 95), xlabel="Distance downstream (m)")
    ax[0].set_ylabel("Height above base (m)")
    q = P[:, np.r_[T, T[:1]]]
    ax[0].plot(q[0], q[1], color=BLUE, lw=0.5)
    ax[0].fill_between([-45, 0], 0, 108 - BASE_EL, color=BLUE, alpha=0.12, lw=0)
    ax[0].text(-42, 80, "Water at 108 m", color=MUTED, fontsize=9)
    ax[0].set_title(f"Mesh: {T.shape[1]} quadratic elements")
    x, y, v = X[0][inside], X[1][inside], -s[1][inside] / 1000
    tri = Triangulation(x, y)
    mx, my = x[tri.triangles].mean(1), y[tri.triangles].mean(1)
    tri.set_mask(mx > SEC.width(my))
    c = ax[1].tricontourf(tri, np.clip(v, 0, 1.99), levels=np.arange(0, 2.01, 0.25), cmap="Blues")
    ax[1].plot([0, 0, SEC.crest, SEC.w_break, SEC.base, 0], [0, SEC.height, SEC.height, SEC.y_break, 0, 0], color=MUTED, lw=1)
    ax[1].set_title("Vertical compression, reservoir at 108 m (MPa)")
    fig.colorbar(c, ax=ax[1], shrink=0.8).outline.set_visible(False)
    save(fig, "dam_section.png")


def forecast(p="J33"):
    d = pd.read_csv(OUT / f"forecast_{p}.csv", parse_dates=["date"]).set_index("date")
    d = d.reindex(pd.date_range(d.index[0], d.index[-1]))
    fig, ax = plt.subplots(figsize=(9.5, 3.8))
    for c, col, n, w in (("measured", INK, "Measured", 1.2), ("fixed", ORANGE, "Trained once, to 2017", 1.6),
                         ("updated_offset", BLUE, "Updated every month", 1.8)):
        ax.plot(d.index, d[c], color=col, lw=w, label=n)
    ax.set_title(f"Crest settlement at {p}, 2018-2020 (not used for the first training)")
    ax.set_ylabel("Settlement (mm)")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    save(fig, "forecast.png")


def alarms():
    s = pd.read_csv(OUT / "alarm_summary.csv").set_index("rule")
    names = {"fixed limit": "Fixed limit", "model limit": "Model limit", "model + filter": "Model + filter",
             "neighbours + filter": "Model + filter\n+ neighbours"}
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 2.9), sharey=True)
    for a, v, t, f in ((ax[0], s["step 3 mm"] * 100, "Added 3 mm faults found within 30 days (%)", "{:.0f}%"),
                       (ax[1], s["alarms_per_year"], "Alarms per point per year without a fault", "{:.1f}")):
        a.barh([names[i] for i in s.index], v, color=BLUE, height=0.55)
        for i, x in enumerate(v):
            a.text(x + v.max() * 0.02, i, f.format(x), va="center")
        a.set_title(t, fontsize=10)
        a.set_xticks([])
        a.spines[["bottom"]].set_visible(False)
        a.tick_params(left=False)
        a.set_xlim(0, v.max() * 1.15)
    ax[0].invert_yaxis()
    fig.tight_layout(w_pad=3)
    save(fig, "alarms.png")


def remaining_life():
    c = pd.read_csv(OUT / "rul_curves.csv").set_index("year")
    fig, ax = plt.subplots(figsize=(9.5, 3.6))
    for n, col in (("drains cleaned every 10 years", BLUE), ("no drain cleaning", ORANGE)):
        ax.plot(c.index, c[n + " median"], color=col, label=f"{n.capitalize()}: median")
        ax.plot(c.index, c[n + " p5"], color=col, ls=(0, (4, 2)), lw=1.5, label=f"{n.capitalize()}: worst 5%")
    ax.axhline(1, color=MUTED, lw=1)
    ax.text(2, 1.02, "IS 6512 minimum", color=MUTED, fontsize=9)
    ax.set(title="Sliding safety over time, with ASSUMED strength and loss rates", xlabel="Years from now",
           ylabel="Safety factor F", xlim=(0, 150))
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=9)
    save(fig, "remaining_life.png")


if __name__ == "__main__":
    dam_section()
    forecast()
    alarms()
    remaining_life()
