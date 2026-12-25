"""
dam_response.py - physics-only crest settlement of an 85.83 m concrete gravity dam, day by day.

The section has the height and crest elevation published for Wuqiangxi Dam. The real
cross-section, concrete and rock data are not public, so the other values below are assumed.
Nothing here is fitted to the displacement readings.

Water:        settlement for every reservoir and tailwater level, from the finite element model.
Temperature:  heat flow through the concrete, driven by daily air temperature and reservoir
              level, turned into settlement by the same model.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse.linalg import splu

from fem import DamModel, Material, Section

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from dam_model import load_xls                      # noqa: E402

OUT = HERE / "results"
CREST_EL, HEIGHT = 117.5, 85.83                     # published
BASE_EL = CREST_EL - HEIGHT
SEC = Section(height=HEIGHT, crest=12.0, y_break=70.0, w_break=12.0, base=65.0)   # assumed
CONCRETE = Material(E=25e6, nu=0.167, rho=2.4, alpha=1e-5, diff=0.09)             # assumed
ROCK = Material(E=20e6, nu=0.25, rho=0.0, alpha=0.8e-5, diff=0.09)                # assumed


def series(name, days):
    d = load_xls(HERE.parent / f"{name}.xls")
    s = pd.Series(pd.to_numeric(d.value).values, d.date)
    return s.reindex(s.index.union(days)).interpolate("time").reindex(days).ffill().bfill()


def drivers():
    days = pd.date_range("2006-01-01", "2020-12-31", freq="D")
    return pd.DataFrame({"T": series("temperature", days), "H": series("water_level_upstream", days),
                         "h": series("water_level_downstream", days)})


def water_temperature(depth, doy, Tm, Ta, phase):
    """Reservoir temperature by depth and season (Zhu Bofang's formula); 2 degC is added at the surface."""
    c = (7.0 - (Tm + 2) * np.exp(-0.04 * 60)) / (1 - np.exp(-0.04 * 60))    # 7 degC at 60 m, assumed
    mean = c + (Tm + 2 - c) * np.exp(-0.04 * depth)
    lag = (2.15 - 1.30 * np.exp(-0.085 * depth)) * 30.4
    return mean + Ta * np.exp(-0.018 * depth) * np.cos(2 * np.pi * (doy - phase - lag) / 365.25)


def main(spinup_years=12):
    m = DamModel(SEC, CONCRETE, ROCK, nx=14, ny=26, grade=1.6)
    z = m.crest_settlement_functional()
    d = drivers()

    # water: response at every level, then read off each day's level
    H = np.arange(88.0, 112.5, 1.0)
    h = np.arange(48.0, 66.5, 1.0)
    uH = np.array([z @ m.upstream_water(v - BASE_EL) for v in H]) * 1000
    uh = np.array([z @ m.downstream_water(v - BASE_EL) for v in h]) * 1000
    d["fem_up"] = np.interp(d.H, H, uH)
    d["fem_down"] = np.interp(d.h, h, uh)

    # temperature: implicit heat flow, one step a day
    g = (z @ m.thermal_load_matrix()) * 1000                    # mm of crest settlement per degC at each node
    K, C = m.heat_matrices()
    X = m.tb.doflocs
    y0, L, R = X[1].min(), X[0].min(), X[0].max()
    face_up = (np.abs(X[0]) < 1e-6) & (X[1] >= 0)
    face_dn = (np.abs(X[0] - m.sec.width(X[1])) < 1e-4) & (X[1] >= 0)
    top = X[1] > HEIGHT - 1e-6
    rock_up, rock_dn = (np.abs(X[1]) < 1e-6) & (X[0] < 0), (np.abs(X[1]) < 1e-6) & (X[0] > SEC.base)
    D = np.where(face_up | face_dn | top | rock_up | rock_dn)[0]
    I = np.setdiff1d(np.arange(m.tb.N), D)
    A = (C + K).tocsc()
    lu, AID, CI = splu(A[I][:, I]), A[I][:, D], C[I].tocsr()

    t = 2 * np.pi * d.index.day_of_year / 365.25
    F = np.c_[np.ones(len(d)), np.cos(t), np.sin(t)]
    Tm, a, b = np.linalg.lstsq(F, d["T"].values, rcond=None)[0]
    Ta, phase = np.hypot(a, b), np.arctan2(b, a) * 365.25 / (2 * np.pi)
    xD, yD = X[0][D], X[1][D]
    wet_up_side = (np.abs(xD) < 1e-6) | (xD < 0)

    def boundary(air, Hu, hd, doy):
        level = np.where(wet_up_side, Hu, hd) - BASE_EL
        depth = np.maximum(level - yD, 0)
        return np.where(level > yD, water_temperature(depth, doy, Tm, Ta, phase), air)

    pre = pd.date_range(end="2005-12-31", periods=365 * spinup_years)
    T = np.full(m.tb.N, Tm)
    seas = Tm + Ta * np.cos(2 * np.pi * (pre.day_of_year - phase) / 365.25)
    drive = [(s, d.H.mean(), d.h.mean(), q) for s, q in zip(seas, pre.day_of_year)]
    drive += list(zip(d["T"], d.H, d.h, d.index.day_of_year))
    out = np.empty(len(drive))
    for i, row in enumerate(drive):
        TD = boundary(*row)
        rhs = CI @ T - AID @ TD
        T[I], T[D] = lu.solve(rhs), TD
        out[i] = g @ (T - Tm)
    d["fem_thermal"] = out[len(pre):]

    OUT.mkdir(exist_ok=True)
    d.round(4).to_csv(OUT / "fem_daily.csv", index_label="date")

    # full-reservoir stress check
    (sxx, syy, sxy), Xq = m.stress(m.solve(m.weight() + m.upstream_water(108 - BASE_EL)))
    row = (Xq[1] > 0) & (Xq[1] < 4)
    c = np.polyfit(Xq[0][row], syy[row], 1)
    print(f"{m.mesh.t.shape[1]} elements, {m.vb.N} unknowns; air mean {Tm:.1f} degC, amplitude {Ta:.1f}")
    print("Vertical stress near the base, self-weight + reservoir at 108 m, kPa: "
          f"upstream {np.polyval(c, 0):.0f}, downstream {np.polyval(c, SEC.base):.0f}")
    print(f"Settlement range, mm: upstream water {np.ptp(d.fem_up):.2f}, tailwater {np.ptp(d.fem_down):.2f}, temperature {np.ptp(d.fem_thermal):.2f}")
    total = d.fem_up + d.fem_down + d.fem_thermal
    rows = []
    for p in ["J23", "J33", "J35", "J37", "J39"]:
        y = load_xls(HERE.parent / f"{p}.xls").set_index("date").value.astype(float)
        j = pd.concat([y, total], axis=1, join="inner").dropna().values
        rows.append([p, len(j), np.corrcoef(j.T)[0, 1], np.ptp(np.percentile(j[:, 0], [5, 95])), np.ptp(np.percentile(j[:, 1], [5, 95]))])
    r = pd.DataFrame(rows, columns=["point", "days", "correlation", "measured_range_mm", "model_range_mm"])
    r.round(3).to_csv(OUT / "fem_vs_measured.csv", index=False)
    print(r.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
