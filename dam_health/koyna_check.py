"""
koyna_check.py - check the finite element code before using it.

1. Natural frequencies of Koyna Dam (103 m, India) against two published models:
   the Abaqus Example Problems Manual (2.1.15) and Chopra & Chakrabarti (1973).
2. Base reactions under self-weight and water against hand calculation.
3. Vertical stress at mid-height against the gravity method (beam formula).
"""
from pathlib import Path

import numpy as np
import pandas as pd

from fem import RHO_G, DamModel, Material, Section

OUT = Path(__file__).resolve().parent / "results"
KOYNA = Section(height=103.0, crest=14.8, y_break=66.5, w_break=19.25, base=70.0)
CONCRETE = Material(E=31027e3, nu=0.15, rho=2.643)
ABAQUS = [18.86, 49.97, 68.16, 98.27]
CHOPRA = [19.27, 51.50, 67.56, 99.73]


def main():
    rows = []
    for nx, ny in ((6, 16), (12, 32), (20, 56)):
        m = DamModel(KOYNA, CONCRETE, nx=nx, ny=ny, plane="stress")
        rows.append([f"{nx}x{ny}", m.mesh.t.shape[1], *m.frequencies()])
    f = pd.DataFrame(rows, columns=["mesh", "elements", "mode1", "mode2", "mode3", "mode4"])
    print("Mesh convergence, rad/s\n", f.round(2).to_string(index=False))
    fine = np.array(rows[-1][2:], float)
    t = pd.DataFrame({"mode": [1, 2, 3, 4], "this_model": fine, "abaqus": ABAQUS, "chopra_1973": CHOPRA})
    t["diff_abaqus_pct"] = 100 * (t.this_model / t.abaqus - 1)
    t["diff_chopra_pct"] = 100 * (t.this_model / t.chopra_1973 - 1)
    t.round(2).to_csv(OUT / "koyna_frequencies.csv", index=False)
    print("\n", t.round(2).to_string(index=False))

    depth = 91.75
    g, w = m.weight(), m.upstream_water(depth)
    R = m.K @ m.solve(g + w) - (g + w)
    ux, uy = (m.vb.get_dofs(lambda x: x[1] < 1e-6).all(c) for c in ("u^1", "u^2"))
    area = 0.5 * (KOYNA.base + KOYNA.w_break) * KOYNA.y_break + 0.5 * (KOYNA.w_break + KOYNA.crest) * (KOYNA.height - KOYNA.y_break)
    print(f"\nHorizontal reaction {-R[ux].sum():.1f} kN/m, hand {RHO_G * depth**2 / 2:.1f}")
    print(f"Vertical reaction   {R[uy].sum():.1f} kN/m, hand {area * CONCRETE.rho * 9.81:.1f}")

    # mid-height section: axial force and moment from the loads above, beam formula at the faces
    y0 = 33.25
    ys = np.linspace(y0, KOYNA.height, 20001)
    b = KOYNA.width(ys)
    wt = b * CONCRETE.rho * 9.81
    N, B = np.trapezoid(wt, ys), KOYNA.width(y0)
    M = np.trapezoid(wt * (b / 2 - B / 2), ys) + RHO_G * (depth - y0) ** 3 / 6      # positive compresses the toe
    beam = {"upstream": -(N / B - 6 * M / B**2), "downstream": -(N / B + 6 * M / B**2)}
    (sxx, syy, sxy), X = m.stress(m.solve(g + w))
    near = np.abs(X[1] - y0) < 1.0
    c = np.polyfit(X[0][near], syy[near], 1)
    print(f"Vertical stress at y = {y0} m, kPa (tension +): finite elements "
          f"{np.polyval(c, 0):.0f} / {np.polyval(c, B):.0f}, gravity method {beam['upstream']:.0f} / {beam['downstream']:.0f} (upstream / downstream)")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    main()
