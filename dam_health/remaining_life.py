"""
remaining_life.py - scenario estimate of remaining useful life (RUL) of the dam section.

Limit state: sliding on the base, IS 6512 (1984), reservoir full (load combination B)
    F = [ (W - U) tan(phi) / F_phi + c A / F_c ] / P,   F_phi = 1.5, F_c = 3.6
RUL is the first year in which F falls below 1.0, i.e. the design margin of the code is
used up. It is NOT a prediction of collapse.

10,000 Monte Carlo runs vary strength, density and the yearly loss rates. THE LOSS RATES AND
STRENGTHS ARE ASSUMED: no material tests or drain records are available. Replace RATES and
START with measured values before using any number for a real dam.
"""
import numpy as np
import pandas as pd

from dam_response import BASE_EL, SEC
from features import OUT

N, HORIZON = 10_000, 150
G = 9.81
H = 108.0 - BASE_EL                 # normal reservoir level, published operating range 90-108 m
TAIL = 50.0 - BASE_EL               # lowest tailwater in the readings
F_PHI, F_C = 1.5, 3.6
X_DRAIN = 8.0                       # drains 8 m from the upstream face, assumed

START = {                           # mean, standard deviation
    "tan_phi": (1.0, 0.10), "cohesion": (700.0, 175.0), "density": (2.4, 0.03), "drain": (0.67, 0.05)}
RATES = {                           # low, most likely, high; fraction lost per year
    "tan_phi": (0.0, 0.001, 0.002), "cohesion": (0.002, 0.005, 0.015), "drain": (0.01, 0.03, 0.06)}


def uplift(eff):
    """Uplift force, kN/m. eff = 0 linear pressure; eff = 2/3 is the IS 6512 rule for working drains."""
    dh = H - TAIL
    linear_at_drain = TAIL + dh * (1 - X_DRAIN / SEC.base)
    hd = np.minimum(TAIL + (1 - eff) * dh, linear_at_drain)
    return G * (0.5 * (H + hd) * X_DRAIN + 0.5 * (hd + TAIL) * (SEC.base - X_DRAIN))


def safety(tan_phi, c, rho, eff):
    area = SEC.crest * SEC.height + 0.5 * (SEC.base - SEC.crest) * SEC.y_break
    W = area * rho * G
    P = G * (H**2 - TAIL**2) / 2
    return ((W - uplift(eff)) * tan_phi / F_PHI + c * SEC.base / F_C) / P


def simulate(clean_every=None, seed=0):
    rng = np.random.default_rng(seed)
    s = {k: np.clip(rng.normal(m, sd, N), 0.05 * m, None) for k, (m, sd) in START.items()}
    r = {k: rng.triangular(*v, N) for k, v in RATES.items()}
    t = np.arange(HORIZON + 1)[:, None]
    since_clean = t % clean_every if clean_every else t
    F = safety(s["tan_phi"] * (1 - r["tan_phi"]) ** t, s["cohesion"] * (1 - r["cohesion"]) ** t, s["density"],
               np.clip(s["drain"], 0, 0.9) * (1 - r["drain"]) ** since_clean)
    below = F < 1
    life = np.where(below.any(0), below.argmax(0), HORIZON + 1)
    return F, life, {**{f"start {k}": v for k, v in s.items()}, **{f"loss {k}": v for k, v in r.items()}}


def main():
    rows, curves = [], {}
    for name, clean in (("no drain cleaning", None), ("drains cleaned every 10 years", 10)):
        F, life, x = simulate(clean)
        q = np.percentile(life, [5, 25, 50])
        rows.append([name, F[0].mean(), *q, *[(life <= y).mean() for y in (25, 50, 100)]])
        curves[name + " median"], curves[name + " p5"] = np.median(F, 1), np.percentile(F, 5, 1)
        if clean is None:
            sens = pd.Series({k: pd.Series(v).corr(pd.Series(np.minimum(life, HORIZON + 1)), method="spearman") for k, v in x.items()})
            sens.sort_values(key=abs, ascending=False).round(3).to_csv(OUT / "rul_sensitivity.csv", header=["rank_correlation"])
    r = pd.DataFrame(rows, columns=["scenario", "mean_F_today", "RUL_p5", "RUL_p25", "RUL_median", "P_25y", "P_50y", "P_100y"])
    r.round(3).to_csv(OUT / "rul_summary.csv", index=False)
    pd.DataFrame(curves).round(4).to_csv(OUT / "rul_curves.csv", index_label="year")
    print(r.round(3).to_string(index=False), f"\n(RUL {HORIZON + 1} means later than {HORIZON} years)\n")
    print(sens.sort_values(key=abs, ascending=False).round(2))


if __name__ == "__main__":
    main()
