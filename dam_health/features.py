"""features.py - inputs and models shared by the forecast, alarm and remaining-life scripts."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from dam_model import load_xls                      # noqa: E402

OUT = HERE / "results"
POINTS = ["J23", "J33", "J35", "J37", "J39"]
FEM = ["fem_up", "fem_down", "fem_thermal"]
AIR = ["T", "T7", "T30", "T90", "T150"]
AGE = ["years", "log_age"]
POLY = ["H1", "H2", "H3", "h1", "h2", "h3"]
SEASON = ["sin_t", "cos_t"]
SETS = {
    "notebook inputs": POLY + SEASON + AGE,             # water level powers, sine/cosine season, age
    "+ air temperature": POLY + AIR + AGE,              # real temperature and its running means
    "+ FEM (hybrid)": FEM + AIR + AGE,                  # finite element results replace the powers
}
HYBRID = SETS["+ FEM (hybrid)"]


def inputs():
    f = pd.read_csv(OUT / "fem_daily.csv", parse_dates=["date"]).set_index("date")
    for k in (7, 30, 90, 150):
        f[f"T{k}"] = f["T"].rolling(k, min_periods=1).mean()
    t = (f.index - f.index[0]).days.values
    f["years"], f["log_age"] = t / 365.25, np.log1p(t / 100)
    f["sin_t"], f["cos_t"] = np.sin(2 * np.pi * t / 365.25), np.cos(2 * np.pi * t / 365.25)
    for i in (1, 2, 3):
        f[f"H{i}"], f[f"h{i}"] = ((f.H - 100) / 10) ** i, ((f.h - 52) / 3) ** i
    return f


def point_data(p, f=None):
    y = load_xls(HERE.parent / f"{p}.xls").set_index("date").value.astype(float).rename("y")
    return (inputs() if f is None else f).join(y, how="inner").dropna()


def model(seed=0):
    return XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.04, subsample=0.7, colsample_bytree=0.7,
                        min_child_weight=20, n_jobs=1, random_state=seed)


def rolling_forecast(d, cols, start, end, lead=30, seed=0):
    """Refit every month on readings that are at least `lead` days old, then predict that month."""
    out = []
    for m in pd.date_range(start, end, freq="MS"):
        te = d[(d.index >= m) & (d.index < m + pd.offsets.MonthBegin(1))]
        if len(te):
            tr = d[d.index < m - pd.Timedelta(days=lead - 1)]
            out.append(pd.Series(model(seed).fit(tr[cols], tr.y).predict(te[cols]), te.index))
    return pd.concat(out)


def offset(resid, window=60, lead=30):
    """Median error over a `window` that ended `lead` days ago; follows slow shifts, uses no recent readings."""
    full = resid.reindex(pd.date_range(resid.index[0], resid.index[-1]))
    return full.rolling(window, min_periods=5).median().shift(lead).reindex(resid.index).fillna(0)
