"""
forecast.py - predict crest settlement at 5 points on Wuqiangxi Dam for 2018-2020.

fixed      trained once on 2006-2017, as in the notebook
updated    refitted every month; no reading from the last 30 days is ever used
updated + offset   also corrected by the median error seen 30 to 90 days ago

Water level and temperature on the day are inputs, which is usual in dam monitoring:
the question is what the dam should read under today's conditions.
Input sets were compared by validation inside 2006-2017 (columns cv_*).
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from features import HYBRID, OUT, POINTS, SETS, model, offset, point_data, rolling_forecast

SEEDS = range(3)
rmse = lambda e: float(np.sqrt(np.mean(np.square(e))))


def job(a):
    p, name, seed = a
    d, c = point_data(p), SETS[name]
    tr, te = d.loc[:"2017"], d.loc["2018":"2020"]
    r2 = lambda q: 1 - ((te.y - q) ** 2).sum() / ((te.y - te.y.mean()) ** 2).sum()
    cv = [((model(seed).fit(d.loc[:str(a)][c], d.loc[:str(a)].y).predict(d.loc[str(a + 1):str(a + 2)][c])
            - d.loc[str(a + 1):str(a + 2)].y) ** 2).mean() for a in (2011, 2013, 2015)]
    rows = [(p, name, seed, "cv", np.sqrt(np.mean(cv)), np.nan)]
    fixed = pd.Series(model(seed).fit(tr[c], tr.y).predict(te[c]), te.index)
    q = rolling_forecast(d, c, "2017-10-01", "2020-12-01", seed=seed)
    b = q + offset(d.y.reindex(q.index) - q)
    q, b = q.reindex(te.index), b.reindex(te.index)
    for k, v in (("fixed", fixed), ("updated", q), ("updated + offset", b)):
        rows.append((p, name, seed, k, rmse(te.y - v), r2(v)))
    if seed == 0 and c is HYBRID:
        pd.DataFrame({"measured": te.y, "fixed": fixed, "updated": q, "updated_offset": b}).round(3).to_csv(
            OUT / f"forecast_{p}.csv", index_label="date")
    if seed == 0 and c is HYBRID:
        full = d.y.reindex(pd.date_range(d.index[0], d.index[-1])).interpolate()
        for n, L in (("reading 30 days ago", 30), ("same day last year", 365)):
            v = full.shift(L).reindex(te.index)
            rows.append((p, n, 0, "baseline", rmse(te.y - v), r2(v)))
    return rows


def main():
    with ProcessPoolExecutor(os.cpu_count()) as ex:
        r = [x for rows in ex.map(job, [(p, n, s) for p in POINTS for n in SETS for s in SEEDS]) for x in rows]
    r = pd.DataFrame(r, columns=["point", "inputs", "seed", "scheme", "rmse_mm", "r2"])
    r.round(4).to_csv(OUT / "forecast_runs.csv", index=False)
    per = r.groupby(["scheme", "inputs", "point"])[["rmse_mm", "r2"]].mean()
    s = per.groupby(["scheme", "inputs"]).mean().round(3)
    s.to_csv(OUT / "forecast_summary.csv")
    print(s, "\n\n", per.rmse_mm.unstack("point").round(2))


if __name__ == "__main__":
    main()
