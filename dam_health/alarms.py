"""
alarms.py - early-warning alarms on the dam readings, with nuisance alarms counted.

Four rules, compared on 2018-2020:
  fixed limit      reading outside its 2006-2017 mean +/- k standard deviations
  model limit      reading differs from the updated forecast by more than k robust standard deviations
  model + filter   the same, but the alarm needs N of the last 5 readings, and clears only
                   below 60% of the limit for 5 readings (on-delay, deadband, off-delay)
  neighbours + filter   the same filter on the difference between a point's forecast error and
                   the median error of the other four. It finds LOCAL movement only: a shift of
                   the whole dam, or of the instrument's reference, cancels out.

Each k is the smallest value that gives at most one alarm per point per year on
2014-2017. Real damage is not in the data, so faults are ADDED to the readings: sudden
settlement and slow drift, at random dates. An alarm counts as a detection only if it starts
within the time window and does not appear without the fault.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from features import HYBRID, OUT, POINTS, offset, point_data, rolling_forecast

FAULTS = {"step 3 mm": (3, 1, 30), "step 5 mm": (5, 1, 30), "drift 5 mm in 60 days": (5, 60, 60)}
N_FAULTS = 200
RULES = ["fixed limit", "model limit", "model + filter", "neighbours + filter"]


def activations(z, k, filtered, need=3, m=5):
    """Index of every reading where an alarm starts."""
    over = np.abs(z) > k
    if not filtered:
        return np.where(over & ~np.r_[False, over[:-1]])[0]
    low = np.abs(z) < 0.6 * k
    on, starts = False, []
    c_over = np.convolve(over, np.ones(m), "full")[:len(z)]
    c_low = np.convolve(low, np.ones(m), "full")[:len(z)]
    for i in range(len(z)):
        if not on and over[i] and c_over[i] >= need:
            on = True
            starts.append(i)
        elif on and c_low[i] >= m:
            on = False
    return np.array(starts, int)


def forecast_error(p):
    d = point_data(p)
    q = rolling_forecast(d, HYBRID, "2013-07-01", "2020-12-01")
    return (d.y.reindex(q.index) - q).rename(p)


def job(a):
    p, E = a
    d = point_data(p)
    e0 = E[p].dropna()
    y = d.y.reindex(e0.index)
    q = y - e0
    others = E.drop(columns=p).median(axis=1).reindex(y.index).fillna(0)
    base = d.y.loc[:"2017"]
    tune, test = slice("2014", "2017"), slice("2018", "2020")

    def score(readings, rule):
        if rule == "fixed limit":
            return readings - base.mean()
        e = readings - q                                # the offset is recomputed, so it can absorb a fault too
        if rule.startswith("neighbours"):
            e = e - others
        return e - offset(e)

    out, rng = [], np.random.default_rng(POINTS.index(p))
    onsets = pd.Timestamp("2018-01-15") + pd.to_timedelta(rng.integers(0, 1000, N_FAULTS), "D")
    signs = rng.choice([-1, 1], N_FAULTS)
    for rule in RULES:
        mb, filt = rule != "fixed limit", rule.endswith("+ filter")
        s = score(y, rule)
        ref = s.loc[tune] if mb else base - base.mean()
        sd = 1.4826 * np.median(np.abs(ref - ref.median())) if mb else ref.std()
        years = 4
        k = next(k for k in np.arange(1, 15, 0.1) if len(activations(s.loc[tune].values / sd, k, filt)) <= years)
        z = s.loc[test] / sd
        clean = set(z.index[activations(z.values, k, filt)])
        row = {"point": p, "rule": rule, "k": k, "limit_mm": k * sd, "alarms_per_year": len(clean) / 3}
        for name, (size, ramp, window) in FAULTS.items():
            hit, delay = 0, []
            for t0, sg in zip(onsets, signs):
                age = (y.index - t0).days.values
                f = y + sg * size * np.clip((age + 1) / ramp, 0, 1)
                zf = (score(f, rule).loc[test] / sd)
                new = [t for t in zf.index[activations(zf.values, k, filt)] if t >= t0 and t not in clean]
                if new and (new[0] - t0).days <= window:
                    hit += 1
                    delay.append((new[0] - t0).days)
            row[name] = hit / N_FAULTS
            row[name + " delay"] = np.median(delay) if delay else np.nan
        out.append(row)
    return out


def main():
    with ProcessPoolExecutor(os.cpu_count()) as ex:
        E = pd.concat(ex.map(forecast_error, POINTS), axis=1, sort=True)
        r = pd.DataFrame([x for rows in ex.map(job, [(p, E) for p in POINTS]) for x in rows])
    r.round(3).to_csv(OUT / "alarm_runs.csv", index=False)
    s = r.groupby("rule").mean(numeric_only=True).loc[RULES]
    s.round(3).to_csv(OUT / "alarm_summary.csv")
    print(s.round(2).T.to_string())
    for a, b in (("2014", "2017"), ("2018", "2020")):
        c = E.loc[a:b].corr().values
        print(f"Forecast error shared between points, {a}-{b} (mean correlation): {c[np.triu_indices(5, 1)].mean():.2f}")


if __name__ == "__main__":
    main()
