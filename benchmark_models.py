"""
benchmark_models.py - PINN against five other models on the same dam data.

Same data, features and split as dam_model_prediction.ipynb: 5 measuring points,
train 2006-2017, test 2018-2020. The test years are used only for the final score.

  PINN           the notebook model (64-64-32, lambda_phys = 0.5)
  ANN            the same network and training without the physics loss (lambda_phys = 0)
  Random Forest  settings chosen by time-ordered cross-validation on the training years
  XGBoost        settings chosen by time-ordered cross-validation on the training years

  Stepwise, PLS  as in the notebook

Models that depend on the random start are trained with 5 seeds, and the tables
show the mean. The notebook's LSTM needs TensorFlow and is not repeated here.

  python benchmark_models.py      writes results/benchmark_runs.csv and benchmark_summary.csv
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from dam_model import PINN, build_dataset, fit_pls, load_xls, stepwise_regression

HERE = Path(__file__).resolve().parent
POINTS = ["J23", "J33", "J35", "J37", "J39"]
H = ["H1", "H2", "H3", "h1", "h2", "h3"]
T = ["sin_t", "cos_t"]
A = ["theta_lin", "theta_log"]
F = H + T + A
SEEDS = [42, 0, 1, 2, 3]


def split(point):
    d = build_dataset(load_xls(HERE / f"{point}.xls"), load_xls(HERE / "temperature.xls"),
                      load_xls(HERE / "water_level_upstream.xls"), load_xls(HERE / "water_level_downstream.xls"))
    d = d[(d.date >= "2006-01-01") & (d.date <= "2020-12-31")]
    return d[d.date < "2018-01-01"], d[d.date >= "2018-01-01"]


def job(a):
    """Fit one model at one point; a seed of None means every seed (or the only run)."""
    point, model, seed = a
    tr, te = split(point)
    X, y = tr[F].values.astype(float), tr.y.values.astype(float)
    Xt, yt = te[F].values.astype(float), te.y.values.astype(float)
    preds = {}
    if model in ("PINN", "ANN"):
        np.random.seed(seed)
        m = PINN(len(F), [64, 64, 32], lr=0.001, lambda_phys=0.5 if model == "PINN" else 0.0, epochs=3000)
        m.fit(X, y, tr[H].values.astype(float), tr[T].values.astype(float), tr[A].values.astype(float))
        preds[seed] = m.predict(X), m.predict(Xt)
    elif model == "Stepwise":
        m, used = stepwise_regression(pd.DataFrame(X, columns=F), y, F)
        cols = [F.index(f) for f in used]
        preds[0] = m.predict(X[:, cols]), m.predict(Xt[:, cols])
    elif model == "PLS":
        sc = StandardScaler().fit(X)
        preds[0] = fit_pls(sc.transform(X), y, sc.transform(Xt), n_components=3)[1:]
    else:
        if model == "Random Forest":
            est = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=1)
            grid = {"min_samples_leaf": [1, 5, 20], "max_features": [0.5, 1.0]}
        else:
            est = XGBRegressor(n_estimators=300, random_state=42, n_jobs=1, subsample=0.8)
            grid = {"max_depth": [2, 4, 6], "learning_rate": [0.03, 0.1]}
        g = GridSearchCV(est, grid, cv=TimeSeriesSplit(4), scoring="neg_root_mean_squared_error", refit=False).fit(X, y)
        for s in SEEDS:
            m = clone(est).set_params(**g.best_params_, random_state=s).fit(X, y)
            preds[s] = m.predict(X), m.predict(Xt)
    rmse = lambda u, v: float(np.sqrt(np.mean((u - v) ** 2)))
    return [{"point": point, "model": model, "seed": s, "n_train": len(tr), "n_test": len(te),
             "train_rmse": rmse(y, p), "test_rmse": rmse(yt, pt), "test_r2": float(r2_score(yt, pt))}
            for s, (p, pt) in preds.items()]


def main():
    jobs = [(p, m, s) for m in ("PINN", "ANN") for p in POINTS for s in SEEDS]
    jobs = [(p, m, None) for m in ("Random Forest", "XGBoost", "Stepwise", "PLS") for p in POINTS] + jobs
    with ProcessPoolExecutor(os.cpu_count()) as ex:
        r = pd.DataFrame([row for rows in ex.map(job, jobs) for row in rows])
    report(r)


def report(r):
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    r.round(4).to_csv(out / "benchmark_runs.csv", index=False)
    per = r.groupby(["model", "point"])[["train_rmse", "test_rmse", "test_r2"]].mean()
    s = per.groupby("model").mean()
    sd = r.groupby(["model", "seed"]).test_rmse.mean().groupby("model").std()
    s["test_rmse_sd_over_seeds"] = sd
    s = s.sort_values("test_rmse")
    s.round(3).to_csv(out / "benchmark_summary.csv")
    print(r.groupby("point")[["n_train", "n_test"]].first(), "\n")
    print(s.round(3), "\n")
    print("Test RMSE by point (mean over seeds)")
    print(per.test_rmse.unstack("point").round(3))


if __name__ == "__main__":
    main()
