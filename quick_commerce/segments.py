"""segments.py - the same questions asked of a published survey, with a check of the survey itself.

Input   data/survey_full.xlsx: Data.xlsx from Mendeley Data cw88nb7822 (Ashish Chandra, CC BY 4.0), 1,263 records
Step 0  do the answers behave like real answers? Pairs that should agree (for example items per order and
        spend per order) are tested first. They mostly do not, so read everything below with that in mind.
Step 1  drivers of overall satisfaction (linear regression, decision tree, random forest; repeated cross-validation)
Step 2  PCA on eight standardised habits and ratings, then K-means and Ward hierarchical clustering
Step 3  churn risk = not likely to use the service in the next three months. This answer is kept out of the
        clustering, so the segments can be tested against it.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.model_selection import RepeatedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

OUT = Path("results"); OUT.mkdir(exist_ok=True)
SEED = 42
RATINGS = {"Order Frequency": "Order frequency", "Order Spend": "Spend per order", "Spontaneous Frequency": "Impulse buying",
           "Fast Delivery Importance": "Speed importance", "Overall Satisfaction": "Overall satisfaction",
           "Product Quality Satisfaction": "Product quality", "Delivery Reliability Satisfaction": "Delivery reliability",
           "Value Money Satisfaction": "Price and value"}
FACTORS = {"Factor Delivery Speed": "Chose for speed", "Factor Discounts Coupon": "Chose for discounts",
           "Factor Lower Prices": "Chose for low prices", "Factor Product Availability": "Chose for availability",
           "Factor App Usability": "Chose for easy app"}


def load():
    raw = pd.read_excel("data/survey_full.xlsx").rename(columns=lambda c: " ".join(c.split())).apply(pd.to_numeric)
    d = raw[raw["Order Frequency"] > 1]                                         # current users; others were not asked for ratings
    return raw, d.rename(columns=RATINGS | FACTORS | {"Next 3 Month Use": "intention"}).reset_index(drop=True)


def check_answers(raw):
    """Pairs that go together for real shoppers, and answers that contradict each other."""
    u = raw[raw["Order Frequency"] > 1]
    pairs = [("Items per Order", "Order Spend"), ("Order Spend", "Monthly Spend"), ("Order Frequency", "Monthly Spend"),
             ("Personal Income", "Monthly Spend"), ("Spontaneous Frequency", "Unplanned Purchase"),
             ("Discount Overspend", "Factor Discounts Coupon"), ("Problem Late Delivery", "Delivery Reliability Satisfaction"),
             ("Problem Higher Price", "Value Money Satisfaction"), ("Overall Satisfaction", "Next 3 Month Use")]
    rows = []
    for a, b in pairs:
        x = u[(u["Items per Order"] <= 5) | ("Items per Order" not in (a, b))]  # 6 = "varies considerably"
        x = x[(x["Personal Income"] < 8) | ("Personal Income" not in (a, b))]   # 8 = "prefer not to say"
        x = x[(x["Monthly Spend"] < 8) | ("Monthly Spend" not in (a, b))]
        r = stats.spearmanr(x[a], x[b]); rows.append(dict(first=a, second=b, users=len(x), rho=r[0], p=r[1]))
    t = pd.DataFrame(rows); t.to_csv(OUT / "survey_checks.csv", index=False); print(t.round(3).to_string())
    names = ["Blinkit", "Zepto", "Swiggy Instamart", "BigBasket BBNow", "Flipkart Minutes", "Amazon Rapid"]
    odd = pd.concat([(raw["Used " + n] == 1) & (raw["Aware " + n] == 0) for n in names], axis=1).any(axis=1)
    print("people who used a platform they say they do not know:", odd.sum(), "of", (raw["Used Never Used"] == 0).sum(), "| retired aged 18 to 24:",
          ((raw["Age Group"] == 1) & (raw.Occupation == 7)).sum(), "of", (raw.Occupation == 7).sum(), "retired")


def satisfaction_drivers(d):
    cols = ["Product quality", "Delivery reliability", "Price and value", "Discount Overspend", "Speed importance", "Order frequency", "Spend per order"] + list(FACTORS.values())
    X, y = d[cols], d["Overall satisfaction"]
    cv = RepeatedKFold(n_splits=5, n_repeats=4, random_state=SEED)
    models = {"Average only": DummyRegressor(), "Linear regression": LinearRegression(),
              "Decision tree": DecisionTreeRegressor(max_depth=3, min_samples_leaf=20, random_state=SEED),
              "Random forest": RandomForestRegressor(200, min_samples_leaf=5, max_features=4, random_state=SEED)}
    r = pd.DataFrame([dict(model=n, users=len(d), cv_r2=cross_val_score(m, X, y, cv=cv, scoring="r2", n_jobs=-1).mean(),
                           cv_mae=-cross_val_score(m, X, y, cv=cv, scoring="neg_mean_absolute_error", n_jobs=-1).mean())
                      for n, m in models.items()])
    r.to_csv(OUT / "survey_models.csv", index=False); print(r.round(3).to_string())
    imp = pd.DataFrame({n: permutation_importance(m.fit(X, y), X, y, n_repeats=10, random_state=SEED).importances_mean
                        for n, m in models.items() if n != "Average only"}, index=cols)
    imp = imp / imp.sum(); imp.rename_axis("factor").to_csv(OUT / "survey_importance.csv"); print(imp.round(3).to_string())
    c = pd.DataFrame([dict(factor=k, rho=stats.spearmanr(d[k], y)[0], p=stats.spearmanr(d[k], y)[1],
                           rho_intention=stats.spearmanr(d[k], d.intention)[0], p_intention=stats.spearmanr(d[k], d.intention)[1]) for k in cols])
    c.loc[len(c)] = ["Overall satisfaction", 1.0, 0.0, *stats.spearmanr(y, d.intention)]
    c.to_csv(OUT / "survey_correlations.csv", index=False); print(c.round(3).to_string())


def segments(d):
    Z = StandardScaler().fit_transform(d[list(RATINGS.values())])
    pca = PCA().fit(Z)
    cum = pca.explained_variance_ratio_.cumsum()
    n = int((cum < 0.70).sum() + 1)
    P = pca.transform(Z)[:, :n]
    print("variance explained", cum.round(3), "-> components kept", n)
    pd.DataFrame(pca.components_[:n].T, index=RATINGS.values(), columns=[f"PC{i+1}" for i in range(n)]).round(3).to_csv(OUT / "pca_loadings.csv")
    pd.DataFrame(dict(component=np.arange(1, len(cum) + 1), cumulative=cum)).to_csv(OUT / "pca_variance.csv", index=False)

    rng, rows, labels = np.random.default_rng(SEED), [], {}
    for k in range(2, 7):
        km = KMeans(k, n_init=50, random_state=SEED).fit(P)
        wd = AgglomerativeClustering(k).fit_predict(P)
        stab = []
        for _ in range(40):                                                    # does the split survive resampling?
            i = rng.choice(len(P), int(0.8 * len(P)), replace=False)
            stab.append(adjusted_rand_score(km.labels_[i], KMeans(k, n_init=10, random_state=SEED).fit_predict(P[i])))
        labels[k] = km.labels_
        rows.append(dict(k=k, silhouette_kmeans=silhouette_score(P, km.labels_), silhouette_ward=silhouette_score(P, wd),
                         agreement=adjusted_rand_score(km.labels_, wd), stability=np.mean(stab), smallest=np.bincount(km.labels_).min()))
    t = pd.DataFrame(rows); t.to_csv(OUT / "cluster_choice.csv", index=False); print(t.round(3).to_string())
    # two groups: the split that best survives resampling. Name them by their satisfaction.
    d["segment"] = np.where(labels[2] == d.groupby(labels[2])["Overall satisfaction"].mean().idxmax(), "Satisfied", "Lukewarm")
    d["not_likely"] = (d.intention <= 3).astype(int)
    g = d.groupby("segment")
    prof = g[list(RATINGS.values()) + list(FACTORS.values()) + ["intention", "not_likely"]].mean().T
    prof.loc["users"] = g.size()
    prof.to_csv(OUT / "segment_profile.csv"); print(prof.round(2).to_string())
    a, b = (d[d.segment == s] for s in ("Lukewarm", "Satisfied"))
    tab = pd.crosstab(d.segment, d.not_likely).loc[["Lukewarm", "Satisfied"], [1, 0]]
    fisher = stats.fisher_exact(tab)
    risk = dict(lukewarm=len(a), lukewarm_not_likely=int(a.not_likely.sum()), satisfied=len(b), satisfied_not_likely=int(b.not_likely.sum()),
                p_intention=stats.mannwhitneyu(a.intention, b.intention).pvalue, odds_ratio=fisher[0], p_share=fisher[1])
    pd.Series(risk).to_csv(OUT / "churn_risk.csv", header=False); print(risk)
    return d, P, prof


def figure(d, P, prof):
    colour = {"Satisfied": "#257de0", "Lukewarm": "#f47230"}
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw=dict(width_ratios=[1, 1.25]))
    for s, m in (("Satisfied", "o"), ("Lukewarm", "s")):
        i = (d.segment == s).to_numpy()
        ax[0].scatter(P[i, 0], P[i, 1], s=16, c=colour[s], marker=m, alpha=0.6, label=f"{s} ({i.sum()})")
    ax[0].set(xlabel="Component 1 (satisfaction)", ylabel="Component 2 (habits)"); ax[0].legend(frameon=False, loc="best")
    ax[0].set_title(f"{len(d)} users in two groups", loc="left", fontweight="bold")
    rows = list(RATINGS.values())[::-1]
    for y, r in enumerate(rows):
        ax[1].plot(prof.loc[r, ["Lukewarm", "Satisfied"]], [y, y], color="#d5d5d0", lw=2, zorder=1)
    for s, m in (("Satisfied", "o"), ("Lukewarm", "s")):
        ax[1].scatter(prof.loc[rows, s], range(len(rows)), s=60, c=colour[s], marker=m, zorder=2)
    ax[1].set_yticks(range(len(rows)), rows); ax[1].set_xlabel("Average answer (scale starts at 1)")
    ax[1].set_title("They differ in satisfaction, not in habits", loc="left", fontweight="bold")
    for x in ax:
        x.spines[["top", "right"]].set_visible(False); x.grid(axis="x", color="#eeeeea"); x.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(OUT / "segments.png", dpi=160); plt.close(fig)


if __name__ == "__main__":
    everyone, users = load()
    check_answers(everyone)
    print("current users:", len(users), " not likely to continue:", (users.intention <= 3).sum())
    satisfaction_drivers(users)
    figure(*segments(users))
