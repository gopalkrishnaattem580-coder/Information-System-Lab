"""complaint_segments.py - groups of unhappy customers, and which group says it is leaving.

Input   cleaned reviews with 1 or 2 stars that mention at least one theme (2025 file; 2024 file as the check)
Step 1  PCA on the seven theme flags and review length
Step 2  K-means and Ward clustering; the number of groups is chosen by silhouette and by stability
Step 3  share of each group that says it is leaving (words such as "uninstalled"). Those words are not used
        in the clustering. The 2024 reviews are placed in the same groups to see if the pattern repeats.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from review_drivers import LEAVING

OUT = Path("results"); OUT.mkdir(exist_ok=True)
SEED = 42


def load(path, names):
    d = pd.read_csv(path)
    d = d[(d.rating <= 2) & (d[names].sum(axis=1) > 0)].reset_index(drop=True)
    d["log_words"] = np.log(d.words)
    d["leaving"] = d.text.map(lambda t: bool(LEAVING.search(t))).astype(int)
    return d


def main():
    names = list(pd.read_csv("data/themes.csv").theme)
    new, old = load("data/prepared_2025.csv", names), load("data/prepared_2024.csv", names)
    cols = names + ["log_words"]
    scale = StandardScaler().fit(new[cols])
    pca = PCA().fit(scale.transform(new[cols]))
    cum = pca.explained_variance_ratio_.cumsum()
    n = int((cum < 0.70).sum() + 1)
    P, Q = (pca.transform(scale.transform(d[cols]))[:, :n] for d in (new, old))
    print(len(new), "unhappy 2025 reviews;", len(old), "in 2024; variance", cum.round(3), "-> components", n)

    rng, rows, fits = np.random.default_rng(SEED), [], {}
    for k in range(2, 9):
        km = fits[k] = KMeans(k, n_init=30, random_state=SEED).fit(P)
        ward = AgglomerativeClustering(k).fit_predict(P)
        stab = [adjusted_rand_score(km.labels_[i], KMeans(k, n_init=5, random_state=SEED).fit_predict(P[i]))
                for i in (rng.choice(len(P), int(0.8 * len(P)), replace=False) for _ in range(30))]
        rows.append(dict(k=k, silhouette=silhouette_score(P, km.labels_), silhouette_ward=silhouette_score(P, ward),
                         agreement=adjusted_rand_score(km.labels_, ward), stability=np.mean(stab), smallest=np.bincount(km.labels_).min()))
    choice = pd.DataFrame(rows).assign(variance=cum[n - 1], components=n)
    choice.to_csv(OUT / "complaint_choice.csv", index=False); print(choice.round(3).to_string())
    good = choice[choice.stability >= 0.8]
    best = int(good.loc[good.silhouette.idxmax(), "k"])
    print("groups chosen:", best)

    out = []
    for year, d, lab in (("2025", new, fits[best].labels_), ("2024", old, fits[best].predict(Q))):
        d["group"] = lab
        g = d.groupby("group")
        t = g[names].mean().round(3)
        t["median_words"], t["reviews"], t["leaving"], t["rate"] = g.words.median(), g.size(), g.leaving.sum(), g.leaving.mean()
        t.insert(0, "data", year); out.append(t.reset_index())
        chi = stats.chi2_contingency(pd.crosstab(d.group, d.leaving))
        print(f"\n{year}: leaving {d.leaving.mean():.3f} overall; chi-square p = {chi.pvalue:.2g}\n", t.T.to_string())
        top = d.groupby("group").leaving.mean().idxmax() if year == "2025" else top
        X = sm.add_constant(pd.DataFrame(dict(top=(d.group == top).astype(int), log_words=d.log_words)))
        f = sm.Logit(d.leaving, X[["const", "top"]]).fit(disp=0); h = sm.Logit(d.leaving, X).fit(disp=0)
        print("odds ratio of the top group", np.exp(f.params["top"]).round(2), np.exp(f.conf_int().loc["top"]).round(2).tolist(),
              "| allowing for length", np.exp(h.params["top"]).round(2), np.exp(h.conf_int().loc["top"]).round(2).tolist())
    pd.concat(out).to_csv(OUT / "complaint_groups.csv", index=False)


if __name__ == "__main__":
    main()
