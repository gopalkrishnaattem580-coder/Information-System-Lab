"""review_drivers.py - which parts of the service drive satisfaction and the wish to leave?

Input   the cleaned reviews written by reviews_analysis.R
Step 1  tone of each theme: +1 praised, -1 criticised, 0 not mentioned (or neutral), read from the
        sentiment words within five words of the theme word
Step 2  predict the star rating from the seven tones with linear regression, a decision tree and a random
        forest; five-fold cross-validation on the 2025 reviews, then a test on the 2024 reviews
Step 3  churn signal: reviews that say the customer is leaving, and logistic regression on which themes go with it
"""
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.tree import DecisionTreeRegressor, export_text

OUT = Path("results"); OUT.mkdir(exist_ok=True)
SEED = 42
WINDOW = 5
NEGATORS = {"not", "no", "never", "don't", "isn't", "wasn't", "didn't", "without"}
# "fast" and "late" are not all in the word list, and they carry the tone of the speed theme by themselves
EXTRA = {"late": -1, "delay": -1, "delayed": -1, "delays": -1, "slow": -1, "waiting": -1, "fast": 1, "quick": 1, "quickly": 1,
         "high": -1, "extra": -1, "expired": -1, "expiry": -1, "missing": -1, "costly": -1,
         "cheap": 1, "cheaper": 1, "cheapest": 1, "refund": 0, "cancel": 0, "cancelled": 0}
LEAVING = re.compile(
    r"\b(uninstall(ed|ing)?|un-install(ed|ing)?|delet(e|ed|ing) (the |this |my |your )?(app|account|application)"
    r"|(never|not|won'?t|don'?t) (going to |gonna )?(use|order|ordering|buy|buying|shop)( \w+){0,4} again"
    r"|(stopped|quit|will stop) (using|ordering|buying)"
    r"|(switch|switched|switching|shifted|shifting|moved|moving) (back )?(to|over to) (zepto|blinkit|swiggy|instamart|big ?basket|jio ?mart|other|another))\b")


def tone_table(d, themes, lexicon):
    """One column per theme: the sign of the sentiment words near each mention of the theme."""
    rows = []
    for text in d.text:
        words = re.findall(r"[a-z']+", text)
        value = np.zeros(len(words))
        for i, w in enumerate(words):
            v = lexicon.get(w, 0)
            if v and NEGATORS & set(words[max(0, i - 2):i]):
                v = -v
            value[i] = v
        starts = np.cumsum([0] + [len(w) + 1 for w in words])
        joined = " ".join(words)
        row = {}
        for name, pattern in themes.items():
            total, found = 0.0, False
            for m in pattern.finditer(joined):
                k = int(np.searchsorted(starts, m.start(), side="right") - 1)
                total += value[max(0, k - WINDOW):k + WINDOW + 1].sum(); found = True
            row[name] = np.sign(total) if found else 0.0
        rows.append(row)
    return pd.DataFrame(rows, index=d.index)


def drivers(A, y, names, trees=300):
    m = RandomForestRegressor(trees, min_samples_leaf=10, max_features=3, n_jobs=-1, random_state=SEED).fit(A, y)
    r = permutation_importance(m, A, y, n_repeats=5, random_state=SEED, scoring="r2").importances_mean
    return pd.Series(r / r.sum(), index=names)


def ranking_figure(table):
    t = table.sort_values("share")
    fig, ax = plt.subplots(figsize=(8.5, 3.9))
    ax.barh(t.index, 100 * t.share, color="#257de0", height=0.6)
    ax.hlines(range(len(t)), 100 * t.low, 100 * t.high, color="#333333", lw=1.5)
    for i, (v, h) in enumerate(zip(t.share, t.high)):
        ax.text(100 * max(v, h) + 1, i, f"{100 * v:.0f}%", va="center")
    ax.set_xlabel("Share of the random forest's importance, % (line: range over refits on resampled reviews)")
    ax.set_title("Delivery speed matters most; price matters more than discounts", loc="left", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False); ax.set_xlim(0, 68)
    fig.tight_layout(); fig.savefig(OUT / "drivers.png", dpi=160); plt.close(fig)


def main():
    themes = {r.theme: re.compile(r.pattern) for r in pd.read_csv("data/themes.csv").itertuples()}
    bing = pd.read_csv("data/bing.csv")
    lexicon = {w: 1 if s == "positive" else -1 for w, s in zip(bing.word, bing.sentiment)} | EXTRA
    new, old = pd.read_csv("data/prepared_2025.csv"), pd.read_csv("data/prepared_2024.csv")
    names = list(themes)
    X, X_old = tone_table(new, themes, lexicon), tone_table(old, themes, lexicon)

    # step 1: does the tone make sense?
    tone = pd.concat([pd.DataFrame({"theme": n, "tone": t, "reviews": int((X[n] == t).sum()), "rating": new.rating[X[n] == t].mean()},
                                   index=[0]) for n in names for t in (1, -1)], ignore_index=True)
    tone.to_csv(OUT / "tone_by_theme.csv", index=False)
    print(tone.pivot(index="theme", columns="tone", values=["reviews", "rating"]).round(2))

    # step 2: drivers, on reviews where at least one theme has a tone
    use, use_old = (X != 0).any(axis=1), (X_old != 0).any(axis=1)
    A, y, B, yb = X[use], new.rating[use], X_old[use_old], old.rating[use_old]
    models = {"Linear regression": LinearRegression(),
              "Decision tree": DecisionTreeRegressor(max_depth=5, min_samples_leaf=50, random_state=SEED),
              "Random forest": RandomForestRegressor(300, min_samples_leaf=10, max_features=3, n_jobs=-1, random_state=SEED)}
    folds = KFold(5, shuffle=True, random_state=SEED)
    score, imp = [], []
    for n, m in models.items():
        p = cross_val_predict(m, A, y, cv=folds)
        m.fit(A, y); q = m.predict(B)
        score.append(dict(model=n, reviews=len(y), cv_r2=r2_score(y, p), cv_mae=mean_absolute_error(y, p), test_reviews=len(yb),
                          test_corr=np.corrcoef(yb, q)[0, 1], test_r2=r2_score(yb, q), test_mae=mean_absolute_error(yb, q)))
        for part, (U, v) in {"2025": (A, y), "2024": (B, yb)}.items():
            r = permutation_importance(m, U, v, n_repeats=8, random_state=SEED, scoring="r2")
            imp += [dict(model=n, data=part, theme=t, importance=a) for t, a in zip(names, r.importances_mean)]
    score = pd.DataFrame(score); score.to_csv(OUT / "driver_models.csv", index=False); print(score.round(3).to_string())
    imp = pd.DataFrame(imp)
    imp["share"] = imp.groupby(["model", "data"]).importance.transform(lambda s: s / s.sum())
    imp.to_csv(OUT / "driver_importance.csv", index=False)
    print(imp.pivot(index="theme", columns=["data", "model"], values="share").round(3).to_string())
    fit = sm.OLS(y, sm.add_constant(A)).fit(cov_type="HC3")
    lin = pd.DataFrame(dict(theme=names, stars_per_step=fit.params[names].values, low=fit.conf_int().loc[names, 0].values,
                            high=fit.conf_int().loc[names, 1].values)).sort_values("stars_per_step", ascending=False)
    lin.to_csv(OUT / "driver_linear.csv", index=False); print(lin.round(3).to_string(), "\nR2", round(fit.rsquared, 3))
    contrast = np.array([0] + [{"Price and charges": 1, "Discounts": -1}.get(n, 0) for n in names])
    print("price minus discounts, stars per step:", fit.t_test(contrast).summary_frame().round(3).to_string())

    # how sure is the ranking? refit the forest on 40 bootstrap samples, and once without the hand-added words
    rng = np.random.default_rng(SEED)
    boot = pd.DataFrame([drivers(A.iloc[i], y.iloc[i], names, 80) for i in (rng.integers(0, len(A), len(A)) for _ in range(40))])
    table = pd.DataFrame(dict(share=drivers(A, y, names), low=boot.quantile(0.025), high=boot.quantile(0.975)))
    plain = tone_table(new, themes, {w: 1 if s == "positive" else -1 for w, s in zip(bing.word, bing.sentiment)})
    keep = (plain != 0).any(axis=1)
    table["share_without_added_words"] = drivers(plain[keep], new.rating[keep], names)
    table = table.sort_values("share", ascending=False)
    table.rename_axis("theme").to_csv(OUT / "driver_ranking.csv"); print(table.round(3).to_string()); ranking_figure(table)
    print("price ahead of discounts in", (boot["Price and charges"] > boot["Discounts"]).mean(), "of bootstrap samples")
    (OUT / "decision_tree.txt").write_text(export_text(models["Decision tree"], feature_names=names, decimals=2))

    # step 3: customers who say they are leaving
    out = []
    for year, d in {"2025": new, "2024": old}.items():
        leave = d.text.map(lambda t: bool(LEAVING.search(t))).astype(int)
        Z = d[names].copy(); Z["Longer review"] = np.log(d.words)
        for a in sorted(d.app.unique())[1:]:
            Z[a] = (d.app == a).astype(int)
        f = sm.Logit(leave, sm.add_constant(Z)).fit(disp=0)
        ci = np.exp(f.conf_int())
        out += [dict(data=year, theme=n, odds_ratio=np.exp(f.params[n]), low=ci.loc[n, 0], high=ci.loc[n, 1], p=f.pvalues[n],
                     mentions=int(d[n].sum()), leaving_rate=leave[d[n] == 1].mean(), other_rate=leave[d[n] == 0].mean()) for n in names]
        by = leave.groupby(d.app).agg(["mean", "sum"])
        print(f"\n{year}: {leave.sum()} of {len(d)} reviews say the customer is leaving ({leave.mean():.1%}); "
              f"mean rating {d.rating[leave == 1].mean():.2f}\n", by.round(4))
        if year == "2025":
            d[leave == 1].sample(40, random_state=1)[["rating", "text"]].to_csv("data/leaving_sample.csv", index=False)
    out = pd.DataFrame(out); out.to_csv(OUT / "leaving_odds.csv", index=False)
    print(out.sort_values(["data", "odds_ratio"], ascending=[False, False]).round(3).to_string())


if __name__ == "__main__":
    main()
