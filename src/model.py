"""
Predict engaged-session rate on bot-filtered USDA traffic and rank the drivers.

Unit   : page x day x country x device cell (genuine traffic only, bot_flag == 0)
Target : engaged sessions / sessions, weighted by sessions
Pages  : Homepage, Radio, Press Releases, Grants and Loans
         (Veterans and Product of USA are too small and stay descriptive)
Excluded predictors: duration, views per session, bounce rate (they define an
engaged session, so they would leak the answer).

Models
1. Primary: weighted binomial GLM (logistic regression on rates), quasi-binomial
   scale for standard errors. Main effects: page, device, US vs non-US,
   returning-user share, weekend, month.
2. Check: histogram gradient boosting on the same features (month excluded),
   with permutation importance on the test period.

Validation: train Sep 2025 - May 2026, test Jun - Sep 2026. Month is left out of
the validation models because the test months never appear in training.

Driver ranking: share of explained deviance lost when each predictor group is
dropped from the full-year GLM, plus gradient-boosting permutation importance.
The GLM is also refit on unfiltered data to show how bots change the picture.
"""
import sys
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance

PAGES = ["Homepage", "Radio", "Press Releases", "Grants and Loans"]
SPLIT = "2026-06-01"
GROUPS = {
    "Content area (page)": "C(page, Treatment('Homepage'))",
    "Device": "C(device, Treatment('desktop'))",
    "US vs non-US": "is_us",
    "Returning-user share": "ret_10",
    "Weekend": "weekend",
    "Month": "C(month)",
}


def prepare(d):
    d = d[d.page.isin(PAGES)].copy()
    d["device"] = d.device.replace({"smart tv": "tablet/other", "tablet": "tablet/other"})
    d["rate"] = d.engaged_sessions / d.sessions
    d["ret_10"] = np.where(d.total_users > 0, d.returning_users / d.total_users, 0) * 10
    d["weekend"] = (d.date.dt.dayofweek >= 5).astype(int)
    d["mobile"] = (d.device == "mobile").astype(int)
    d["month"] = d.date.dt.strftime("%Y-%m")
    return d


def fit_glm(df, terms):
    f = "rate ~ " + " + ".join(terms)
    return smf.glm(f, data=df, family=sm.families.Binomial(),
                   var_weights=df.sessions).fit(scale="X2")


def wmae(y, p, w):
    return float(np.sum(w * np.abs(y - p)) / np.sum(w))


def wlogloss(y, p, w):
    """Binomial log loss per session (lower is better)."""
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.sum(w * (y * np.log(p) + (1 - y) * np.log(1 - p))) / np.sum(w))


def odds_table(res, label):
    ci = res.conf_int()
    t = pd.DataFrame({"odds_ratio": np.exp(res.params), "ci_low": np.exp(ci[0]),
                      "ci_high": np.exp(ci[1]), "p_value": res.pvalues})
    t["data"] = label
    return t.drop(index="Intercept")


def main(model_csv, out_dir):
    raw = pd.read_csv(model_csv, parse_dates=["date"])
    allp = prepare(raw)
    gen = allp[allp.bot_flag == 0]

    # 1. Full-year GLM on genuine traffic: effect sizes and driver ranking
    full = fit_glm(gen, list(GROUPS.values()))
    null_dev = full.null_deviance
    expl = null_dev - full.deviance
    rank = []
    for name, term in GROUPS.items():
        reduced = fit_glm(gen, [t for t in GROUPS.values() if t != term])
        rank.append(dict(driver=name, deviance_share=(reduced.deviance - full.deviance) / expl))
    inter = fit_glm(gen, list(GROUPS.values()) + ["C(page):mobile"])
    rank.append(dict(driver="Page x mobile interaction",
                     deviance_share=(full.deviance - inter.deviance) / expl))
    rank = pd.DataFrame(rank)

    odds = pd.concat([odds_table(full, "genuine (filtered)"),
                      odds_table(fit_glm(allp, list(GROUPS.values())), "all traffic (unfiltered)")])
    odds.to_csv(f"{out_dir}/model_odds_ratios.csv")

    # 2. Time-based validation (no month)
    tr, te = gen[gen.date < SPLIT], gen[gen.date >= SPLIT]
    terms_v = [t for k, t in GROUPS.items() if k != "Month"]
    glm_v = fit_glm(tr, terms_v + ["C(page):mobile"])
    p_glm = glm_v.predict(te)
    base = tr.groupby("page").apply(lambda g: g.engaged_sessions.sum() / g.sessions.sum())
    p_base = te.page.map(base)

    feats = ["page", "device", "is_us", "ret_10", "weekend"]
    def enc(df):
        X = df[feats].copy()
        X["page"] = X.page.map({p: i for i, p in enumerate(PAGES)})
        X["device"] = X.device.map({"desktop": 0, "mobile": 1, "tablet/other": 2})
        return X
    gb = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                       min_samples_leaf=40, categorical_features=[0, 1],
                                       random_state=0)
    gb.fit(enc(tr), tr.rate, sample_weight=tr.sessions)
    p_gb = gb.predict(enc(te)).clip(0, 1)

    val = pd.DataFrame([
        dict(model=m, test_wmae=wmae(te.rate, p, te.sessions),
             test_logloss=wlogloss(te.rate, p, te.sessions))
        for m, p in [("Baseline (page average)", p_base), ("Weighted logistic (GLM)", p_glm),
                     ("Gradient boosting", p_gb)]
    ])
    b = val.loc[0]
    val["logloss_gain_vs_baseline"] = 1 - val.test_logloss / b.test_logloss
    # page-level check: predicted vs actual engaged rate in the test period
    chk = te.assign(p_glm=p_glm * te.sessions, p_gb=p_gb * te.sessions).groupby("page").agg(
        sessions=("sessions", "sum"), actual=("engaged_sessions", "sum"),
        glm=("p_glm", "sum"), gb=("p_gb", "sum"))
    for col in ("actual", "glm", "gb"):
        chk[col] = chk[col] / chk.sessions
    # segment-level check (page x device x US): less noisy than single cells
    seg = te.assign(a=te.engaged_sessions, g=p_glm * te.sessions, h=p_gb * te.sessions,
                    b=p_base * te.sessions).groupby(["page", "device", "is_us"])[
        ["sessions", "a", "g", "h", "b"]].sum()
    seg = seg[seg.sessions >= 500]
    w = seg.sessions
    seg_err = {c: float(np.average(np.abs(seg.a / w - seg[c] / w), weights=w)) for c in "bgh"}
    val["segment_wmae"] = [seg_err["b"], seg_err["g"], seg_err["h"]]
    val["full_year_glm_deviance_explained"] = 1 - full.deviance / full.null_deviance
    val.to_csv(f"{out_dir}/model_validation.csv", index=False)
    chk.to_csv(f"{out_dir}/model_validation_by_page.csv")

    def scorer(est, X, y, sample_weight=None):
        return -wmae(y, est.predict(X), sample_weight)
    pi = permutation_importance(gb, enc(te), te.rate, scoring=scorer, n_repeats=10,
                                random_state=0, sample_weight=te.sessions)
    name_map = {"page": "Content area (page)", "device": "Device", "is_us": "US vs non-US",
                "ret_10": "Returning-user share", "weekend": "Weekend"}
    gbi = pd.DataFrame({"driver": [name_map[f] for f in feats],
                        "gb_permutation_importance": pi.importances_mean})
    rank = rank.merge(gbi, on="driver", how="left").sort_values("deviance_share", ascending=False)
    rank.to_csv(f"{out_dir}/driver_ranking.csv", index=False)

    print("rows genuine:", len(gen), "train:", len(tr), "test:", len(te))
    print(rank.round(4).to_string(index=False))
    print(val.round(4).to_string(index=False))
    print(chk.round(3).to_string())
    print(odds.round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
