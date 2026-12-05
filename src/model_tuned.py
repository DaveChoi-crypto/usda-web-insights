"""
Tuned Random Forest for the engagement classification task, compared with the
other models (added after midterm feedback asking for a tuned Random Forest).

Classification framing: every genuine session is a case, engaged (1) or not (0).
Because the data is aggregated, each page-day-country-device cell becomes two
rows: label 1 with weight = engaged sessions and label 0 with weight = the rest.
This is equivalent to fitting on the individual sessions.

Features: page, device, US vs non-US, returning-user share, weekend
(the same set as the gradient-boosting check; month is left out because the test
months do not occur in training).

Tuning: grid search on a time-based validation split inside the training period
(fit Sep 2025-Feb 2026, validate Mar-May 2026), scored by weighted log loss.
The best settings are refit on the full training period (Sep 2025-May 2026) and
tested on Jun-Sep 2026. Gradient boosting gets the same treatment so the
comparison is fair. The logistic GLM and the page-average baseline come from
model.py's specification.

Outputs: data/model_comparison.csv, data/rf_importance.csv, data/tuned_params.json
"""
import itertools
import json
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from model import GROUPS, PAGES, SPLIT, fit_glm, prepare  # noqa: E402

FEATS = ["page", "device", "is_us", "ret_10", "weekend"]
VAL_START = "2026-03-01"


def encode(df):
    X = df[FEATS].copy()
    X["page"] = X.page.map({p: i for i, p in enumerate(PAGES)})
    X["device"] = X.device.map({"desktop": 0, "mobile": 1, "tablet/other": 2})
    return X.astype(float)


def expand(df):
    """Two weighted rows per cell: engaged and not engaged."""
    X = encode(df)
    pos, neg = df.engaged_sessions.values, (df.sessions - df.engaged_sessions).values
    Xe = pd.concat([X, X], ignore_index=True)
    y = np.r_[np.ones(len(df)), np.zeros(len(df))]
    w = np.r_[pos, neg]
    keep = w > 0
    return Xe[keep].reset_index(drop=True), y[keep], w[keep]


def metrics(df, p):
    """Session-level metrics from cell-level probabilities."""
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    y = np.r_[np.ones(len(df)), np.zeros(len(df))]
    w = np.r_[df.engaged_sessions.values, (df.sessions - df.engaged_sessions).values]
    pp = np.r_[p, p]
    k = w > 0
    return dict(auc=roc_auc_score(y[k], pp[k], sample_weight=w[k]),
                logloss=log_loss(y[k], pp[k], sample_weight=w[k]),
                brier=brier_score_loss(y[k], pp[k], sample_weight=w[k]))


def segment_wmae(df, p):
    t = df.assign(a=df.engaged_sessions, e=np.asarray(p) * df.sessions).groupby(
        ["page", "device", "is_us"])[["sessions", "a", "e"]].sum()
    t = t[t.sessions >= 500]
    return float(np.average(np.abs((t.a - t.e) / t.sessions), weights=t.sessions))


def tune(make, grid, fit_df, val_df):
    Xf, yf, wf = expand(fit_df)
    best, rows = None, []
    for combo in itertools.product(*grid.values()):
        params = dict(zip(grid.keys(), combo))
        m = make(**params).fit(Xf, yf, sample_weight=wf)
        ll = metrics(val_df, m.predict_proba(encode(val_df))[:, 1])["logloss"]
        rows.append({**params, "val_logloss": ll})
        if best is None or ll < best[1]:
            best = (params, ll)
    return best[0], pd.DataFrame(rows)


def main(model_csv, out_dir):
    raw = pd.read_csv(model_csv, parse_dates=["date"])
    gen = prepare(raw)
    gen = gen[gen.bot_flag == 0].reset_index(drop=True)
    tr, te = gen[gen.date < SPLIT], gen[gen.date >= SPLIT]
    fit_df, val_df = tr[tr.date < VAL_START], tr[tr.date >= VAL_START]

    rf_make = lambda **k: RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=0, **k)  # noqa: E731
    rf_grid = {"max_depth": [6, 10, 16, 24, None], "min_samples_leaf": [5, 20, 100, 400],
               "max_features": ["sqrt", 0.6, 1.0]}
    rf_best, rf_log = tune(rf_make, rf_grid, fit_df, val_df)
    gb_make = lambda **k: HistGradientBoostingClassifier(categorical_features=[0, 1], random_state=0, **k)  # noqa: E731
    gb_grid = {"learning_rate": [0.03, 0.1], "max_leaf_nodes": [15, 31, 63],
               "min_samples_leaf": [40, 200], "max_iter": [200, 500]}
    gb_best, gb_log = tune(gb_make, gb_grid, fit_df, val_df)

    Xt, yt, wt = expand(tr)
    rf = RandomForestClassifier(n_estimators=500, n_jobs=-1, random_state=0, **rf_best).fit(Xt, yt, sample_weight=wt)
    gb = HistGradientBoostingClassifier(categorical_features=[0, 1], random_state=0, **gb_best).fit(Xt, yt, sample_weight=wt)
    glm = fit_glm(tr, [t for k, t in GROUPS.items() if k != "Month"] + ["C(page):mobile"])
    base = tr.groupby("page").apply(lambda g: g.engaged_sessions.sum() / g.sessions.sum())

    preds = {"Baseline (page average)": te.page.map(base).values,
             "Weighted logistic regression": glm.predict(te).values,
             "Gradient boosting (tuned)": gb.predict_proba(encode(te))[:, 1],
             "Random Forest (tuned)": rf.predict_proba(encode(te))[:, 1]}
    rows = []
    for name, p in preds.items():
        m = metrics(te, p)
        rows.append(dict(model=name, test_auc=m["auc"], test_logloss=m["logloss"],
                         test_brier=m["brier"], segment_wmae=segment_wmae(te, p)))
    comp = pd.DataFrame(rows)
    b = comp.iloc[0]
    comp["logloss_gain_vs_baseline"] = 1 - comp.test_logloss / b.test_logloss
    comp["segment_error_cut_vs_baseline"] = 1 - comp.segment_wmae / b.segment_wmae
    comp.to_csv(f"{out_dir}/model_comparison.csv", index=False)

    # permutation importance for the tuned RF (increase in weighted test log loss)
    base_ll = metrics(te, preds["Random Forest (tuned)"])["logloss"]
    rng = np.random.default_rng(0)
    names = {"page": "Content area (page)", "device": "Device", "is_us": "US vs non-US",
             "ret_10": "Returning-user share", "weekend": "Weekend"}
    imp = []
    Xte = encode(te)
    for f in FEATS:
        incs = []
        for _ in range(5):
            Xp = Xte.copy()
            Xp[f] = rng.permutation(Xp[f].values)
            incs.append(metrics(te, rf.predict_proba(Xp)[:, 1])["logloss"] - base_ll)
        imp.append(dict(driver=names[f], rf_permutation_importance=float(np.mean(incs))))
    imp = pd.DataFrame(imp).sort_values("rf_permutation_importance", ascending=False)
    imp.to_csv(f"{out_dir}/rf_importance.csv", index=False)

    json.dump({"random_forest": {**rf_best, "n_estimators": 500},
               "gradient_boosting": gb_best,
               "tuning": "fit Sep 2025-Feb 2026, validate Mar-May 2026, weighted log loss",
               "rf_grid_size": len(rf_log), "gb_grid_size": len(gb_log)},
              open(f"{out_dir}/tuned_params.json", "w"), indent=2, default=str)
    rf_log.sort_values("val_logloss").to_csv(f"{out_dir}/rf_tuning_log.csv", index=False)
    print("RF best", rf_best, "GB best", gb_best)
    print(comp.round(4).to_string(index=False))
    print(imp.round(5).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
