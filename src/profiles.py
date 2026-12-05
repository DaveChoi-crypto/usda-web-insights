"""
Build user profiles from the predictive drivers and map where they struggle.

Profiles use the three strongest visitor-level drivers from the model
(returning-user share, US vs non-US, device). The data is aggregated, so a
profile is a group of page-day-country-device cells, not a set of individuals.
A cell is "returning-heavy" when 25% or more of its users are returning users
(about the session-weighted median, 23%).

  P1 Returning US desktop    US, desktop/tablet, returning-heavy
  P2 Returning US mobile     US, mobile, returning-heavy
  P3 New US desktop          US, desktop/tablet, mostly new
  P4 New US mobile           US, mobile, mostly new
  P5 International           outside the US, any device

Likelihood of an engaged session per profile = session-weighted mean of the
tuned Random Forest prediction (best model in src/model_tuned.py, refit on all
genuine traffic of the four modeled pages); observed rates are reported beside it.

Friction map: profile x page observed engaged rate on genuine traffic. A cell is
a friction point when it has 1,000+ sessions and sits 5+ points below that
page's own average. "Missed engaged sessions" = sessions x shortfall versus the
page average, used to rank friction points by size.

Outputs: data/profiles.csv, data/friction_map.csv
"""
import json
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from model import prepare  # noqa: E402
from model_tuned import encode, expand  # noqa: E402

PROFILE_NAMES = {
    "P1": "Returning US desktop", "P2": "Returning US mobile", "P3": "New US desktop",
    "P4": "New US mobile", "P5": "International",
}
ALL_PAGES = ["Homepage", "Press Releases", "Radio", "Product of USA", "Grants and Loans", "Veterans"]


def assign(d):
    ret = np.where(d.total_users > 0, d.returning_users / d.total_users, 0)
    mobile = d.device == "mobile"
    fam = ret >= 0.25
    p = np.select([d.is_us == 0, fam & ~mobile, fam & mobile, ~fam & ~mobile],
                  ["P5", "P1", "P2", "P3"], default="P4")
    return pd.Series(p, index=d.index)


def main(model_csv, out_dir):
    raw = pd.read_csv(model_csv, parse_dates=["date"])
    gen = raw[raw.bot_flag == 0].copy()
    gen["ret_share"] = np.where(gen.total_users > 0, gen.returning_users / gen.total_users, 0)
    gen["profile"] = assign(gen)

    # tuned Random Forest likelihood on the four modeled pages
    m = prepare(gen)
    params = json.load(open(f"{out_dir}/tuned_params.json"))["random_forest"]
    Xe, ye, we = expand(m)
    rf = RandomForestClassifier(n_jobs=-1, random_state=0, **params).fit(Xe, ye, sample_weight=we)
    gen.loc[m.index, "pred"] = rf.predict_proba(encode(m))[:, 1]

    tot = gen.sessions.sum()
    rows = []
    for pid, g in gen.groupby("profile"):
        mod = g.dropna(subset=["pred"])
        top = g.groupby("page").sessions.sum().sort_values(ascending=False)
        rows.append(dict(
            profile_id=pid, profile=PROFILE_NAMES[pid], sessions=g.sessions.sum(),
            share_of_genuine=g.sessions.sum() / tot,
            engaged_rate=g.engaged_sessions.sum() / g.sessions.sum(),
            predicted_likelihood=np.average(mod.pred, weights=mod.sessions),
            returning_share=g.returning_users.sum() / g.total_users.sum(),
            mobile_share=g.loc[g.device == "mobile", "sessions"].sum() / g.sessions.sum(),
            top_pages=", ".join(f"{p} ({s / g.sessions.sum():.0%})" for p, s in top.head(3).items()),
        ))
    prof = pd.DataFrame(rows)
    overall = gen.engaged_sessions.sum() / tot
    prof["status"] = np.where(prof.engaged_rate >= overall + 0.03, "well served",
                              np.where(prof.engaged_rate <= overall - 0.03, "underserved", "average"))
    prof.to_csv(f"{out_dir}/profiles.csv", index=False)

    page_avg = gen.groupby("page").apply(lambda g: g.engaged_sessions.sum() / g.sessions.sum())
    fm = gen.groupby(["profile", "page"]).agg(sessions=("sessions", "sum"),
                                              engaged=("engaged_sessions", "sum")).reset_index()
    fm["engaged_rate"] = fm.engaged / fm.sessions
    fm["page_average"] = fm.page.map(page_avg)
    fm["gap_vs_page"] = fm.engaged_rate - fm.page_average
    fm["low_data"] = (fm.sessions < 1000).astype(int)
    fm["friction_point"] = ((fm.sessions >= 1000) & (fm.gap_vs_page <= -0.05)).astype(int)
    fm["missed_engaged_sessions"] = (-fm.gap_vs_page).clip(lower=0) * fm.sessions
    fm["profile_name"] = fm.profile.map(PROFILE_NAMES)
    fm.drop(columns="engaged").to_csv(f"{out_dir}/friction_map.csv", index=False)

    print(f"overall genuine engaged rate {overall:.3f}")
    print(prof.round(3).to_string(index=False))
    print(fm[fm.friction_point == 1].sort_values("missed_engaged_sessions", ascending=False)
          [["profile_name", "page", "sessions", "engaged_rate", "page_average", "gap_vs_page",
            "missed_engaged_sessions"]]
          .round(3).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
