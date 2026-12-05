"""
Screen likely automated traffic in the cleaned USDA export.

No bot labels exist, so the filter combines transparent rules with an
unsupervised anomaly detector (Isolation Forest), as planned at the midterm.

Screening unit: page x country x day (all devices combined).
Engagement is deliberately NOT used as a screening feature, because
engaged-session rate is the target of the predictive model.

Signals (each is 0/1, only for cells with >= GATE sessions):
  surge    sessions >= SURGE x the page-country baseline
           (baseline = median daily sessions for that page and country,
            Sep 2025-Mar 2026, floor of 14 = one reporting unit)
  no_ret   returning users < 5% of users
  desk     desktop share >= 98%
  odd_vps  views per session < 0.5 or > 5 (sessions with almost no page views,
           or crawler-like page depth)
  one_spu  sessions per user <= 1.02
Rule flag : at least MIN_SIGNALS signals.
Persistent flag: a page-country with >= 5,000 sessions over the year whose
           returning share is < 2% and that is either >= 95% desktop or has odd
           views per session. All its days are flagged; this catches steady
           low-volume automation that never passes the daily volume gate.
IF flag   : Isolation Forest outlier on the same features (contamination 5%).
Final flag: rule flag, persistent flag, or IF outlier with at least
           MIN_SIGNALS - 1 signals.

Outputs
  data/screen_cells.csv   one row per page-country-day with signals and flags
  data/usda_model.csv     cleaned device-level rows with bot_flag attached
  data/bot_summary.csv    sessions flagged and engaged rate with/without filter
  data/bot_sensitivity.csv share of sessions flagged under other thresholds
"""
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

GATE, SURGE, MIN_SIGNALS = 140, 10, 3
NUM = ["active_users", "total_users", "returning_users", "sessions", "engaged_sessions",
       "event_count", "exits", "views", "duration_sec", "bounces"]
FEATURES = ["log_sessions", "log_surge", "ret_share", "desk_share", "vps", "spu"]


def build_cells(d):
    c = d.groupby(["page", "country", "date"])[NUM].sum().reset_index()
    desk = d[d.device == "desktop"].groupby(["page", "country", "date"]).sessions.sum()
    c = c.join(desk.rename("desk_sessions"), on=["page", "country", "date"])
    c["desk_sessions"] = c.desk_sessions.fillna(0)
    c["desk_share"] = c.desk_sessions / c.sessions
    c["ret_share"] = np.where(c.total_users > 0, c.returning_users / c.total_users, 0.0)
    c["spu"] = np.where(c.total_users > 0, c.sessions / c.total_users, 1.0)
    c["vps"] = c.views / c.sessions
    base = (c[c.date < "2026-04-01"].groupby(["page", "country"]).sessions.median()
            .rename("baseline"))
    c = c.join(base, on=["page", "country"])
    c["baseline"] = c.baseline.fillna(14).clip(lower=14)
    c["surge_ratio"] = c.sessions / c.baseline
    c["log_sessions"] = np.log1p(c.sessions)
    c["log_surge"] = np.log(c.surge_ratio)
    return c


def flag(c, gate=GATE, surge=SURGE, min_signals=MIN_SIGNALS, seed=0):
    c = c.copy()
    big = c.sessions >= gate
    c["s_surge"] = (big & (c.surge_ratio >= surge)).astype(int)
    c["s_no_ret"] = (big & (c.ret_share < 0.05)).astype(int)
    c["s_desk"] = (big & (c.desk_share >= 0.98)).astype(int)
    c["s_odd_vps"] = (big & ((c.vps < 0.5) | (c.vps > 5))).astype(int)
    c["s_one_spu"] = (big & (c.spu <= 1.02)).astype(int)
    sig = ["s_surge", "s_no_ret", "s_desk", "s_odd_vps", "s_one_spu"]
    c["n_signals"] = c[sig].sum(axis=1)
    c["rule_flag"] = (c.n_signals >= min_signals).astype(int)
    c["if_flag"] = 0
    X = c.loc[big, FEATURES]
    iso = IsolationForest(n_estimators=300, contamination=0.05, random_state=seed)
    c.loc[big, "if_flag"] = (iso.fit_predict(X) == -1).astype(int)
    pc = c.groupby(["page", "country"])[["sessions", "returning_users", "total_users",
                                          "desk_sessions", "views"]].sum()
    pc_vps = pc.views / pc.sessions
    persistent = ((pc.sessions >= 5000) & (pc.returning_users / pc.total_users < 0.02) &
                  ((pc.desk_sessions / pc.sessions >= 0.95) | (pc_vps < 0.5) | (pc_vps > 5)))
    c = c.join(persistent.astype(int).rename("persistent_flag"), on=["page", "country"])
    c["bot_flag"] = ((c.rule_flag == 1) | (c.persistent_flag == 1) |
                     ((c.if_flag == 1) & (c.n_signals >= min_signals - 1))).astype(int)
    return c


def summarize(c):
    g = c.groupby("page")
    out = pd.DataFrame({
        "sessions": g.sessions.sum(),
        "sessions_flagged": c[c.bot_flag == 1].groupby("page").sessions.sum(),
        "engaged_rate_all": g.engaged_sessions.sum() / g.sessions.sum(),
    }).fillna(0)
    keep = c[c.bot_flag == 0].groupby("page")
    out["engaged_rate_filtered"] = keep.engaged_sessions.sum() / keep.sessions.sum()
    out["pct_flagged"] = out.sessions_flagged / out.sessions
    return out


def main(clean_csv, out_dir):
    d = pd.read_csv(clean_csv, parse_dates=["date"])
    cells = flag(build_cells(d))
    cells.to_csv(f"{out_dir}/screen_cells.csv", index=False)
    summ = summarize(cells)
    summ.to_csv(f"{out_dir}/bot_summary.csv")
    keys = cells[["page", "country", "date", "bot_flag", "n_signals", "rule_flag",
                  "persistent_flag", "if_flag"]]
    d.merge(keys, on=["page", "country", "date"], how="left").to_csv(
        f"{out_dir}/usda_model.csv", index=False)
    rows = []
    base_cells = build_cells(d)
    for gate in (70, 140, 280):
        for surge in (5, 10, 20):
            for k in (2, 3, 4):
                s = summarize(flag(base_cells, gate, surge, k))
                for page, r in s.iterrows():
                    rows.append(dict(gate=gate, surge=surge, min_signals=k, page=page,
                                     pct_flagged=r.pct_flagged,
                                     engaged_rate_filtered=r.engaged_rate_filtered))
    pd.DataFrame(rows).to_csv(f"{out_dir}/bot_sensitivity.csv", index=False)
    print(summ.round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
