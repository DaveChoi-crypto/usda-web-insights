"""
Exploratory data analysis of the six USDA pages (cleaned export with bot flags).

Outputs (data/):
  eda_page_summary.csv   per page: rows, sessions, share genuine, and genuine-traffic
                         engaged rate, mobile share, US share, returning share,
                         average duration, views per session
  eda_weekday.csv        genuine engaged rate by page and weekday
  eda_returning_bins.csv genuine engaged rate by returning-share band
  eda_cell_sizes.csv     distribution of sessions per cell (reporting granularity)
"""
import sys
import numpy as np
import pandas as pd

PAGES = ["Homepage", "Press Releases", "Radio", "Product of USA", "Grants and Loans", "Veterans"]


def main(model_csv, out_dir):
    d = pd.read_csv(model_csv, parse_dates=["date"])
    g = d[d.bot_flag == 0]
    rows = []
    for p in PAGES:
        a, x = d[d.page == p], g[g.page == p]
        s = x.sessions.sum()
        rows.append(dict(page=p, rows=len(a), sessions=a.sessions.sum(),
                         genuine_share=s / a.sessions.sum(), genuine_sessions=s,
                         engaged_rate=x.engaged_sessions.sum() / s,
                         mobile_share=x.loc[x.device == "mobile", "sessions"].sum() / s,
                         us_share=x.loc[x.is_us == 1, "sessions"].sum() / s,
                         returning_share=x.returning_users.sum() / x.total_users.sum(),
                         avg_duration_sec=x.duration_sec.sum() / s,
                         views_per_session=x.views.sum() / s,
                         first_date=a.date.min().date(), countries=a.country.nunique()))
    pd.DataFrame(rows).to_csv(f"{out_dir}/eda_page_summary.csv", index=False)

    wd = g.assign(weekday=g.date.dt.day_name().str[:3], dn=g.date.dt.dayofweek).groupby(
        ["page", "dn", "weekday"])[["sessions", "engaged_sessions"]].sum().reset_index()
    allp = wd.groupby(["dn", "weekday"])[["sessions", "engaged_sessions"]].sum().reset_index()
    allp["page"] = "All six pages"
    wd = pd.concat([wd, allp])
    wd["engaged_rate"] = wd.engaged_sessions / wd.sessions
    wd.sort_values(["page", "dn"]).to_csv(f"{out_dir}/eda_weekday.csv", index=False)

    rs = np.where(g.total_users > 0, g.returning_users / g.total_users, 0)
    bands = pd.cut(rs, [-0.01, 0.1, 0.2, 0.3, 0.4, 1.0],
                   labels=["0-10%", "10-20%", "20-30%", "30-40%", "40%+"])
    rb = g.assign(band=bands).groupby("band", observed=True)[["sessions", "engaged_sessions"]].sum()
    rb["engaged_rate"] = rb.engaged_sessions / rb.sessions
    rb["share_of_sessions"] = rb.sessions / rb.sessions.sum()
    rb.to_csv(f"{out_dir}/eda_returning_bins.csv")

    cs = d.sessions
    pd.DataFrame({"statistic": ["cells", "median sessions", "share of cells with 14 sessions",
                                "share of cells under 100 sessions", "smallest step"],
                  "value": [len(cs), cs.median(), (cs == 14).mean(), (cs < 100).mean(),
                            float(np.diff(np.unique(cs))[:5].min())]}).to_csv(
        f"{out_dir}/eda_cell_sizes.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(rb.round(3)); print(pd.read_csv(f"{out_dir}/eda_cell_sizes.csv"))
    print(wd[wd.page == "All six pages"][["weekday", "engaged_rate", "sessions"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
