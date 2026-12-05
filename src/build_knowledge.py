"""
Assemble the analysis results into recommendations.csv and a plain-text
knowledge file that grounds the AI advisor in the app.

Outputs: data/recommendations.csv, data/advisor_knowledge.md
"""
import sys
import pandas as pd

RECS = {
    "P1": dict(priority=4, service="Keep the current structure; add alerts and saved quick links",
               detail="Well served. Offer email or text alerts for press releases and program "
                      "updates, and quick links to frequent tasks. Avoid redesigns that disrupt "
                      "familiar navigation.", ai="Low: optional search assistant"),
    "P2": dict(priority=5, service="Mobile shortcuts and deadline reminders",
               detail="Well served. Pin Grants and Loans entry points on mobile and offer "
                      "reminders for application deadlines.", ai="Low: notifications"),
    "P3": dict(priority=3, service="Guided 'start here' paths and plain-language summaries",
               detail="Average overall but struggles on Press Releases and Product of USA. Add a "
                      "short plain-language summary at the top of releases and guided paths to "
                      "programs.", ai="Medium: program-finder chatbot on desktop"),
    "P4": dict(priority=1, service="Mobile-first homepage with top tasks and a guided assistant",
               detail="Largest group and underserved on the Homepage, the biggest friction point "
                      "by volume. Put the top tasks above the fold on mobile, simplify the menu, "
                      "and add a conversational assistant or guided search for first-time "
                      "visitors.", ai="High: mobile homepage assistant"),
    "P5": dict(priority=2, service="Language support and clearer routing for international visitors",
               detail="Underserved on Press Releases, the Homepage and Grants and Loans. Offer "
                      "translated summaries and route visitors to the right agency content (for "
                      "example the Foreign Agricultural Service, the largest USDA site by "
                      "visits).", ai="High: multilingual assistant"),
}


def pct(x):
    return f"{x:.0%}"


def main(data):
    prof = pd.read_csv(f"{data}/profiles.csv")
    fm = pd.read_csv(f"{data}/friction_map.csv")
    rank = pd.read_csv(f"{data}/driver_ranking.csv")
    bot = pd.read_csv(f"{data}/bot_summary.csv", index_col=0)
    odds = pd.read_csv(f"{data}/model_odds_ratios.csv", index_col=0)
    ch = pd.read_csv(f"{data}/gsa_channels.csv")
    dom = pd.read_csv(f"{data}/gsa_top_domains.csv")
    md = pd.read_csv(f"{data}/gsa_monthly_device.csv")

    rec = pd.DataFrame([dict(profile_id=k, **v) for k, v in RECS.items()])
    rec = prof[["profile_id", "profile", "share_of_genuine", "engaged_rate", "status"]].merge(rec)
    rec.sort_values("priority").to_csv(f"{data}/recommendations.csv", index=False)

    tot = md.visits.sum()
    desk = md[md.device == "desktop"].visits.sum() / tot
    lines = ["# USDA web analytics: results for the AI advisor", "",
             "## System-wide (GSA analytics.usa.gov, Sep 8 2025 to Sep 8 2026)",
             f"- About {tot / 1e6:.0f} million visits across 135 USDA domains; {pct(desk)} desktop.",
             "- Top domains: " + "; ".join(f"{r.domain} {pct(r.share)}" for r in dom.head(5).itertuples()),
             "- Channels: " + "; ".join(f"{r.channel} {r.share:.1%}" for r in ch.head(5).itertuples()),
             "- In July and August 2026 the Radio page equals about 83-84% of usda.gov visits.", "",
             "## Bot screening (six pages, USDA GA4 export)",
             f"- {bot.sessions_flagged.sum() / bot.sessions.sum():.0%} of {bot.sessions.sum() / 1e6:.1f} "
             "million sessions are flagged as likely automated.",
             "- Method: daily rules (surge vs baseline, under 5% returning users, 98%+ desktop, odd "
             "views per session, about one session per user), a persistent-pattern rule for steady "
             "low-volume automation, and Isolation Forest as a second opinion. No bot labels exist.",
             ]
    for p, r in bot.iterrows():
        lines.append(f"- {p}: {pct(r.pct_flagged)} flagged; engaged rate {pct(r.engaged_rate_all)} "
                     f"all traffic vs {pct(r.engaged_rate_filtered)} genuine.")
    lines += ["", "## Predictive drivers of engaged sessions (genuine traffic)",
              "- Models: weighted logistic regression explains effects (odds ratios); a tuned Random "
              "Forest classifier is the best predictor and scores profile likelihoods; tuned gradient "
              "boosting is a check. Trained Sep 2025-May 2026, tested Jun-Sep 2026."]
    for r in rank.itertuples():
        lines.append(f"- {r.driver}: {r.deviance_share:.1%} of explained deviance")
    g = odds[odds.data == "genuine (filtered)"].odds_ratio
    u = odds[odds.data == "all traffic (unfiltered)"].odds_ratio
    lines += [f"- Odds ratios: Grants and Loans vs Homepage {g.filter(like='Grants').iloc[0]:.2f}; "
              f"Radio vs Homepage {g.filter(like='Radio').iloc[0]:.2f}; mobile vs desktop "
              f"{g.filter(like='mobile').iloc[0]:.2f}; US vs non-US {g['is_us']:.2f}; +10 points "
              f"returning share {g['ret_10']:.2f}; weekend {g['weekend']:.2f}.",
              f"- Without the bot filter, US vs non-US is {u['is_us']:.2f}: bots make foreign "
              "traffic look more engaged, so the filter reverses this conclusion."]
    comp = pd.read_csv(f"{data}/model_comparison.csv")
    for r in comp.itertuples():
        lines.append(f"- Test results, {r.model}: AUC {r.test_auc:.3f}, log loss {r.test_logloss:.3f}, "
                     f"segment error {r.segment_wmae:.3f} ({r.segment_error_cut_vs_baseline:.0%} lower "
                     "than the page-average baseline).")
    rfi = pd.read_csv(f"{data}/rf_importance.csv")
    lines.append("- Random Forest permutation importance order: " + ", ".join(rfi.driver) + ".")
    eda = pd.read_csv(f"{data}/eda_page_summary.csv")
    wd = pd.read_csv(f"{data}/eda_weekday.csv")
    wa = wd[wd.page == "All six pages"].set_index("weekday").engaged_rate
    rb = pd.read_csv(f"{data}/eda_returning_bins.csv")
    lines += ["", "## Exploratory analysis of the six pages (genuine traffic)"]
    for r in eda.itertuples():
        lines.append(f"- {r.page}: {r.genuine_sessions:,.0f} genuine sessions ({pct(r.genuine_share)} of "
                     f"all), {pct(r.engaged_rate)} engaged, {pct(r.mobile_share)} mobile, {pct(r.us_share)} "
                     f"US, returning share {pct(r.returning_share)}, average duration "
                     f"{r.avg_duration_sec:.0f} seconds.")
    lines.append(f"- Weekdays engage more than weekends: Monday {pct(wa['Mon'])}, Saturday "
                 f"{pct(wa['Sat'])}, Sunday {pct(wa['Sun'])}.")
    lines.append("- Engaged rate rises with returning-user share up to the 30-40% band: " + "; ".join(
        f"{r.band} returning {pct(r.engaged_rate)}" for r in rb.itertuples()) + ".")
    lines += ["", "## User profiles (groups of traffic, not individuals)"]
    for r in rec.sort_values("priority").itertuples():
        lines.append(f"- {r.profile} ({r.profile_id}): {pct(r.share_of_genuine)} of genuine sessions, "
                     f"{pct(r.engaged_rate)} engaged, {r.status}. Priority {r.priority}. "
                     f"Recommended service: {r.service}. {r.detail} AI priority: {r.ai}.")
    lines += ["", "## Friction points (profile x page, 5+ points below the page average)"]
    for r in fm[fm.friction_point == 1].sort_values("missed_engaged_sessions", ascending=False).itertuples():
        lines.append(f"- {r.profile_name} on {r.page}: {pct(r.engaged_rate)} vs page average "
                     f"{pct(r.page_average)} ({r.sessions:,.0f} sessions; about "
                     f"{r.missed_engaged_sessions:,.0f} missed engaged sessions).")
    lines += ["", "## Caveats",
              "- Engaged session (GA4) = 10+ seconds, 2+ page views, or a conversion; it is a proxy "
              "for self-service success, not task completion.",
              "- Data is aggregated by page, day, country and device; no session paths, referral "
              "source per page or entry page.",
              "- Radio is a pass-through page to audio, so low engagement there is partly expected.",
              "- Veterans and Product of USA have little data; read their numbers with caution."]
    open(f"{data}/advisor_knowledge.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1])
