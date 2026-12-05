"""
Summarize the system-wide USDA data from the GSA Digital Analytics Program API
(agency "agriculture", 2025-09-08 to 2026-09-08; pulled with src/gsa_pull.py).

The traffic-source report contains exact duplicate records (same date, source,
channel and visits under different ids). They are removed here; afterwards the
annual total matches the device report within 0.1%.

Outputs (data/):
  gsa_daily.csv            visits per day (device report)
  gsa_monthly_device.csv   visits per month and device
  gsa_top_domains.csv      top 15 USDA domains by visits
  gsa_channels.csv         visits by channel group (deduplicated)
  gsa_monthly_channel.csv  visits per month and channel group
  gsa_ai_referrers.csv     visits referred by AI assistants
  gsa_usda_gov_radio.csv   usda.gov visits per month vs Radio page sessions (USDA export)
"""
import sys
import pandas as pd

AI = {"ChatGPT": "chatgpt", "Gemini": "gemini", "Claude": "claude", "Perplexity": "perplexity",
      "Copilot": "copilot"}


def main(gsa_dir, clean_csv, out_dir):
    dev = pd.read_csv(f"{gsa_dir}/device.csv", parse_dates=["date"])
    site = pd.read_csv(f"{gsa_dir}/site.csv", parse_dates=["date"])
    ts = pd.read_csv(f"{gsa_dir}/traffic-source.csv", parse_dates=["date"])
    ts = ts.drop_duplicates(subset=[c for c in ts.columns if c != "id"])

    dev.groupby("date").visits.sum().rename("visits").to_csv(f"{out_dir}/gsa_daily.csv")
    dev["month"] = dev.date.dt.strftime("%Y-%m")
    dev["device"] = dev.device.replace({"(other)": "other", "smart tv": "other"})
    dev.groupby(["month", "device"]).visits.sum().reset_index().to_csv(
        f"{out_dir}/gsa_monthly_device.csv", index=False)

    dom = site.groupby("domain").visits.sum().sort_values(ascending=False)
    top = dom.head(15).reset_index()
    top["share"] = top.visits / dom.sum()
    top.to_csv(f"{out_dir}/gsa_top_domains.csv", index=False)

    ch = ts.groupby("session_default_channel_group").visits.sum().sort_values(ascending=False)
    ch = ch.reset_index().rename(columns={"session_default_channel_group": "channel"})
    ch["share"] = ch.visits / ch.visits.sum()
    ch.to_csv(f"{out_dir}/gsa_channels.csv", index=False)
    ts["month"] = ts.date.dt.strftime("%Y-%m")
    ts.groupby(["month", "session_default_channel_group"]).visits.sum().reset_index().rename(
        columns={"session_default_channel_group": "channel"}).to_csv(
        f"{out_dir}/gsa_monthly_channel.csv", index=False)

    src = ts.source.fillna("").str.lower()
    ai = pd.DataFrame([dict(assistant=k, visits=ts.loc[src.str.contains(v), "visits"].sum())
                       for k, v in AI.items()]).sort_values("visits", ascending=False)
    ai["share_of_all_visits"] = ai.visits / ts.visits.sum()
    ai.to_csv(f"{out_dir}/gsa_ai_referrers.csv", index=False)

    usda = site[site.domain == "usda.gov"].copy()
    usda["month"] = usda.date.dt.strftime("%Y-%m")
    u = usda.groupby("month").visits.sum().rename("usda_gov_visits")
    c = pd.read_csv(clean_csv, parse_dates=["date"])
    r = c[c.page == "Radio"].assign(month=lambda x: x.date.dt.strftime("%Y-%m"))
    r = r.groupby("month").sessions.sum().rename("radio_sessions")
    out = pd.concat([u, r], axis=1).fillna(0)
    out["radio_share"] = out.radio_sessions / out.usda_gov_visits
    out.to_csv(f"{out_dir}/gsa_usda_gov_radio.csv")

    print(f"total visits {dev.visits.sum():,.0f}; domains {dom.size}; "
          f"desktop {dev[dev.device == 'desktop'].visits.sum() / dev.visits.sum():.3f}")
    print(ch.round(3).to_string(index=False))
    print(ai.round(4).to_string(index=False))
    print(top.head(5).round(3).to_string(index=False))
    print(out.round(3).tail(4).to_string())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
