"""
USDA Web Insights: interactive app for the QM 389 final project (Team 5).

Views
  1. USDA overview      system-wide traffic from GSA analytics.usa.gov
  1b. Six-page explorer exploratory analysis of the six pages with filters
  2. Bot screening      how automated traffic was separated from genuine visitors
  3. Predictive drivers ranked factors behind engaged sessions
  4. User profiles      profiles built from the drivers, with service recommendations
  5. Friction map       where each profile struggles across the six pages
  6. AI advisor         chatbot grounded in the analysis results

All numbers come from the precomputed files in data/ (see README for how they
are produced). The AI advisor calls the Groq API when GROQ_API_KEY is set in
Streamlit secrets or the environment; without a key it answers from the
analysis summary in offline mode, so the demo never breaks.
"""
import os
import re
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

DATA = Path(__file__).parent / "data"
BLUE, ORANGE, AQUA, YELLOW, GRAY, INK = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#c3c2b7", "#52514e"
GREEN = "#2f7d4f"
PAGES = ["Homepage", "Press Releases", "Radio", "Product of USA", "Grants and Loans", "Veterans"]
STATUS_COLOR = {"well served": GREEN, "average": GRAY, "underserved": ORANGE}

st.set_page_config(page_title="USDA Web Insights", page_icon="🌾", layout="wide")


# ---------- data ----------
@st.cache_data
def load():
    f = lambda name, **kw: pd.read_csv(DATA / name, **kw)  # noqa: E731
    d = dict(
        monthly_device=f("gsa_monthly_device.csv"),
        channels=f("gsa_channels.csv"),
        monthly_channel=f("gsa_monthly_channel.csv"),
        domains=f("gsa_top_domains.csv"),
        ai=f("gsa_ai_referrers.csv"),
        radio=f("gsa_usda_gov_radio.csv"),
        bot=f("bot_summary.csv", index_col=0),
        sens=f("bot_sensitivity.csv"),
        cells=f("screen_cells.csv", parse_dates=["date"],
                usecols=["page", "country", "date", "sessions", "engaged_sessions", "bot_flag"]),
        rank=f("driver_ranking.csv"),
        odds=f("model_odds_ratios.csv", index_col=0),
        val=f("model_validation.csv"),
        profiles=f("profiles.csv"),
        recs=f("recommendations.csv"),
        fm=f("friction_map.csv"),
        cmp=f("model_comparison.csv"),
        rfi=f("rf_importance.csv"),
        eda=f("eda_page_summary.csv"),
        rows=f("usda_model.csv", parse_dates=["date"],
               usecols=["page", "date", "device", "is_us", "sessions", "engaged_sessions",
                        "total_users", "returning_users", "bot_flag"]),
    )
    d["knowledge"] = (DATA / "advisor_knowledge.md").read_text()
    return d


D = load()


def style(fig, h=380):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=40, b=10), plot_bgcolor="#fcfcfb",
                      paper_bgcolor="rgba(0,0,0,0)", font=dict(color=INK),
                      legend=dict(orientation="h", y=1.08, x=0, title=None))
    fig.update_xaxes(showgrid=False, title=None)
    fig.update_yaxes(gridcolor="#e1e0d9", title=None)
    return fig


# ---------- header ----------
st.title("USDA Web Insights")
st.caption("Team 5 · QM 389 final project · USDA public websites, Sep 8 2025 to Sep 8 2026")

bot = D["bot"]
prof = D["profiles"]
top_profile = D["recs"].sort_values("priority").iloc[0]
k1, k2, k3, k4 = st.columns(4)
k1.metric("USDA-wide visits (GSA)", f"{D['monthly_device'].visits.sum() / 1e6:.0f}M")
k2.metric("Six-page sessions flagged as bots",
          f"{bot.sessions_flagged.sum() / bot.sessions.sum():.0%}")
k3.metric("Strongest driver", D["rank"].iloc[0].driver.replace(" (page)", ""))
k4.metric("Top-priority profile", top_profile.profile)

tabs = st.tabs(["USDA overview", "Six-page explorer", "Bot screening", "Predictive drivers",
                "User profiles", "Friction map", "AI advisor"])

# ---------- 1. overview ----------
with tabs[0]:
    st.subheader("System-wide traffic across USDA sites")
    md = D["monthly_device"]
    months = sorted(md.month.unique())
    c1, c2 = st.columns([3, 2])
    rng = c1.select_slider("Months", options=months, value=(months[0], months[-1]))
    devs = c2.multiselect("Devices", sorted(md.device.unique()), default=sorted(md.device.unique()))
    sel = md[(md.month >= rng[0]) & (md.month <= rng[1]) & md.device.isin(devs)]
    a, b = st.columns(2)
    fig = px.bar(sel, x="month", y="visits", color="device", title="Monthly visits by device",
                 color_discrete_map={"desktop": BLUE, "mobile": ORANGE, "tablet": AQUA,
                                     "other": GRAY})
    a.plotly_chart(style(fig), use_container_width=True)
    ch = D["channels"].head(6).sort_values("share")
    fig = px.bar(ch, x="share", y="channel", orientation="h", title="How visitors arrive (channel)",
                 text=ch.share.map(lambda v: f"{v:.1%}"), color_discrete_sequence=[BLUE])
    fig.update_xaxes(tickformat=".0%")
    b.plotly_chart(style(fig), use_container_width=True)
    a, b = st.columns(2)
    dm = D["domains"].head(10).sort_values("share")
    fig = px.bar(dm, x="share", y="domain", orientation="h", title="Top 10 USDA domains by visits",
                 text=dm.share.map(lambda v: f"{v:.1%}"), color_discrete_sequence=[BLUE])
    fig.update_xaxes(tickformat=".0%")
    a.plotly_chart(style(fig), use_container_width=True)
    r = D["radio"]
    fig = go.Figure()
    fig.add_bar(x=r.month, y=r.usda_gov_visits - r.radio_sessions.clip(upper=r.usda_gov_visits),
                name="Other usda.gov pages", marker_color=GRAY)
    fig.add_bar(x=r.month, y=r.radio_sessions.clip(upper=r.usda_gov_visits),
                name="Radio page", marker_color=ORANGE)
    fig.update_layout(barmode="stack", title="Radio page share of usda.gov visits (approximate)")
    b.plotly_chart(style(fig), use_container_width=True)
    ai_total = D["ai"].visits.sum()
    st.info(f"AI assistants referred about {ai_total / 1e6:.1f} million visits "
            f"({ai_total / D['channels'].visits.sum():.1%} of all visits); "
            f"{D['ai'].iloc[0].assistant} accounts for {D['ai'].iloc[0].visits / ai_total:.0%}. "
            "The Radio comparison uses two different Analytics properties, so shares are approximate.")

# ---------- 1b. six-page explorer (EDA) ----------
with tabs[1]:
    st.subheader("Explore the six pages")
    st.caption("Exploratory view of the USDA GA4 export. Filters apply to every chart on this tab.")
    r = D["rows"]
    c1, c2, c3, c4 = st.columns([3, 2, 1.4, 1.6])
    pages = c1.multiselect("Pages", PAGES, default=PAGES)
    devs = c2.multiselect("Devices", ["desktop", "mobile", "tablet", "smart tv"],
                          default=["desktop", "mobile", "tablet", "smart tv"])
    geo = c3.radio("Visitors", ["All", "US", "Non-US"], horizontal=False)
    traffic = c4.radio("Traffic", ["Genuine only", "All traffic"], horizontal=False)
    f = r[r.page.isin(pages) & r.device.isin(devs)]
    if geo != "All":
        f = f[f.is_us == (1 if geo == "US" else 0)]
    if traffic == "Genuine only":
        f = f[f.bot_flag == 0]
    if f.empty:
        st.warning("No data for this selection.")
    else:
        s = f.sessions.sum()
        a, b, c, d = st.columns(4)
        a.metric("Sessions", f"{s:,.0f}")
        b.metric("Engaged rate", f"{f.engaged_sessions.sum() / s:.1%}")
        c.metric("Mobile share", f"{f.loc[f.device == 'mobile', 'sessions'].sum() / s:.0%}")
        d.metric("Returning-user share", f"{f.returning_users.sum() / max(f.total_users.sum(), 1):.0%}")
        f = f.assign(month=f.date.dt.strftime("%Y-%m"))
        mm = f.groupby(["month", "page"]).agg(sessions=("sessions", "sum"),
                                              engaged=("engaged_sessions", "sum")).reset_index()
        mm["engaged_rate"] = mm.engaged / mm.sessions
        left, right = st.columns(2)
        log = left.toggle("Log scale", value=True)
        fig = px.line(mm, x="month", y="sessions", color="page", markers=True, log_y=log,
                      title="Monthly sessions by page")
        left.plotly_chart(style(fig), use_container_width=True)
        fig = px.line(mm[mm.sessions >= 500], x="month", y="engaged_rate", color="page", markers=True,
                      title="Monthly engaged-session rate (months with 500+ sessions)")
        fig.update_yaxes(tickformat=".0%")
        right.write("")
        right.plotly_chart(style(fig), use_container_width=True)
        left, right = st.columns(2)
        wd = f.assign(dn=f.date.dt.dayofweek, weekday=f.date.dt.day_name().str[:3]).groupby(
            ["dn", "weekday"])[["sessions", "engaged_sessions"]].sum().reset_index()
        wd["engaged_rate"] = wd.engaged_sessions / wd.sessions
        fig = px.bar(wd, x="weekday", y="engaged_rate", title="Engaged rate by weekday",
                     color=wd.dn.ge(5).map({True: "weekend", False: "weekday"}),
                     color_discrete_map={"weekday": BLUE, "weekend": GRAY},
                     text=wd.engaged_rate.map(lambda v: f"{v:.0%}"))
        fig.update_yaxes(tickformat=".0%")
        left.plotly_chart(style(fig), use_container_width=True)
        ret = (f.returning_users / f.total_users.where(f.total_users > 0)).fillna(0)
        band = pd.cut(ret, [-0.01, 0.1, 0.2, 0.3, 0.4, 1.0],
                      labels=["0-10%", "10-20%", "20-30%", "30-40%", "40%+"])
        rb = f.assign(band=band).groupby("band", observed=True)[["sessions", "engaged_sessions"]].sum()
        rb = rb.reset_index()
        rb["engaged_rate"] = rb.engaged_sessions / rb.sessions
        fig = px.bar(rb, x="band", y="engaged_rate", title="Engaged rate by returning-user share",
                     text=rb.engaged_rate.map(lambda v: f"{v:.0%}"), color_discrete_sequence=[BLUE])
        fig.update_yaxes(tickformat=".0%")
        right.plotly_chart(style(fig), use_container_width=True)
    e = D["eda"].copy()
    e = e[["page", "sessions", "genuine_share", "engaged_rate", "mobile_share", "us_share",
           "returning_share", "avg_duration_sec", "views_per_session", "countries"]]
    e.columns = ["Page", "All sessions", "Genuine share", "Engaged rate (genuine)", "Mobile share",
                 "US share", "Returning share", "Avg duration (s)", "Views per session", "Countries"]
    st.markdown("**Page summary** (genuine traffic unless noted)")
    st.dataframe(e.style.format({"All sessions": "{:,.0f}", "Genuine share": "{:.0%}",
                                 "Engaged rate (genuine)": "{:.0%}", "Mobile share": "{:.0%}",
                                 "US share": "{:.0%}", "Returning share": "{:.0%}",
                                 "Avg duration (s)": "{:.0f}", "Views per session": "{:.2f}"}),
                 hide_index=True, use_container_width=True)

# ---------- 2. bot screening ----------
with tabs[2]:
    st.subheader("Separating genuine visitors from automated traffic")
    st.markdown("Rules (surge, almost no returning users, desktop-only, odd page depth, one session "
                "per user) plus a persistent-pattern rule, with Isolation Forest as a second "
                "opinion. No bot labels exist, so every result is shown with and without the filter.")
    s = D["sens"]
    c1, c2, c3 = st.columns(3)
    gate = c1.select_slider("Daily volume gate (sessions)", [70, 140, 280], value=140)
    surge = c2.select_slider("Surge threshold (x baseline)", [5, 10, 20], value=10)
    k = c3.select_slider("Signals needed", [2, 3, 4], value=3)
    ss = s[(s.gate == gate) & (s.surge == surge) & (s.min_signals == k)].set_index("page")
    ss = ss.reindex(PAGES)
    fig = px.bar(ss.reset_index(), x="page", y="pct_flagged", title="Share of sessions flagged",
                 text=ss.pct_flagged.map(lambda v: f"{v:.0%}").values,
                 color_discrete_sequence=[ORANGE])
    fig.update_traces(textposition="outside")
    fig.update_yaxes(tickformat=".0%", range=[0, 1.08])
    a, b = st.columns(2)
    a.plotly_chart(style(fig), use_container_width=True)
    comp = pd.DataFrame({"page": PAGES,
                         "All traffic": bot.reindex(PAGES).engaged_rate_all.values,
                         "Genuine only": ss.engaged_rate_filtered.values})
    comp = comp.melt("page", var_name="data", value_name="rate")
    fig = px.bar(comp, x="page", y="rate", color="data", barmode="group",
                 title="Engaged-session rate with and without the filter",
                 color_discrete_map={"All traffic": GRAY, "Genuine only": BLUE})
    fig.update_yaxes(tickformat=".0%")
    b.plotly_chart(style(fig), use_container_width=True)
    page = st.selectbox("Monthly view for page", PAGES, index=2)
    c = D["cells"][D["cells"].page == page].copy()
    c["month"] = c.date.dt.strftime("%Y-%m")
    c["traffic"] = c.bot_flag.map({0: "Genuine", 1: "Flagged as automated"})
    mm = c.groupby(["month", "traffic"]).sessions.sum().reset_index()
    fig = px.bar(mm, x="month", y="sessions", color="traffic", title=f"{page}: monthly sessions",
                 color_discrete_map={"Genuine": BLUE, "Flagged as automated": ORANGE})
    st.plotly_chart(style(fig, 360), use_container_width=True)
    st.caption("Default setting: gate 140, surge 10x, 3 signals. Radio stays above two thirds "
               "flagged under all 27 settings tested.")

# ---------- 3. drivers ----------
with tabs[3]:
    st.subheader("What drives an engaged session")
    rk = D["rank"].sort_values("deviance_share")
    a, b = st.columns(2)
    fig = px.bar(rk, x="deviance_share", y="driver", orientation="h",
                 title="Ranked drivers (share of explained deviance, logistic model)",
                 text=rk.deviance_share.map(lambda v: f"{v:.1%}"), color_discrete_sequence=[BLUE])
    fig.update_traces(textposition="outside")
    fig.update_xaxes(tickformat=".0%", range=[0, 0.52])
    a.plotly_chart(style(fig), use_container_width=True)
    o = D["odds"].copy()
    labels = {"C(page, Treatment('Homepage'))[T.Grants and Loans]": "Grants and Loans vs Homepage",
              "C(page, Treatment('Homepage'))[T.Press Releases]": "Press Releases vs Homepage",
              "C(page, Treatment('Homepage'))[T.Radio]": "Radio vs Homepage",
              "C(device, Treatment('desktop'))[T.mobile]": "Mobile vs desktop",
              "is_us": "US vs non-US", "ret_10": "Returning share +10 pts",
              "weekend": "Weekend vs weekday"}
    o = o[o.index.isin(labels)].copy()
    o["factor"] = o.index.map(labels)
    show_raw = b.toggle("Compare with unfiltered data (bots included)", value=True)
    if not show_raw:
        o = o[o.data == "genuine (filtered)"]
    fig = px.scatter(o, x="odds_ratio", y="factor", color="data", log_x=True,
                     title="Odds of an engaged session (1 = no effect)",
                     color_discrete_map={"genuine (filtered)": BLUE,
                                         "all traffic (unfiltered)": GRAY})
    fig.add_vline(x=1, line_color=INK, line_dash="dot")
    fig.update_xaxes(tickvals=[0.25, 0.5, 1, 2, 3], ticktext=["0.25", "0.5", "1", "2", "3"])
    fig.update_traces(marker_size=12)
    b.plotly_chart(style(fig), use_container_width=True)
    st.markdown("**Key reading.** Content area matters most: Grants and Loans has about twice the "
                "odds of an engaged session compared with the Homepage. Returning visitors and US "
                "visitors engage more; mobile and weekend visits engage less. With bots included, "
                "US visitors look *less* engaged than foreign visitors; the filter reverses that.")
    left, right = st.columns([3, 2])
    v = D["cmp"][["model", "test_auc", "test_logloss", "test_brier", "segment_wmae",
                  "segment_error_cut_vs_baseline"]].copy()
    v["segment_error_cut_vs_baseline"] = 0.0 - v.segment_error_cut_vs_baseline + 0.0
    v.columns = ["Model", "AUC", "Log loss", "Brier score", "Segment error (wMAE)",
                 "Segment error vs baseline"]
    left.markdown("**Model comparison** (train Sep 2025 to May 2026, test Jun to Sep 2026; "
                  "Random Forest and boosting tuned on a time-based validation split)")
    left.dataframe(v.style.format({"AUC": "{:.3f}", "Log loss": "{:.3f}", "Brier score": "{:.3f}",
                                   "Segment error (wMAE)": "{:.3f}",
                                   "Segment error vs baseline": "{:+.0%}"}),
                   hide_index=True, use_container_width=True)
    left.caption("The tuned Random Forest is the best predictor (lowest log loss, Brier score and "
                 "segment error) and scores the profile likelihoods. The logistic model is kept "
                 "because its odds ratios are easy to explain.")
    ri = D["rfi"].sort_values("rf_permutation_importance")
    fig = px.bar(ri, x="rf_permutation_importance", y="driver", orientation="h",
                 title="Random Forest permutation importance", color_discrete_sequence=[BLUE])
    right.plotly_chart(style(fig, 300), use_container_width=True)

# ---------- 4. profiles ----------
with tabs[4]:
    st.subheader("User profiles and recommended services")
    st.caption("Profiles are groups of traffic built from the top drivers (returning share, US vs "
               "international, device). The data is aggregated, so profiles describe traffic "
               "segments, not individual people.")
    recs = D["recs"].merge(prof[["profile_id", "predicted_likelihood", "returning_share",
                                 "mobile_share", "top_pages"]], on="profile_id")
    recs = recs.sort_values("priority")
    fig = px.bar(recs.sort_values("engaged_rate"), x="engaged_rate", y="profile", orientation="h",
                 color="status", color_discrete_map=STATUS_COLOR,
                 text=recs.sort_values("engaged_rate").engaged_rate.map(lambda v: f"{v:.0%}"),
                 title="Engaged-session rate by profile (genuine traffic)")
    fig.update_xaxes(tickformat=".0%", range=[0, 0.8])
    overall = D["cells"].query("bot_flag == 0")
    avg = overall.engaged_sessions.sum() / overall.sessions.sum()
    fig.add_vline(x=avg, line_dash="dot", line_color=INK, annotation_text=f"all genuine traffic {avg:.0%}",
                  annotation_position="bottom right")
    st.plotly_chart(style(fig, 330), use_container_width=True)
    pick = st.radio("Profile", recs.profile.tolist(), horizontal=True)
    r = recs[recs.profile == pick].iloc[0]
    a, b, c, d = st.columns(4)
    a.metric("Share of genuine sessions", f"{r.share_of_genuine:.0%}")
    b.metric("Engaged rate", f"{r.engaged_rate:.0%}")
    c.metric("Model likelihood", f"{r.predicted_likelihood:.0%}")
    d.metric("Priority", int(r.priority))
    st.markdown(f"**Status:** {r.status} · **Main pages:** {r.top_pages}")
    st.success(f"**Recommended service:** {r.service}\n\n{r.detail}\n\n**AI support:** {r.ai}")

# ---------- 5. friction map ----------
with tabs[5]:
    st.subheader("Content friction map")
    fm = D["fm"]
    metric = st.radio("Show", ["Engaged rate", "Gap vs page average"], horizontal=True)
    col = "engaged_rate" if metric == "Engaged rate" else "gap_vs_page"
    order = D["recs"].sort_values("priority").profile.tolist()
    piv = fm.pivot(index="profile_name", columns="page", values=col).reindex(index=order,
                                                                               columns=PAGES)
    sess = fm.pivot(index="profile_name", columns="page", values="sessions").reindex(
        index=order, columns=PAGES)
    text = piv.map(lambda v: f"{v:+.0%}" if col == "gap_vs_page" else f"{v:.0%}")
    text = text.where(sess >= 1000, text + "*")
    scale = "Blues" if col == "engaged_rate" else [[0, ORANGE], [0.5, "#f0efec"], [1, BLUE]]
    fig = px.imshow(piv, color_continuous_scale=scale, aspect="auto",
                    zmin=None if col == "engaged_rate" else -0.3,
                    zmax=None if col == "engaged_rate" else 0.3)
    fig.update_traces(text=text.values, texttemplate="%{text}")
    fig.update_layout(coloraxis_showscale=False, title=f"{metric} by profile and page")
    st.plotly_chart(style(fig, 360), use_container_width=True)
    st.caption("\\* fewer than 1,000 genuine sessions; read with caution.")
    fp = fm[fm.friction_point == 1].sort_values("missed_engaged_sessions", ascending=False)
    fp = fp[["profile_name", "page", "sessions", "engaged_rate", "page_average",
             "missed_engaged_sessions"]]
    fp.columns = ["Profile", "Page", "Sessions", "Engaged rate", "Page average",
                  "Missed engaged sessions"]
    st.markdown("**Friction points** (1,000+ sessions, 5+ points below the page average), ranked by "
                "missed engaged sessions")
    st.dataframe(fp.style.format({"Sessions": "{:,.0f}", "Engaged rate": "{:.0%}",
                                  "Page average": "{:.0%}", "Missed engaged sessions": "{:,.0f}"}),
                 hide_index=True, use_container_width=True)

# ---------- 6. AI advisor ----------
SYSTEM = (
    "You are the USDA Digital Strategy Advisor, built by Team 5 for USDA executives. "
    "Answer only from the analysis results below. Quote the numbers you use. When asked what "
    "to do, recommend specific services or support actions for the relevant user profile and "
    "say why, using the drivers and friction points. Keep answers short and executive-level "
    "(under 150 words unless asked for more). If the results do not cover a question, say so "
    "and suggest what data would answer it. Remind users that engagement is a proxy and that "
    "bot flags are not proof when it matters.\n\n"
)


def secret(name, default=None):
    try:
        return st.secrets[name]
    except Exception:
        return os.environ.get(name, default)


GROQ_URL = "https://api.groq.com/openai/v1"
PREFERRED_MODELS = ["llama-3.3-70b-versatile", "openai/gpt-oss-120b", "llama-3.1-8b-instant"]


class LLMError(Exception):
    pass


def groq_models(key):
    r = requests.get(f"{GROQ_URL}/models", headers={"Authorization": f"Bearer {key}"}, timeout=20)
    r.raise_for_status()
    return [m["id"] for m in r.json().get("data", []) if m.get("active", True)]


def ask_groq(messages):
    """Call Groq; if the configured model is retired, switch to an available one once."""
    key = str(secret("GROQ_API_KEY") or "").strip()
    if not key:
        return None
    model = st.session_state.get("groq_model") or str(secret("GROQ_MODEL", PREFERRED_MODELS[0])).strip()
    for attempt in range(2):
        resp = requests.post(f"{GROQ_URL}/chat/completions",
                             headers={"Authorization": f"Bearer {key}"},
                             json={"model": model, "messages": messages, "temperature": 0.2,
                                   "max_tokens": 700}, timeout=40)
        if resp.ok:
            st.session_state.groq_model = model
            return resp.json()["choices"][0]["message"]["content"]
        try:
            msg = resp.json().get("error", {}).get("message", "")
        except ValueError:
            msg = resp.text[:200]
        if attempt == 0 and resp.status_code in (400, 404) and "model" in msg.lower():
            avail = groq_models(key)
            skip = ("whisper", "guard", "tts", "embed", "playai")
            pick = next((m for m in PREFERRED_MODELS if m in avail), None) or \
                next((m for m in avail if not any(s in m for s in skip)), None)
            if pick and pick != model:
                model = pick
                continue
        raise LLMError(f"HTTP {resp.status_code} from Groq: {msg or 'no message'}")


def offline_answer(q):
    """Keyword answers from the knowledge file, used when no API key is set."""
    kb = D["knowledge"]
    sections = {h: body for h, body in re.findall(r"## (.+?)\n(.*?)(?=\n## |\Z)", kb, re.S)}
    ql = q.lower()
    recs = D["recs"].sort_values("priority")
    score = {r.profile_id: sum(w in ql for w in r.profile.lower().split() if w != "us")
             for r in recs.itertuples()}
    best = max(score.values())
    hits = [r for r in recs.itertuples() if best > 0 and score[r.profile_id] == best]
    if "international" in ql or "foreign" in ql:
        hits = [r for r in recs.itertuples() if r.profile_id == "P5"]
    if hits:
        return "\n\n".join(f"**{r.profile}** ({r.share_of_genuine:.0%} of genuine sessions, "
                           f"{r.engaged_rate:.0%} engaged, {r.status}).\n\nRecommended: "
                           f"{r.service}. {r.detail} AI support: {r.ai}." for r in hits[:2])
    for keys, head in [(("bot", "automat", "filter", "fake"), "Bot screening"),
                       (("driver", "factor", "predict", "model"), "Predictive drivers"),
                       (("friction", "struggle", "gap", "page"), "Friction points"),
                       (("system", "overall", "traffic", "domain", "gsa"), "System-wide")]:
        if any(k in ql for k in keys):
            name = next(h for h in sections if h.startswith(head))
            return f"**{name}**\n{sections[name]}"
    if any(k in ql for k in ("priorit", "recommend", "roadmap", "first", "should")):
        return "**Priority order for AI-enabled services**\n\n" + "\n".join(
            f"{int(r.priority)}. {r.profile}: {r.service} (AI: {r.ai})" for r in recs.itertuples())
    if any(k in ql for k in ("profile", "segment", "user", "visitor", "who")):
        return "**The five user profiles** (groups of genuine traffic, ranked by priority)\n\n" + \
            "\n".join(f"{int(r.priority)}. **{r.profile}**: {r.share_of_genuine:.0%} of genuine "
                      f"sessions, {r.engaged_rate:.0%} engaged, {r.status}. Recommended: "
                      f"{r.service}." for r in recs.itertuples())
    if any(k in ql for k in ("summar", "key", "finding", "overview", "main")):
        top = recs.iloc[0]
        return (f"**Key findings**\n\n- {D['bot'].sessions_flagged.sum() / D['bot'].sessions.sum():.0%} "
                "of six-page sessions look automated, mostly on Radio (92%).\n"
                f"- The strongest driver of engagement is {D['rank'].iloc[0].driver.lower()}, followed "
                "by returning-user share and US vs non-US.\n"
                f"- Top priority: **{top.profile}** ({top.share_of_genuine:.0%} of genuine sessions, "
                f"{top.engaged_rate:.0%} engaged). Recommended: {top.service}.")
    return ("I can explain the bot screening, the predictive drivers, the five user profiles, "
            "the friction map, or recommend services. Try: *Which profile should USDA "
            "prioritize?*")


with tabs[6]:
    st.subheader("AI advisor")
    online = bool(secret("GROQ_API_KEY"))
    st.caption("Connected to Groq LLM, grounded in this project's results." if online else
               "Offline mode: no API key found, so answers come straight from the analysis "
               "summary. Add GROQ_API_KEY to Streamlit secrets to enable the LLM.")
    if "chat" not in st.session_state:
        st.session_state.chat = []
    ex = st.columns(3)
    examples = ["Which profile should USDA prioritize first, and why?",
                "How did you separate bots from real visitors?",
                "What should USDA do for international visitors?"]
    clicked = None
    for col_, e in zip(ex, examples):
        if col_.button(e, use_container_width=True):
            clicked = e
    for m in st.session_state.chat:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
    q = st.chat_input("Ask about the results or what USDA should do") or clicked
    if q:
        st.session_state.chat.append({"role": "user", "content": q})
        with st.chat_message("user"):
            st.markdown(q)
        with st.chat_message("assistant"):
            try:
                msgs = [{"role": "system", "content": SYSTEM + D["knowledge"]}] + \
                       st.session_state.chat[-8:]
                ans = ask_groq(msgs) or offline_answer(q)
            except Exception as err:  # network or quota problems fall back to offline mode
                ans = offline_answer(q) + f"\n\n_(LLM unavailable: {err}; offline answer shown.)_"
            st.markdown(ans)
        st.session_state.chat.append({"role": "assistant", "content": ans})
