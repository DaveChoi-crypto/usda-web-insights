"""
USDA Web Insights: interactive app for the QM 389 final project (Team 5).

Tabs
  Overview            system-wide traffic from GSA analytics.usa.gov (area chart, domain
                      treemap, daily calendar heatmap, channels, Radio share of usda.gov)
  Six-page explorer   exploratory analysis of the six pages with filters
  Bot screening       traffic flow (Sankey), world map of flagged traffic, sensitivity test
  Predictive drivers  driver rankings, odds-ratio forest plot, model comparison, what-if simulator
  User profiles       opportunity matrix and profile cards with recommended services
  Friction map        profile x page heatmap and ranked friction points
  AI advisor          chatbot grounded in the analysis results

All numbers come from the precomputed files in data/ (see README). The AI advisor calls the
Groq API when GROQ_API_KEY is set in Streamlit secrets or the environment; without a key it
answers from the analysis summary in offline mode, so the demo never breaks.
"""
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import requests
import streamlit as st

DATA = Path(__file__).parent / "data"
GREEN_DK, GREEN, BLUE, ORANGE = "#14291f", "#2f7d4f", "#2a78d6", "#eb6834"
AQUA, YELLOW, MAGENTA, VIOLET = "#1baf7a", "#eda100", "#c2477a", "#6250d6"
GRAY, INK, MUTED = "#c3c2b7", "#1b1b1a", "#6b6a66"
PAGES = ["Homepage", "Press Releases", "Radio", "Product of USA", "Grants and Loans", "Veterans"]
PAGE_COLOR = dict(zip(PAGES, [BLUE, ORANGE, GRAY, AQUA, GREEN, VIOLET]))
STATUS_COLOR = {"well served": GREEN, "average": "#9a9890", "underserved": ORANGE}
PROFILE_COLOR = {"New US mobile": ORANGE, "International": MAGENTA, "New US desktop": "#9a9890",
                 "Returning US desktop": GREEN, "Returning US mobile": AQUA}
BLUES = ["#eef4fc", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

st.set_page_config(page_title="USDA Web Insights", page_icon="🌾", layout="wide")

pio.templates["usda"] = go.layout.Template(layout=dict(
    font=dict(family="Fira Sans, system-ui, -apple-system, Segoe UI, sans-serif", color=INK, size=13),
    colorway=[BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, GRAY],
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    title=dict(font=dict(size=15, color=INK), x=0, xanchor="left", y=0.98),
    xaxis=dict(showgrid=False, linecolor="#d9d8d2", ticks="", title=None),
    yaxis=dict(gridcolor="#ecebe5", zeroline=False, title=None),
    legend=dict(orientation="h", y=1.12, x=0, title=None, bgcolor="rgba(0,0,0,0)"),
    hoverlabel=dict(bgcolor="white", font=dict(family="Fira Sans, sans-serif", color=INK)),
    margin=dict(l=8, r=8, t=56, b=8)))
pio.templates.default = "plotly_white+usda"

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Crimson+Text:wght@600;700&family=Fira+Sans:wght@400;500;600&display=swap');
html, body, .stMarkdown p, .stMarkdown li, label, input, textarea { font-family: 'Fira Sans', system-ui, sans-serif; }
.block-container { padding-top: 1.4rem; max-width: 1320px; }
[data-testid="stHeader"] { background: transparent; }
.hero { background: radial-gradient(circle at 85% 20%, rgba(227,154,59,.25), transparent 35%),
        linear-gradient(135deg, #14291f 0%, #1d4430 55%, #2f7d4f 100%);
        color: #fff; border-radius: 20px; padding: 26px 30px 22px; margin-bottom: 14px; }
.hero .eyebrow { color: #f0b25a; letter-spacing: .14em; font-size: 12px; font-weight: 600; }
.hero h1 { font-family: 'Crimson Text', Georgia, serif !important; font-size: 46px; line-height: 1.05;
           margin: 6px 0 4px; color: #fff; padding: 0; }
.hero p { color: #d3e3d8; margin: 0; font-size: 15px; }
.kpis { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-top: 18px; }
.kpi { background: rgba(255,255,255,.08); border: 1px solid rgba(255,255,255,.16);
       border-radius: 14px; padding: 12px 14px; }
.kpi .l { font-size: 11px; color: #c9dacf; text-transform: uppercase; letter-spacing: .07em; }
.kpi .v { font-size: 30px; font-weight: 600; margin: 2px 0; }
.kpi .s { font-size: 12.5px; color: #f3cf96; }
.headline { font-family: 'Crimson Text', Georgia, serif !important; font-size: 29px; line-height: 1.15;
            color: #14291f; margin: 6px 0 2px; }
.sub { color: #6b6a66; font-size: 14.5px; margin-bottom: 10px; }
.insight { background: #eef4ef; border-left: 4px solid #2f7d4f; padding: 10px 14px;
           border-radius: 8px; font-size: 14px; margin: 4px 0 8px; }
.pcard { background: #fff; border: 1px solid #e6e4dc; border-radius: 14px; padding: 14px 14px 12px;
         height: 100%; border-top: 6px solid var(--c); }
.pcard .name { font-weight: 600; font-size: 15.5px; }
.pcard .badge { display: inline-block; font-size: 11px; padding: 2px 8px; border-radius: 99px;
                background: var(--c); color: #fff; margin: 4px 0 8px; }
.pcard .nums { display: flex; gap: 14px; margin-bottom: 8px; }
.pcard .nums div { font-size: 11px; color: #6b6a66; }
.pcard .nums b { display: block; font-size: 20px; color: #1b1b1a; font-weight: 600; }
.pcard .svc { font-size: 13px; line-height: 1.35; }
.pcard .ai { font-size: 12px; color: #6b6a66; margin-top: 6px; }
.pagecard { font-size: 13px; color: #6b6a66; }
.pagecard b { color: #1b1b1a; font-size: 15px; }
.pagecard .big { font-size: 26px; font-weight: 600; color: #1b1b1a; line-height: 1.1; }
.stTabs [data-baseweb="tab-list"] { gap: 4px; background: #ecebe5; padding: 5px; border-radius: 12px;
                                    flex-wrap: wrap; }
.stTabs [data-baseweb="tab"] { border-radius: 9px; padding: 7px 14px; height: auto; }
.stTabs [aria-selected="true"] { background: #14291f; color: #fff !important; }
.stTabs [aria-selected="true"] p { color: #fff !important; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }
@media (max-width: 900px) { .kpis { grid-template-columns: repeat(2, 1fr); } .hero h1 { font-size: 34px; } }
</style>
""", unsafe_allow_html=True)


# ---------- data ----------
@st.cache_data
def load():
    f = lambda name, **kw: pd.read_csv(DATA / name, **kw)  # noqa: E731
    d = dict(
        monthly_device=f("gsa_monthly_device.csv"), channels=f("gsa_channels.csv"),
        domains=f("gsa_top_domains.csv"), ai=f("gsa_ai_referrers.csv"),
        radio=f("gsa_usda_gov_radio.csv"), daily=f("gsa_daily.csv", parse_dates=["date"]),
        bot=f("bot_summary.csv", index_col=0), sens=f("bot_sensitivity.csv"),
        cells=f("screen_cells.csv", parse_dates=["date"],
                usecols=["page", "country", "date", "sessions", "engaged_sessions", "bot_flag"]),
        rank=f("driver_ranking.csv"), odds=f("model_odds_ratios.csv", index_col=0),
        cmp=f("model_comparison.csv"), rfi=f("rf_importance.csv"),
        profiles=f("profiles.csv"), recs=f("recommendations.csv"), fm=f("friction_map.csv"),
        eda=f("eda_page_summary.csv"), whatif=f("whatif_grid.csv"),
        rows=f("usda_model.csv", parse_dates=["date"],
               usecols=["page", "date", "device", "is_us", "sessions", "engaged_sessions",
                        "total_users", "returning_users", "bot_flag"]),
    )
    d["knowledge"] = (DATA / "advisor_knowledge.md").read_text()
    return d


D = load()


def show(fig, h=360, axis_titles=False):
    fig.update_layout(height=h, legend_title_text="")
    if not axis_titles:
        fig.update_xaxes(title=None)
        fig.update_yaxes(title=None)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def headline(title, sub=""):
    st.markdown(f'<div class="headline">{title}</div><div class="sub">{sub}</div>',
                unsafe_allow_html=True)


def insight(text):
    st.markdown(f'<div class="insight">{text}</div>', unsafe_allow_html=True)


bot, prof, recs = D["bot"], D["profiles"], D["recs"].sort_values("priority")
odds = D["odds"]
g_odds = odds[odds.data == "genuine (filtered)"].odds_ratio
u_odds = odds[odds.data == "all traffic (unfiltered)"].odds_ratio
top = recs.iloc[0]
gsa_total = D["monthly_device"].visits.sum()
flag_share = bot.sessions_flagged.sum() / bot.sessions.sum()

# ---------- hero ----------
st.markdown(f"""
<div class="hero">
  <div class="eyebrow">QM 389 FINAL PROJECT &middot; TEAM 5 &middot; USDA WEB ANALYTICS</div>
  <h1>USDA Web Insights</h1>
  <p>Which visits are real, what drives engagement, and where self-service breaks down.
     USDA public websites, September 8, 2025 to September 8, 2026.</p>
  <div class="kpis">
    <div class="kpi"><div class="l">USDA-wide visits</div><div class="v">{gsa_total / 1e6:.0f}M</div>
      <div class="s">across 135 USDA domains (GSA)</div></div>
    <div class="kpi"><div class="l">Six-page sessions flagged</div><div class="v">{flag_share:.0%}</div>
      <div class="s">{bot.sessions_flagged.sum() / 1e6:.1f}M of {bot.sessions.sum() / 1e6:.1f}M look automated</div></div>
    <div class="kpi"><div class="l">US vs non-US odds</div><div class="v">{g_odds['is_us']:.2f}x</div>
      <div class="s">after the bot filter ({u_odds['is_us']:.2f}x before)</div></div>
    <div class="kpi"><div class="l">Top-priority profile</div><div class="v" style="font-size:24px">{top.profile}</div>
      <div class="s">{top.share_of_genuine:.0%} of genuine sessions, {top.engaged_rate:.0%} engaged</div></div>
  </div>
</div>""", unsafe_allow_html=True)

tabs = st.tabs(["Overview", "Six-page explorer", "Bot screening", "Predictive drivers",
                "User profiles", "Friction map", "AI advisor"])

# ======================= Overview =======================
with tabs[0]:
    dm = D["domains"]
    headline(f"USDA sites drew {gsa_total / 1e6:.0f} million visits, and five domains carry "
             f"{dm.head(5).share.sum():.0%} of them",
             "System-wide traffic from the GSA Digital Analytics Program (agency: agriculture).")
    md = D["monthly_device"].copy()
    months = sorted(md.month.unique())
    with st.popover("Filters"):
        rng = st.select_slider("Months", options=months, value=(months[0], months[-1]))
        devs = st.multiselect("Devices", sorted(md.device.unique()), default=sorted(md.device.unique()))
    sel = md[(md.month >= rng[0]) & (md.month <= rng[1]) & md.device.isin(devs)].copy()
    sel["month_dt"] = pd.to_datetime(sel.month)
    c1, c2 = st.columns([1.5, 1])
    with c1, st.container(border=True):
        fig = px.area(sel, x="month_dt", y="visits", color="device", line_shape="spline",
                      color_discrete_map={"desktop": BLUE, "mobile": ORANGE, "tablet": AQUA, "other": GRAY},
                      title="Monthly visits by device")
        tot = sel.groupby("month_dt").visits.sum()
        if len(tot):
            pk = tot.idxmax()
            fig.add_annotation(x=pk, y=tot.max(), text=f"Peak {pk:%b %Y}: {tot.max() / 1e6:.1f}M",
                               showarrow=True, arrowhead=0, ax=70, ay=-6, xanchor="left",
                               font=dict(size=12))
        fig.update_layout(legend=dict(orientation="h", y=-0.12, x=0, yanchor="top"))
        fig.update_traces(line_width=1)
        show(fig, 370)
    with c2, st.container(border=True):
        tm = dm.head(15).copy()
        fig = px.treemap(tm, path=[px.Constant("Top 15 USDA domains"), "domain"], values="visits",
                         color="share", color_continuous_scale=BLUES[2:], custom_data=["share"],
                         title="Where the visits go (share of all USDA visits)")
        fig.update_traces(texttemplate="<b>%{label}</b><br>%{customdata[0]:.1%}", root_color="#f7f6f2",
                          hovertemplate="%{label}<br>%{value:,.0f} visits<extra></extra>")
        fig.update_layout(coloraxis_showscale=False, margin=dict(l=4, r=4, t=50, b=4))
        show(fig, 370)
    c3, c4 = st.columns([1.5, 1])
    with c3, st.container(border=True):
        dd = D["daily"].copy()
        dd["week"] = dd.date - pd.to_timedelta(dd.date.dt.dayofweek, unit="D")
        dd["dow"] = dd.date.dt.dayofweek
        piv = dd.pivot_table(index="dow", columns="week", values="visits", aggfunc="sum")
        fig = go.Figure(go.Heatmap(
            z=piv.values / 1e6, x=piv.columns, y=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
            colorscale=[[i / (len(BLUES) - 1), c] for i, c in enumerate(BLUES)], xgap=2, ygap=2,
            hovertemplate="%{x|%b %d, %Y} (%{y})<br>%{z:.2f}M visits<extra></extra>",
            colorbar=dict(title="M", thickness=10, len=0.8)))
        fig.update_layout(title="Daily visits, every day of the year", yaxis=dict(autorange="reversed"))
        show(fig, 300)
    with c4, st.container(border=True):
        ch = D["channels"].head(6).sort_values("share")
        fig = go.Figure(go.Bar(x=ch.share, y=ch.channel, orientation="h", marker_color=BLUE,
                               text=ch.share.map(lambda v: f"{v:.1%}"), textposition="outside",
                               cliponaxis=False))
        fig.update_layout(title="How visitors arrive", xaxis=dict(visible=False, range=[0, 0.85]))
        show(fig, 300)
    with st.container(border=True):
        r = D["radio"].copy()
        r["other"] = (r.usda_gov_visits - r.radio_sessions).clip(lower=0)
        r["radio"] = r.radio_sessions.clip(upper=r.usda_gov_visits)
        r["month_dt"] = pd.to_datetime(r.month)
        fig = go.Figure()
        fig.add_bar(x=r.month_dt, y=r.other, name="Other usda.gov pages", marker_color=GRAY)
        fig.add_bar(x=r.month_dt, y=r.radio, name="Radio page", marker_color=ORANGE)
        fig.add_scatter(x=r.month_dt, y=r.radio_share.clip(upper=1), name="Radio share", yaxis="y2",
                        mode="lines+markers", line=dict(color=INK, width=2))
        fig.update_layout(barmode="stack", title="In July and August 2026 the Radio page alone was "
                          "about 84% of usda.gov visits",
                          yaxis2=dict(overlaying="y", side="right", tickformat=".0%", range=[0, 1.05],
                                      dtick=0.25, showgrid=False))
        show(fig, 320)
    ai_total = D["ai"].visits.sum()
    insight(f"AI assistants referred about {ai_total / 1e6:.1f} million visits "
            f"({ai_total / D['channels'].visits.sum():.1%} of all visits); {D['ai'].iloc[0].assistant} "
            f"accounts for {D['ai'].iloc[0].visits / ai_total:.0%}. The Radio comparison uses two "
            "different Analytics properties, so its shares are approximate.")

# ======================= Six-page explorer =======================
with tabs[1]:
    rows = D["rows"]
    genuine = rows[rows.bot_flag == 0]
    headline(f"Six pages, {genuine.sessions.sum() / 1e6:.1f} million genuine sessions: the Homepage "
             "carries most of the traffic, Grants and Loans engages best",
             "Genuine traffic after the bot filter. Each card shows monthly sessions and the engaged rate.")
    cols = st.columns(6)
    for col, p in zip(cols, PAGES):
        x = genuine[genuine.page == p]
        m = x.assign(mo=x.date.dt.to_period("M").dt.to_timestamp()).groupby("mo").sessions.sum()
        with col, st.container(border=True):
            st.markdown(f'<div class="pagecard"><b>{p}</b><br><span class="big">'
                        f'{x.engaged_sessions.sum() / x.sessions.sum():.0%}</span> engaged<br>'
                        f'{x.sessions.sum():,.0f} sessions</div>', unsafe_allow_html=True)
            fig = go.Figure(go.Scatter(x=m.index, y=m.values, mode="lines", fill="tozeroy",
                                       line=dict(color=PAGE_COLOR[p], width=2),
                                       hovertemplate="%{x|%b %Y}: %{y:,.0f}<extra></extra>"))
            fig.update_layout(margin=dict(l=0, r=0, t=4, b=0), xaxis=dict(visible=False),
                              yaxis=dict(visible=False), showlegend=False)
            show(fig, 70)
    with st.container(border=True):
        c1, c2, c3, c4 = st.columns([3, 2.2, 1.3, 1.6])
        pages = c1.multiselect("Pages", PAGES, default=PAGES)
        devs = c2.multiselect("Devices", ["desktop", "mobile", "tablet", "smart tv"],
                              default=["desktop", "mobile", "tablet", "smart tv"])
        geo = c3.radio("Visitors", ["All", "US", "Non-US"])
        traffic = c4.radio("Traffic", ["Genuine only", "All traffic"])
    f = rows[rows.page.isin(pages) & rows.device.isin(devs)]
    if geo != "All":
        f = f[f.is_us == (1 if geo == "US" else 0)]
    if traffic == "Genuine only":
        f = f[f.bot_flag == 0]
    if f.empty:
        st.warning("No data for this selection.")
    else:
        s = f.sessions.sum()
        k = st.columns(4)
        k[0].metric("Sessions", f"{s:,.0f}")
        k[1].metric("Engaged rate", f"{f.engaged_sessions.sum() / s:.1%}")
        k[2].metric("Mobile share", f"{f.loc[f.device == 'mobile', 'sessions'].sum() / s:.0%}")
        k[3].metric("Returning-user share", f"{f.returning_users.sum() / max(f.total_users.sum(), 1):.0%}")
        f = f.assign(month=f.date.dt.to_period("M").dt.to_timestamp())
        mm = f.groupby(["month", "page"]).agg(sessions=("sessions", "sum"),
                                              engaged=("engaged_sessions", "sum")).reset_index()
        mm["engaged_rate"] = mm.engaged / mm.sessions
        c1, c2 = st.columns(2)
        with c1, st.container(border=True):
            log = st.toggle("Log scale", value=True)
            fig = px.line(mm[mm.sessions >= 100], x="month", y="sessions", color="page", markers=True, log_y=log,
                          color_discrete_map=PAGE_COLOR, title="Monthly sessions by page")
            if log:
                fig.update_yaxes(dtick=1, tickformat="~s")
            show(fig, 340)
        with c2, st.container(border=True):
            fig = px.line(mm[mm.sessions >= 500], x="month", y="engaged_rate", color="page",
                          markers=True, color_discrete_map=PAGE_COLOR,
                          title="Monthly engaged rate (months with 500+ sessions)")
            fig.update_yaxes(tickformat=".0%")
            show(fig, 380)
        c1, c2 = st.columns(2)
        with c1, st.container(border=True):
            wd = f.assign(dn=f.date.dt.dayofweek, weekday=f.date.dt.day_name().str[:3]).groupby(
                ["dn", "weekday"])[["sessions", "engaged_sessions"]].sum().reset_index()
            wd["rate"] = wd.engaged_sessions / wd.sessions
            fig = go.Figure(go.Bar(x=wd.weekday, y=wd.rate, text=wd.rate.map(lambda v: f"{v:.0%}"),
                                   textposition="outside", cliponaxis=False,
                                   marker_color=[GRAY if d >= 5 else BLUE for d in wd.dn]))
            fig.update_layout(title="Engaged rate by weekday (gray = weekend)",
                              yaxis=dict(tickformat=".0%", range=[0, max(wd.rate) * 1.2]))
            show(fig, 320)
        with c2, st.container(border=True):
            ret = (f.returning_users / f.total_users.where(f.total_users > 0)).fillna(0)
            band = pd.cut(ret, [-0.01, 0.1, 0.2, 0.3, 0.4, 1.0],
                          labels=["0-10%", "10-20%", "20-30%", "30-40%", "40%+"])
            rb = f.assign(band=band).groupby("band", observed=True)[["sessions", "engaged_sessions"]].sum()
            rb = rb.reset_index()
            rb["rate"] = rb.engaged_sessions / rb.sessions
            fig = go.Figure(go.Bar(x=rb.band.astype(str), y=rb.rate, marker_color=GREEN,
                                   text=rb.rate.map(lambda v: f"{v:.0%}"), textposition="outside",
                                   cliponaxis=False))
            fig.update_layout(title="Engaged rate by returning-user share",
                              yaxis=dict(tickformat=".0%", range=[0, max(rb.rate) * 1.2]))
            show(fig, 320)
    with st.expander("Page summary table"):
        e = D["eda"][["page", "sessions", "genuine_share", "engaged_rate", "mobile_share", "us_share",
                      "returning_share", "avg_duration_sec", "views_per_session", "countries"]].copy()
        e.columns = ["Page", "All sessions", "Genuine share", "Engaged rate (genuine)", "Mobile share",
                     "US share", "Returning share", "Avg duration (s)", "Views per session", "Countries"]
        st.dataframe(e.style.format({"All sessions": "{:,.0f}", "Genuine share": "{:.0%}",
                                     "Engaged rate (genuine)": "{:.0%}", "Mobile share": "{:.0%}",
                                     "US share": "{:.0%}", "Returning share": "{:.0%}",
                                     "Avg duration (s)": "{:.0f}", "Views per session": "{:.2f}"}),
                     hide_index=True, use_container_width=True)

# ======================= Bot screening =======================
with tabs[2]:
    headline(f"{flag_share:.0%} of six-page sessions look automated, and "
             f"{bot.loc['Radio', 'pct_flagged']:.0%} of Radio traffic",
             "Rules (surge, almost no returning users, desktop-only, odd page depth, one session per "
             "user), a persistent-pattern rule, and Isolation Forest as a second opinion. No bot labels "
             "exist, so every result is shown with and without the filter.")
    with st.container(border=True):
        b = bot.reindex(PAGES)
        labels = ([f"All sessions<br>{b.sessions.sum() / 1e6:.1f}M"] +
                  [f"{p}<br>{b.loc[p, 'sessions'] / 1e6:.2f}M" if b.loc[p, "sessions"] >= 1e6 else p
                   for p in PAGES] +
                  [f"Genuine<br>{(b.sessions - b.sessions_flagged).sum() / 1e6:.1f}M",
                   f"Flagged as automated<br>{b.sessions_flagged.sum() / 1e6:.1f}M"])
        src, tgt, val, col = [], [], [], []
        for i, p in enumerate(PAGES, start=1):
            src.append(0); tgt.append(i); val.append(b.loc[p, "sessions"]); col.append("rgba(42,120,214,.25)")
            gen_v, fl_v = b.loc[p, "sessions"] - b.loc[p, "sessions_flagged"], b.loc[p, "sessions_flagged"]
            src += [i, i]; tgt += [7, 8]; val += [gen_v, fl_v]
            col += ["rgba(42,120,214,.45)", "rgba(235,104,52,.55)"]
        fig = go.Figure(go.Sankey(
            arrangement="snap",
            node=dict(label=labels, pad=22, thickness=16, line=dict(width=0),
                      color=[GREEN_DK] + [PAGE_COLOR[p] for p in PAGES] + [BLUE, ORANGE],
                      hovertemplate="%{label}<extra></extra>"),
            link=dict(source=src, target=tgt, value=val, color=col,
                      hovertemplate="%{value:,.0f} sessions<extra></extra>")))
        fig.update_layout(title="Where the six-page traffic goes (hover for exact numbers)", font=dict(size=12))
        show(fig, 460)
    c1, c2 = st.columns([1.35, 1])
    with c1, st.container(border=True):
        cc1, cc2 = st.columns(2)
        metric = cc1.radio("Map shows", ["Flagged sessions", "Genuine sessions", "Share flagged"],
                           horizontal=True)
        mpage = cc2.selectbox("Page", ["All pages"] + PAGES)
        cells = D["cells"] if mpage == "All pages" else D["cells"][D["cells"].page == mpage]
        ct = cells.groupby(["country", "bot_flag"]).sessions.sum().unstack(fill_value=0)
        ct = ct.reindex(columns=[0, 1], fill_value=0).rename(columns={0: "genuine", 1: "flagged"})
        ct["share"] = ct.flagged / (ct.genuine + ct.flagged)
        ct = ct.reset_index()
        if metric == "Share flagged":
            ct = ct[(ct.genuine + ct.flagged) >= 1000]
            z, scale, title = ct.share, [[0, "#eef4fc"], [0.5, "#f6c9a9"], [1, ORANGE]], "Share flagged"
            hover = ct.share.map(lambda v: f"{v:.0%} flagged")
        else:
            key = "flagged" if metric == "Flagged sessions" else "genuine"
            ct = ct[ct[key] > 0]
            z = np.log10(ct[key])
            scale = [[0, "#fdeee6"], [1, ORANGE]] if key == "flagged" else [[0, "#eef4fc"], [1, BLUE]]
            title = metric
            hover = ct[key].map(lambda v: f"{v:,.0f} sessions")
        fig = go.Figure(go.Choropleth(locations=ct.country, locationmode="country names", z=z,
                                      colorscale=scale, marker_line_color="white",
                                      marker_line_width=0.4, text=hover,
                                      hovertemplate="%{location}<br>%{text}<extra></extra>",
                                      colorbar=dict(thickness=10, len=0.6, title="",
                                                    showticklabels=metric == "Share flagged")))
        fig.update_geos(showframe=False, showcoastlines=False, projection_type="natural earth",
                        bgcolor="rgba(0,0,0,0)", showland=True, landcolor="#f1f0eb")
        fig.update_layout(title=f"{title} by country", margin=dict(l=0, r=0, t=50, b=0))
        show(fig, 380)
    with c2, st.container(border=True):
        top_c = cells[cells.bot_flag == 1].groupby("country").sessions.sum().sort_values().tail(10)
        fig = go.Figure(go.Bar(x=top_c.values, y=top_c.index, orientation="h", marker_color=ORANGE,
                               text=[f"{v / 1e6:.2f}M" if v >= 1e6 else f"{v / 1e3:.0f}K" for v in top_c.values],
                               textposition="outside", cliponaxis=False))
        fig.update_layout(title="Top 10 countries by flagged sessions",
                          xaxis=dict(visible=False, range=[0, top_c.max() * 1.3 if len(top_c) else 1]))
        show(fig, 430)
    with st.container(border=True):
        st.markdown("**Sensitivity test**: move the thresholds and see how much traffic is flagged.")
        s = D["sens"]
        c1, c2, c3 = st.columns(3)
        gate = c1.select_slider("Daily volume gate (sessions)", [70, 140, 280], value=140)
        surge = c2.select_slider("Surge threshold (x baseline)", [5, 10, 20], value=10)
        k = c3.select_slider("Signals needed", [2, 3, 4], value=3)
        ss = s[(s.gate == gate) & (s.surge == surge) & (s.min_signals == k)].set_index("page").reindex(PAGES)
        c1, c2 = st.columns(2)
        with c1:
            fig = go.Figure(go.Bar(x=PAGES, y=ss.pct_flagged, marker_color=ORANGE,
                                   text=ss.pct_flagged.map(lambda v: f"{v:.0%}"), textposition="outside",
                                   cliponaxis=False))
            fig.update_layout(title="Share of sessions flagged", yaxis=dict(tickformat=".0%", range=[0, 1.1]))
            show(fig, 320)
        with c2:
            fig = go.Figure()
            fig.add_bar(x=PAGES, y=bot.reindex(PAGES).engaged_rate_all, name="All traffic", marker_color=GRAY)
            fig.add_bar(x=PAGES, y=ss.engaged_rate_filtered, name="Genuine only", marker_color=BLUE)
            fig.update_layout(barmode="group", title="Engaged rate with and without the filter",
                              yaxis=dict(tickformat=".0%"))
            show(fig, 320)
    with st.expander("Monthly genuine vs flagged sessions by page"):
        page = st.selectbox("Page", PAGES, index=2, key="bot_page")
        c = D["cells"][D["cells"].page == page].copy()
        c["month"] = c.date.dt.to_period("M").dt.to_timestamp()
        c["traffic"] = c.bot_flag.map({0: "Genuine", 1: "Flagged as automated"})
        mm = c.groupby(["month", "traffic"]).sessions.sum().reset_index()
        fig = px.bar(mm, x="month", y="sessions", color="traffic", title=f"{page}: monthly sessions",
                     color_discrete_map={"Genuine": BLUE, "Flagged as automated": ORANGE})
        show(fig, 330)

# ======================= Predictive drivers =======================
with tabs[3]:
    headline("The page a visitor lands on explains the most; returning visitors and US visitors "
             "come next",
             "Weighted logistic regression for readable effects, a tuned Random Forest as the main "
             "predictor, tuned gradient boosting as a check. Trained Sep 2025 to May 2026, tested Jun "
             "to Sep 2026.")
    c1, c2 = st.columns(2)
    with c1, st.container(border=True):
        rk = D["rank"].sort_values("deviance_share")
        fig = go.Figure()
        fig.add_scatter(x=rk.deviance_share, y=rk.driver, mode="markers+text", marker=dict(size=14, color=BLUE),
                        text=rk.deviance_share.map(lambda v: f"  {v:.1%}"), textposition="middle right")
        for x, y in zip(rk.deviance_share, rk.driver):
            fig.add_shape(type="line", x0=0, x1=x, y0=y, y1=y, line=dict(color=BLUE, width=3))
        fig.update_layout(title="Logistic model: share of explained deviance", showlegend=False,
                          xaxis=dict(tickformat=".0%", range=[0, 0.58]))
        show(fig, 330)
    with c2, st.container(border=True):
        ri = D["rfi"].sort_values("rf_permutation_importance")
        fig = go.Figure()
        fig.add_scatter(x=ri.rf_permutation_importance, y=ri.driver, mode="markers+text",
                        marker=dict(size=14, color=GREEN),
                        text=ri.rf_permutation_importance.map(lambda v: f"  {v:.3f}"),
                        textposition="middle right")
        for x, y in zip(ri.rf_permutation_importance, ri.driver):
            fig.add_shape(type="line", x0=0, x1=x, y0=y, y1=y, line=dict(color=GREEN, width=3))
        fig.update_layout(title="Random Forest: permutation importance (log-loss increase)",
                          showlegend=False, xaxis=dict(range=[0, ri.rf_permutation_importance.max() * 1.35]))
        show(fig, 330)
    insight("Both models put the same three drivers on top: content area, returning-user share and US "
            "vs non-US. Device and weekend have smaller effects.")
    c1, c2 = st.columns([1.2, 1])
    with c1, st.container(border=True):
        labels = {"C(page, Treatment('Homepage'))[T.Grants and Loans]": "Grants and Loans vs Homepage",
                  "C(page, Treatment('Homepage'))[T.Press Releases]": "Press Releases vs Homepage",
                  "C(page, Treatment('Homepage'))[T.Radio]": "Radio vs Homepage",
                  "C(device, Treatment('desktop'))[T.mobile]": "Mobile vs desktop",
                  "is_us": "US vs non-US", "ret_10": "Returning share +10 pts", "weekend": "Weekend vs weekday"}
        order = list(labels.values())[::-1]
        fig = go.Figure()
        for data, colr, off, name in [("all traffic (unfiltered)", GRAY, 0.18, "All traffic (bots included)"),
                                      ("genuine (filtered)", BLUE, -0.18, "Genuine traffic")]:
            o = odds[(odds.data == data) & odds.index.isin(labels)]
            y = [order.index(labels[i]) + off for i in o.index]
            fig.add_scatter(x=o.odds_ratio, y=y, mode="markers", name=name,
                            marker=dict(size=11, color=colr),
                            error_x=dict(type="data", symmetric=False, array=o.ci_high - o.odds_ratio,
                                         arrayminus=o.odds_ratio - o.ci_low, color=colr, thickness=2),
                            customdata=[labels[i] for i in o.index],
                            hovertemplate="%{customdata}: %{x:.2f}x<extra></extra>")
        fig.add_vline(x=1, line_dash="dot", line_color=INK)
        fig.update_layout(title="Odds of an engaged session, with 95% intervals (1 = no effect)",
                          xaxis=dict(type="log", tickvals=[0.25, 0.5, 1, 2, 3], ticktext=["0.25", "0.5", "1", "2", "3"]),
                          yaxis=dict(tickvals=list(range(len(order))), ticktext=order))
        show(fig, 400)
    with c2, st.container(border=True):
        cm = D["cmp"].copy()
        cm["short"] = cm.model.str.replace(" (page average)", "", regex=False).str.replace(
            "Weighted logistic regression", "Logistic", regex=False)
        fig = go.Figure(go.Bar(
            x=cm.segment_wmae, y=cm.short, orientation="h",
            marker_color=[GRAY, BLUE, AQUA, GREEN][:len(cm)],
            text=[f"{e:.3f}  ({0.0 - c + 0.0:+.0%})" for e, c in zip(cm.segment_wmae, cm.segment_error_cut_vs_baseline)],
            textposition="outside", cliponaxis=False))
        fig.update_layout(title="Test error on page x device x US segments (lower is better)",
                          xaxis=dict(visible=False, range=[0, cm.segment_wmae.max() * 1.6]),
                          yaxis=dict(autorange="reversed"))
        show(fig, 250)
        v = cm[["short", "test_auc", "test_logloss", "test_brier"]].copy()
        v.columns = ["Model", "AUC", "Log loss", "Brier"]
        st.dataframe(v.style.format({"AUC": "{:.3f}", "Log loss": "{:.3f}", "Brier": "{:.3f}"}),
                     hide_index=True, use_container_width=True)
    insight(f"The filter changes the story: with bots included, US visitors look less engaged than "
            f"foreign visitors ({u_odds['is_us']:.2f}x). On genuine traffic they have "
            f"{g_odds['is_us']:.2f}x the odds.")
    with st.container(border=True):
        st.markdown("**What-if simulator**: pick a visit and see the estimated chance of an engaged "
                    "session.")
        w = D["whatif"]
        c1, c2, c3 = st.columns([1.1, 1.3, 1.3])
        with c1:
            sp = st.selectbox("Page", ["Homepage", "Press Releases", "Radio", "Grants and Loans"])
            sd = st.radio("Device", ["desktop", "mobile", "tablet/other"], horizontal=True)
            sg = st.radio("Visitor location", ["US", "Non-US"], horizontal=True)
            sr = st.slider("Returning-user share", 0, 60, 25, 5, format="%d%%")
            swk = st.toggle("Weekend visit", value=False)
        row = w[(w.page == sp) & (w.device == sd) & (w.is_us == (1 if sg == "US" else 0)) &
                (np.isclose(w.returning_share, sr / 100)) & (w.weekend == int(swk))].iloc[0]
        page_avg = D["eda"].set_index("page").loc[sp, "engaged_rate"]
        with c2:
            fig = go.Figure(go.Indicator(
                mode="gauge+number+delta", value=row.probability * 100,
                number=dict(suffix="%", font=dict(size=44)),
                delta=dict(reference=page_avg * 100, suffix=" pts vs page avg", valueformat=".0f"),
                gauge=dict(axis=dict(range=[0, 100], ticksuffix="%"), bar=dict(color=GREEN_DK, thickness=0.28),
                           steps=[dict(range=[0, 40], color="#fbe3d6"), dict(range=[40, 60], color="#f1f0eb"),
                                  dict(range=[60, 100], color="#dcefe2")],
                           threshold=dict(line=dict(color=ORANGE, width=3), value=page_avg * 100))))
            fig.update_layout(title="Estimated engaged-session probability", margin=dict(l=45, r=45, t=60, b=10))
            show(fig, 280)
        with c3:
            sub = w[(w.page == sp) & (w.is_us == (1 if sg == "US" else 0)) &
                    (np.isclose(w.returning_share, sr / 100)) & (w.weekend == int(swk))]
            fig = go.Figure(go.Bar(x=sub.device, y=sub.probability,
                                   marker_color=[GREEN_DK if d == sd else GRAY for d in sub.device],
                                   text=sub.probability.map(lambda v: f"{v:.0%}"), textposition="outside",
                                   cliponaxis=False))
            fig.update_layout(title="Same visit on each device", yaxis=dict(tickformat=".0%", range=[0, 1]))
            show(fig, 280)
        note = ("Based on the logistic model, which changes smoothly when one setting moves; the Random "
                "Forest scores the profiles. Orange line = page average on genuine traffic.")
        if row.support < 5000:
            note += f" Only {row.support:,.0f} genuine sessions match this page, device and location, so treat the number as rough."
        st.caption(note)

# ======================= User profiles =======================
with tabs[4]:
    headline(f"{top.profile} visitors are the biggest gap: {top.share_of_genuine:.0%} of genuine "
             f"sessions, {top.engaged_rate:.0%} engaged",
             "Profiles are groups of traffic built from the top drivers (returning share, US vs "
             "international, device). The data is aggregated, so they describe traffic segments.")
    fmx = D["fm"]
    missed = fmx[fmx.friction_point == 1].groupby("profile_name").missed_engaged_sessions.sum()
    pr = prof.merge(recs[["profile_id", "priority", "service", "ai"]], on="profile_id")
    pr["missed"] = pr.profile.map(missed).fillna(0)
    gen_all = D["cells"][D["cells"].bot_flag == 0]
    avg = gen_all.engaged_sessions.sum() / gen_all.sessions.sum()
    with st.container(border=True):
        fig = go.Figure()
        for r in pr.itertuples():
            fig.add_scatter(x=[r.share_of_genuine], y=[r.engaged_rate], mode="markers+text", name=r.profile,
                            marker=dict(size=max(18, np.sqrt(r.missed) / 4.5), color=STATUS_COLOR[r.status],
                                        opacity=0.85, line=dict(color="white", width=2)),
                            text=[f"<b>{r.profile}</b><br>{r.missed:,.0f} missed"],
                            textposition="top center" if r.engaged_rate > avg else "bottom center",
                            hovertemplate=(f"{r.profile}<br>{r.share_of_genuine:.0%} of genuine sessions<br>"
                                           f"{r.engaged_rate:.0%} engaged<br>{r.missed:,.0f} missed engaged "
                                           "sessions<extra></extra>"))
        fig.add_hline(y=avg, line_dash="dot", line_color=INK,
                      annotation_text=f"all genuine traffic {avg:.0%}", annotation_position="bottom right")
        fig.add_annotation(x=0.33, y=0.36, text="Large and underserved: act first", showarrow=False,
                           font=dict(color=ORANGE, size=13))
        fig.update_layout(title="Opportunity matrix (bubble size = missed engaged sessions on friction pages)",
                          showlegend=False, xaxis=dict(tickformat=".0%", range=[0, 0.38], title="Share of genuine sessions"),
                          yaxis=dict(tickformat=".0%", range=[0.3, 0.75], title="Engaged rate"))
        show(fig, 430, axis_titles=True)
    cols = st.columns(5)
    for col, r in zip(cols, pr.sort_values("priority").itertuples()):
        c = STATUS_COLOR[r.status]
        col.markdown(f"""
<div class="pcard" style="--c:{c}">
  <div class="name">{int(r.priority)}. {r.profile}</div>
  <span class="badge">{r.status}</span>
  <div class="nums"><div><b>{r.share_of_genuine:.0%}</b>of sessions</div>
       <div><b>{r.engaged_rate:.0%}</b>engaged</div><div><b>{r.predicted_likelihood:.0%}</b>model</div></div>
  <div class="svc">{r.service}</div>
  <div class="ai">AI support: {r.ai}</div>
</div>""", unsafe_allow_html=True)
    with st.expander("Details for each profile"):
        for r in recs.itertuples():
            st.markdown(f"**{r.profile}**: {r.detail}")

# ======================= Friction map =======================
with tabs[5]:
    fm = D["fm"]
    fp = fm[fm.friction_point == 1].sort_values("missed_engaged_sessions", ascending=False)
    t0 = fp.iloc[0]
    headline(f"The biggest friction point is {t0.profile_name.lower().replace('us', 'US')} visitors on "
             f"the {t0.page}: about {t0.missed_engaged_sessions:,.0f} missed engaged sessions",
             "A friction point has 1,000+ genuine sessions and sits 5+ points below that page's average.")
    view = st.radio("Show", ["Gap vs page average", "Engaged rate"], horizontal=True)
    order = recs.profile.tolist()
    col = "gap_vs_page" if view.startswith("Gap") else "engaged_rate"
    piv = fm.pivot(index="profile_name", columns="page", values=col).reindex(index=order, columns=PAGES)
    ses = fm.pivot(index="profile_name", columns="page", values="sessions").reindex(index=order, columns=PAGES)
    fpm = fm.pivot(index="profile_name", columns="page", values="friction_point").reindex(index=order, columns=PAGES)
    fmt = (lambda v: "0%" if abs(v) < 0.005 else f"{v:+.0%}") if col == "gap_vs_page" else (lambda v: f"{v:.0%}")
    text = [[fmt(piv.iat[i, j]) + ("*" if ses.iat[i, j] < 1000 else "") for j in range(6)] for i in range(len(order))]
    c1, c2 = st.columns([1.5, 1])
    with c1, st.container(border=True):
        if col == "gap_vs_page":
            scale, zmin, zmax = [[0, ORANGE], [0.5, "#f7f6f2"], [1, BLUE]], -0.3, 0.3
        else:
            scale, zmin, zmax = [[i / (len(BLUES) - 1), c] for i, c in enumerate(BLUES)], 0.1, 0.9
        fig = go.Figure(go.Heatmap(z=piv.values, x=PAGES, y=order, text=text, texttemplate="%{text}",
                                   colorscale=scale, zmin=zmin, zmax=zmax, xgap=3, ygap=3, showscale=False,
                                   hovertemplate="%{y} on %{x}: %{text}<extra></extra>"))
        for i in range(len(order)):
            for j in range(6):
                if fpm.iat[i, j] == 1:
                    fig.add_shape(type="rect", x0=j - 0.5, x1=j + 0.5, y0=i - 0.5, y1=i + 0.5,
                                  line=dict(color=ORANGE, width=3))
        fig.update_layout(title=f"{view} by profile and page (orange box = friction point)",
                          yaxis=dict(autorange="reversed"))
        show(fig, 400)
        st.caption("\\* fewer than 1,000 genuine sessions; read with caution.")
    with c2, st.container(border=True):
        tp = fp.head(8).iloc[::-1]
        fig = go.Figure(go.Bar(x=tp.missed_engaged_sessions, y=tp.profile_name + " · " + tp.page,
                               orientation="h", marker_color=[PROFILE_COLOR[p] for p in tp.profile_name],
                               text=tp.missed_engaged_sessions.map(lambda v: f"{v:,.0f}"),
                               textposition="outside", cliponaxis=False))
        fig.update_layout(title="Missed engaged sessions by friction point",
                          xaxis=dict(visible=False, range=[0, tp.missed_engaged_sessions.max() * 1.35]))
        show(fig, 440)
    with st.expander("Friction point table"):
        t = fp[["profile_name", "page", "sessions", "engaged_rate", "page_average", "missed_engaged_sessions"]]
        t.columns = ["Profile", "Page", "Sessions", "Engaged rate", "Page average", "Missed engaged sessions"]
        st.dataframe(t.style.format({"Sessions": "{:,.0f}", "Engaged rate": "{:.0%}", "Page average": "{:.0%}",
                                     "Missed engaged sessions": "{:,.0f}"}), hide_index=True,
                     use_container_width=True)

# ======================= AI advisor =======================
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
                       (("explor", "weekday", "weekend"), "Exploratory analysis"),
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
        return (f"**Key findings**\n\n- {flag_share:.0%} of six-page sessions look automated, mostly on "
                f"Radio ({bot.loc['Radio', 'pct_flagged']:.0%}).\n"
                f"- The strongest driver of engagement is {D['rank'].iloc[0].driver.lower()}, followed "
                "by returning-user share and US vs non-US.\n"
                f"- Top priority: **{top.profile}** ({top.share_of_genuine:.0%} of genuine sessions, "
                f"{top.engaged_rate:.0%} engaged). Recommended: {top.service}.")
    return ("I can explain the bot screening, the predictive drivers, the five user profiles, "
            "the friction map, or recommend services. Try: *Which profile should USDA "
            "prioritize?*")


with tabs[6]:
    online = bool(secret("GROQ_API_KEY"))
    headline("Ask the USDA Digital Strategy Advisor",
             "Connected to a Groq language model and grounded in this project's results." if online else
             "Offline mode: no API key found, so answers come straight from the analysis summary. "
             "Add GROQ_API_KEY to Streamlit secrets to enable the language model.")
    if "chat" not in st.session_state:
        st.session_state.chat = []
    ex = st.columns(4)
    examples = ["Which profile should USDA prioritize first, and why?",
                "How did you separate bots from real visitors?",
                "What should USDA do for international visitors?",
                "Where do new mobile users struggle?"]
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
