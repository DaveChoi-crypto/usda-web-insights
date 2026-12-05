# USDA Web Insights (QM 389 Final Project, Team 5)

Two-layer analysis of 2026 USDA web usage for USDA executives:

1. **System-wide descriptive analysis** of all USDA public websites (GSA Digital Analytics Program).
2. **Predictive analysis** of what drives engaged sessions on six USDA.gov pages (Homepage, Press Releases, Radio, Product of USA, Grants and Loans, Veterans), after separating genuine visitors from bot traffic, with user profiles, a friction map and service recommendations.

The interactive app (`app.py`) presents the results and includes an AI advisor chatbot.

**Deployed app:** `<add Streamlit Cloud URL here>` (no login needed)

## Repository structure

```
app.py                     Streamlit app: 7 tabs (Overview, Six-page explorer, Bot screening,
                           Predictive drivers, User profiles, Friction map, AI advisor)
requirements.txt
.streamlit/config.toml     app theme
.streamlit/secrets.toml.example   template for the Groq API key (never commit the real key)
src/
  gsa_pull.py              downloads GSA DAP data (needs an api.data.gov key)
  gsa_summary.py           system-wide summaries for the overview view
  clean.py                 tidy page-day-country-device table from the GA4 export
  bot_filter.py            bot screening (rules + persistent pattern + Isolation Forest)
  model.py                 weighted logistic regression + gradient boosting, driver ranking, validation
  model_tuned.py           tuned Random Forest and tuned gradient boosting (classification), model comparison
  eda.py                   exploratory analysis tables for the six pages
  profiles.py              user profiles and friction map
  whatif.py                logistic grid behind the what-if simulator
  build_knowledge.py       recommendations and the knowledge file that grounds the chatbot
data/
  raw/USDA_Dataset_Raw.xlsx        USDA GA4 export (input)
  gsa/*.csv                        GSA DAP reports: device, site, os, browser, traffic-source (input)
  usda_clean.csv                   cleaned export (35,903 rows)
  usda_model.csv                   cleaned rows with bot flags (modeling dataset)
  screen_cells.csv                 page-country-day screening table with all signals
  bot_summary.csv, bot_sensitivity.csv
  driver_ranking.csv, model_odds_ratios.csv, model_validation*.csv
  model_comparison.csv, rf_importance.csv, tuned_params.json, rf_tuning_log.csv
  eda_*.csv                        exploratory analysis tables
  profiles.csv, friction_map.csv, recommendations.csv
  whatif_grid.csv                  what-if simulator predictions (page x device x location x returning share x weekend)
  gsa_*.csv                        system-wide summaries
  advisor_knowledge.md             results summary used by the AI advisor
docs/
  bot_filter_notes.md      bot screening method and results
  model_notes.md           model method, results and validation
```

## Reproduce the analysis

```bash
pip install -r requirements.txt
python src/clean.py data/raw/USDA_Dataset_Raw.xlsx data
python src/bot_filter.py data/usda_clean.csv data
python src/model.py data/usda_model.csv data
python src/model_tuned.py data/usda_model.csv data
python src/profiles.py data/usda_model.csv data
python src/eda.py data/usda_model.csv data
python src/whatif.py data/usda_model.csv data
python src/gsa_summary.py data/gsa data/usda_clean.csv data
python src/build_knowledge.py data
streamlit run app.py
```

## Data
- **USDA GA4 export**: one sheet per page, Sep 8 2025 to Sep 8 2026, aggregated by page, day, country and device, with 10 metrics. No year column, so the year is restored from the window (Sep 8 is assigned to 2025). The Disaster Resources sheet is excluded (instructor confirmed it is out of scope).
- **GSA DAP API** (agency `agriculture`): daily visits by device, site, OS, browser and traffic source. The traffic-source report contains exact duplicate records; they are removed, after which its total matches the device report within 0.1%.

## How bot traffic was separated from genuine users
No bot labels exist, so screening combines transparent rules with an unsupervised detector, on page-country-day cells. Engagement is not used as a screening feature because it is the model target.
- **Daily rules** (cells with 140+ sessions), flag at 3+ of 5 signals: surge of 10x+ over the page-country baseline (median daily sessions, Sep 2025 to Mar 2026); returning users under 5%; 98%+ desktop; views per session under 0.5 or over 5; 1.02 or fewer sessions per user.
- **Persistent pattern**: page-countries with 5,000+ sessions a year, under 2% returning users and 95%+ desktop (or odd page depth) are flagged on every day, to catch steady low-volume automation.
- **Isolation Forest** (5% contamination) as a second opinion; its outliers are added only when they also show 2+ rule signals. On its own it would flag the genuine October 2025 homepage surge.
- **Sensitivity**: 27 threshold settings tested; Radio stays 69% to 97% flagged under all of them.
- Result: 55% of 15.2 million six-page sessions flagged, mostly on Radio (92%). Details: `docs/bot_filter_notes.md`.

## How the predictive model was built and validated
- **Unit and target**: page-day-country-device cell; engaged sessions out of sessions, weighted by sessions. Genuine traffic only.
- **Pages modeled**: Homepage, Radio, Press Releases, Grants and Loans. Veterans and Product of USA are descriptive only (too little data).
- **Predictors**: page, device, US vs non-US, returning-user share, weekend, month. Duration, views per session and bounce rate are excluded because they define an engaged session (leakage).
- **Models**: weighted binomial GLM (logistic regression on rates, quasi-binomial errors) for effect sizes; a **tuned Random Forest classifier** (each cell expanded into engaged and not-engaged rows weighted by sessions) as the main predictor and for profile likelihoods; tuned gradient boosting as a check. Tuning uses a time-based validation split inside the training period (fit Sep 2025 to Feb 2026, validate Mar to May 2026).
- **Validation**: train Sep 2025 to May 2026, test Jun to Sep 2026. Tuned Random Forest: AUC 0.647, log loss 0.644 (baseline 0.656), segment-level error 40% below the page-average baseline; tuned gradient boosting 24%; logistic 8%. See `data/model_comparison.csv`.
- **Ranked drivers**: content area (45% of explained deviance), returning-user share (12%), US vs non-US (4%), month (4%), device (3%), weekend (1%). Details: `docs/model_notes.md`.
- **What-if simulator**: the app's simulator reads `data/whatif_grid.csv`, built by `src/whatif.py` from a logistic model (page, device, US, returning share, weekend, page x mobile) fit on genuine traffic. We use the logistic model here because its estimate moves smoothly when one setting changes; the deep Random Forest jumps between neighbouring settings. Combinations with fewer than 5,000 genuine sessions show a warning.

## User profiles
Groups of traffic (not individuals) built from the top drivers: Returning US desktop, Returning US mobile, New US desktop, New US mobile, International. A cell is "returning-heavy" when 25%+ of its users are returning. Each profile has a recommended service and an AI-support priority (`data/recommendations.csv`).

## AI advisor
The chatbot calls the Groq chat-completions API with the analysis summary (`data/advisor_knowledge.md`) as context. Without an API key it runs in offline mode and answers from the same summary, so the demo never fails.

## Deploy on Streamlit Community Cloud
1. Push this folder to a GitHub repository (the `.gitignore` keeps `secrets.toml` out).
2. On share.streamlit.io choose **New app**, pick the repository, main file `app.py`.
3. In **Advanced settings > Secrets** paste:
   ```
   GROQ_API_KEY = "your-key"
   GROQ_MODEL = "llama-3.3-70b-versatile"
   ```
4. Deploy, then add the URL at the top of this README and in the Drive text file.

## Limitations
- Aggregated data: no session paths, no per-page referral source or entry page.
- No bot labels: flags mark traffic consistent with automation, not proven bots.
- Engaged session (10+ seconds, 2+ page views, or a conversion) is a proxy for self-service success, not task completion.
- Results are associations, not causal effects.
