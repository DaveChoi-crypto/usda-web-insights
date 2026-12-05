# USDA web analytics: results for the AI advisor

## System-wide (GSA analytics.usa.gov, Sep 8 2025 to Sep 8 2026)
- About 288 million visits across 135 USDA domains; 81% desktop.
- Top domains: fas.usda.gov 18%; fs.usda.gov 14%; usda.gov 11%; fns.usda.gov 11%; search.nal.usda.gov 5%
- Channels: Direct 66.9%; Organic Search 23.5%; Unassigned 4.8%; Referral 2.3%; Email 0.9%
- In July and August 2026 the Radio page equals about 83-84% of usda.gov visits.

## Bot screening (six pages, USDA GA4 export)
- 55% of 15.2 million sessions are flagged as likely automated.
- Method: daily rules (surge vs baseline, under 5% returning users, 98%+ desktop, odd views per session, about one session per user), a persistent-pattern rule for steady low-volume automation, and Isolation Forest as a second opinion. No bot labels exist.
- Grants and Loans: 0% flagged; engaged rate 75% all traffic vs 75% genuine.
- Homepage: 3% flagged; engaged rate 56% all traffic vs 58% genuine.
- Press Releases: 17% flagged; engaged rate 50% all traffic vs 53% genuine.
- Product of USA: 0% flagged; engaged rate 51% all traffic vs 51% genuine.
- Radio: 92% flagged; engaged rate 24% all traffic vs 24% genuine.
- Veterans: 0% flagged; engaged rate 64% all traffic vs 64% genuine.

## Predictive drivers of engaged sessions (genuine traffic)
- Models: weighted logistic regression explains effects (odds ratios); a tuned Random Forest classifier is the best predictor and scores profile likelihoods; tuned gradient boosting is a check. Trained Sep 2025-May 2026, tested Jun-Sep 2026.
- Content area (page): 45.2% of explained deviance
- Returning-user share: 12.1% of explained deviance
- Month: 3.9% of explained deviance
- US vs non-US: 3.9% of explained deviance
- Device: 3.1% of explained deviance
- Page x mobile interaction: 1.8% of explained deviance
- Weekend: 1.4% of explained deviance
- Odds ratios: Grants and Loans vs Homepage 2.08; Radio vs Homepage 0.24; mobile vs desktop 0.80; US vs non-US 1.41; +10 points returning share 1.15; weekend 0.83.
- Without the bot filter, US vs non-US is 0.72: bots make foreign traffic look more engaged, so the filter reverses this conclusion.
- Test results, Baseline (page average): AUC 0.616, log loss 0.656, segment error 0.066 (0% lower than the page-average baseline).
- Test results, Weighted logistic regression: AUC 0.635, log loss 0.668, segment error 0.061 (8% lower than the page-average baseline).
- Test results, Gradient boosting (tuned): AUC 0.648, log loss 0.649, segment error 0.051 (24% lower than the page-average baseline).
- Test results, Random Forest (tuned): AUC 0.647, log loss 0.644, segment error 0.040 (40% lower than the page-average baseline).
- Random Forest permutation importance order: Content area (page), US vs non-US, Returning-user share, Device, Weekend.

## Exploratory analysis of the six pages (genuine traffic)
- Homepage: 5,416,284 genuine sessions (97% of all), 58% engaged, 46% mobile, 87% US, returning share 25%, average duration 236 seconds.
- Press Releases: 407,327 genuine sessions (83% of all), 53% engaged, 15% mobile, 72% US, returning share 39%, average duration 150 seconds.
- Radio: 664,611 genuine sessions (8% of all), 24% engaged, 14% mobile, 31% US, returning share 22%, average duration 64 seconds.
- Product of USA: 22,116 genuine sessions (100% of all), 51% engaged, 40% mobile, 88% US, returning share 28%, average duration 149 seconds.
- Grants and Loans: 375,691 genuine sessions (100% of all), 75% engaged, 60% mobile, 98% US, returning share 27%, average duration 110 seconds.
- Veterans: 10,334 genuine sessions (100% of all), 64% engaged, 73% mobile, 96% US, returning share 17%, average duration 135 seconds.
- Weekdays engage more than weekends: Monday 59%, Saturday 46%, Sunday 51%.
- Engaged rate rises with returning-user share up to the 30-40% band: 0-10% returning 36%; 10-20% returning 50%; 20-30% returning 59%; 30-40% returning 66%; 40%+ returning 60%.

## User profiles (groups of traffic, not individuals)
- New US mobile (P4): 31% of genuine sessions, 51% engaged, underserved. Priority 1. Recommended service: Mobile-first homepage with top tasks and a guided assistant. Largest group and underserved on the Homepage, the biggest friction point by volume. Put the top tasks above the fold on mobile, simplify the menu, and add a conversational assistant or guided search for first-time visitors. AI priority: High: mobile homepage assistant.
- International (P5): 19% of genuine sessions, 40% engaged, underserved. Priority 2. Recommended service: Language support and clearer routing for international visitors. Underserved on Press Releases, the Homepage and Grants and Loans. Offer translated summaries and route visitors to the right agency content (for example the Foreign Agricultural Service, the largest USDA site by visits). AI priority: High: multilingual assistant.
- New US desktop (P3): 13% of genuine sessions, 56% engaged, average. Priority 3. Recommended service: Guided 'start here' paths and plain-language summaries. Average overall but struggles on Press Releases and Product of USA. Add a short plain-language summary at the top of releases and guided paths to programs. AI priority: Medium: program-finder chatbot on desktop.
- Returning US desktop (P1): 29% of genuine sessions, 66% engaged, well served. Priority 4. Recommended service: Keep the current structure; add alerts and saved quick links. Well served. Offer email or text alerts for press releases and program updates, and quick links to frequent tasks. Avoid redesigns that disrupt familiar navigation. AI priority: Low: optional search assistant.
- Returning US mobile (P2): 7% of genuine sessions, 64% engaged, well served. Priority 5. Recommended service: Mobile shortcuts and deadline reminders. Well served. Pin Grants and Loans entry points on mobile and offer reminders for application deadlines. AI priority: Low: notifications.

## Friction points (profile x page, 5+ points below the page average)
- New US mobile on Homepage: 50% vs page average 58% (1,982,167 sessions; about 151,737 missed engaged sessions).
- International on Homepage: 52% vs page average 58% (700,460 sessions; about 41,160 missed engaged sessions).
- International on Press Releases: 39% vs page average 53% (112,019 sessions; about 15,573 missed engaged sessions).
- New US desktop on Press Releases: 27% vs page average 53% (43,467 sessions; about 11,344 missed engaged sessions).
- International on Grants and Loans: 57% vs page average 75% (8,932 sessions; about 1,651 missed engaged sessions).
- New US desktop on Product of USA: 35% vs page average 51% (4,270 sessions; about 721 missed engaged sessions).
- New US mobile on Product of USA: 43% vs page average 51% (6,895 sessions; about 613 missed engaged sessions).
- International on Product of USA: 46% vs page average 51% (2,601 sessions; about 149 missed engaged sessions).

## Caveats
- Engaged session (GA4) = 10+ seconds, 2+ page views, or a conversion; it is a proxy for self-service success, not task completion.
- Data is aggregated by page, day, country and device; no session paths, referral source per page or entry page.
- Radio is a pass-through page to audio, so low engagement there is partly expected.
- Veterans and Product of USA have little data; read their numbers with caution.
