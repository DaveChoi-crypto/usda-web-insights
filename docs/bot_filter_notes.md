# Bot screening: method and results

Unit: page x country x day (devices combined). Engagement is not used to screen, because engaged-session rate is the target of the predictive model.

## Method
1. **Daily rules** (cells with 140+ sessions). Five signals: surge of 10x or more over the page-country baseline (median daily sessions, Sep 2025 to Mar 2026), returning users under 5% of users, 98%+ desktop, views per session under 0.5 or over 5, and 1.02 or fewer sessions per user. A cell with 3+ signals is flagged.
2. **Persistent pattern.** A page-country with 5,000+ sessions over the year, under 2% returning users, and either 95%+ desktop or odd views per session, is flagged on every day. This catches steady low-volume automation (for example Hong Kong on Press Releases, about 110 sessions a day) that never passes the daily volume gate.
3. **Isolation Forest** (300 trees, 5% contamination) on log sessions, log surge ratio, returning share, desktop share, views per session and sessions per user. An outlier is added to the flag only when it also shows 2+ rule signals.
4. **Sensitivity test.** 27 settings: volume gate 70/140/280, surge 5x/10x/20x, minimum signals 2/3/4.

## Results
15,196,103 sessions in total; 8,299,740 (54.6%) flagged as likely automated.

| Page | Sessions | Flagged | Share flagged | Range in sensitivity test | Engaged rate, all | Engaged rate, filtered |
|---|---|---|---|---|---|---|
| Homepage | 5,579,781 | 163,497 | 2.9% | 2% to 32% | 56.3% | 57.8% |
| Radio | 8,715,808 | 8,051,197 | 92.4% | 69% to 97% | 24.3% | 23.8% |
| Press Releases | 492,373 | 85,046 | 17.3% | 16% to 26% | 49.7% | 53.1% |
| Grants and Loans | 375,691 | 0 | 0.0% | 0% to 0% | 75.2% | 75.2% |
| Product of USA | 22,116 | 0 | 0.0% | 0% to 3% | 51.5% | 51.5% |
| Veterans | 10,334 | 0 | 0.0% | 0% to 54% | 63.7% | 63.7% |

## Hand review notes
- Radio is mostly automated under every setting tested (69% to 97% flagged). Flagged traffic comes mainly from Singapore, China and Vietnam, plus US desktop days in mid-August 2026 with almost zero engagement.
- Removing flagged Radio traffic barely changes its engaged rate (24.3% to 23.8%) because the automated traffic mixes very low and fairly high engagement. Engagement alone cannot separate bots, as stated at the midterm.
- Press Releases: Hong Kong (3.9% engaged) and Ireland are flagged. Ireland engages at 75% but averages 11.8 views per session with almost no returning users, which looks like a crawler. GA4 counts 2+ page views as engaged, so a crawler can look highly engaged.
- Homepage: flagged traffic is mainly the Netherlands (5.6% engaged), Vietnam and Sierra Leone (0.1% engaged).
- Isolation Forest alone would flag the early-October 2025 US homepage surge (462,000 sessions on Oct 2). That surge is mobile-heavy, with normal returning share and engagement, so the rules keep it as genuine. This is why the anomaly score is used only as a second opinion.
- Grants and Loans, Product of USA and Veterans have no flagged traffic at the chosen setting.

## Limitations
- No ground-truth labels: the flag marks traffic consistent with automation, not proven bots.
- Aggregated data: screening works on page-country-day cells, not sessions.
- The baseline period (Sep 2025 to Mar 2026) can itself contain automation, which would make surges look smaller.
