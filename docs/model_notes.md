# Engagement model: method and results

**Data.** Genuine traffic only (bot filter applied), 30,118 page-day-country-device cells on four pages: Homepage, Radio, Press Releases, Grants and Loans. Veterans and Product of USA are too small to model and stay descriptive. Grants and Loans was added to the modeled pages (the midterm listed three); it has 1,563 cells and is the main service page, so it is needed for the self-service comparison.

**Target.** Engaged sessions out of sessions, each cell weighted by its sessions.

**Predictors.** Content area (page), device, US vs non-US, returning-user share, weekend, month. Duration, views per session and bounce rate are excluded because they define an engaged session.

## Driver ranking
Share of the GLM's explained deviance lost when each predictor is dropped (full year), and gradient-boosting permutation importance on the test period (increase in weighted error).

| Rank | Driver | Deviance share (GLM) | Permutation importance (GB) |
|---|---|---|---|
| 1 | Content area (page) | 45.2% | 0.082 |
| 2 | Returning-user share | 12.1% | 0.021 |
| 3 | US vs non-US | 3.9% | 0.023 |
| 4 | Month | 3.9% | not used |
| 5 | Device | 3.1% | about 0 |
| 6 | Page x mobile interaction | 1.9% | not used |
| 7 | Weekend | 1.4% | about 0 |

The full-year GLM explains 34.7% of the deviance.

## Effect sizes (odds ratios, genuine traffic)
| Factor | Odds ratio | Reading |
|---|---|---|
| Grants and Loans vs Homepage | 2.08 | about twice the odds of an engaged session |
| Press Releases vs Homepage | 0.62 | |
| Radio vs Homepage | 0.24 | Radio is a pass-through page to audio |
| Mobile vs desktop | 0.80 | mobile sessions engage less, overall |
| Tablet/other vs desktop | 1.58 | small group |
| US vs non-US | 1.41 | US visitors engage more |
| Returning share, +10 points | 1.15 | familiar visitors engage more |
| Weekend vs weekday | 0.83 | |

The device effect depends on the page: on Press Releases mobile sessions engage more than desktop (68% vs 50%), while on Grants and Loans and the Homepage desktop is higher.

## With and without the bot filter
| Factor | Filtered | Unfiltered |
|---|---|---|
| US vs non-US | 1.41 | 0.72 |
| Mobile vs desktop | 0.80 | 0.96 |
| August 2026 vs September 2025 | 1.17 | 2.61 |

Without the filter, US visitors look *less* engaged than foreign visitors, because much of the foreign traffic is automated and some of it registers as engaged. The filter reverses this finding, so the bot step changes the business conclusion.

## Validation (train Sep 2025 to May 2026, test Jun to Sep 2026)
| Model | Cell-level weighted MAE | Log loss gain vs baseline | Segment-level weighted MAE |
|---|---|---|---|
| Baseline (page average) | 0.149 | 0% | 0.066 |
| Weighted logistic (GLM) | 0.150 | -1.8% | 0.061 |
| Gradient boosting | 0.143 | +1.7% | 0.045 |

Segments are page x device x US with at least 500 test sessions. Month is left out of the validation models because the test months do not appear in training.

**Reading.** Single cells are very noisy (many hold 14 to 28 sessions), so no model predicts them much better than the page average. At the segment level, which is the level used for user profiles, gradient boosting cuts the error by about a third and the GLM by about 8%. We therefore use the GLM to explain effects. After tuning (next section), the Random Forest became the main predictor and scores the profile likelihoods.

## Tuned Random Forest (added after midterm feedback)
The instructor asked for a stronger, tuned model such as a Random Forest for the classification task. We framed the task as classification: every genuine session is a case, engaged or not. Each cell becomes two weighted rows (engaged sessions with label 1, the rest with label 0), which is the same as fitting on individual sessions. Features: page, device, US vs non-US, returning-user share, weekend.

**Tuning.** Grid search on a time-based validation split inside the training period (fit Sep 2025 to Feb 2026, validate Mar to May 2026), scored by weighted log loss. Random Forest grid: max depth 6/10/16/24/none, minimum leaf 5/20/100/400 rows, max features sqrt/0.6/1.0 (60 settings); best: no depth limit, minimum leaf 5, all features, refit with 500 trees. Gradient boosting got the same treatment (24 settings); best: learning rate 0.1, 15 leaves, minimum leaf 200, 200 iterations.

| Model (test Jun to Sep 2026) | AUC | Log loss | Brier | Segment error | Segment error vs baseline |
|---|---|---|---|---|---|
| Baseline (page average) | 0.616 | 0.656 | 0.232 | 0.066 | 0% |
| Weighted logistic regression | 0.635 | 0.668 | 0.235 | 0.061 | -8% |
| Gradient boosting (tuned) | 0.648 | 0.649 | 0.229 | 0.051 | -24% |
| Random Forest (tuned) | 0.647 | 0.644 | 0.227 | 0.040 | -40% |

The tuned Random Forest has the lowest log loss, Brier score and segment error, and its AUC is within 0.001 of tuned boosting. It is now the main predictive model and scores the profile likelihoods. AUC values around 0.65 are modest because the features describe whole cells, not individual visitors.

**Random Forest permutation importance** (increase in test log loss when a feature is shuffled): content area 0.092, US vs non-US 0.058, returning-user share 0.034, device 0.012, weekend 0.001. The top three drivers are the same as in the logistic model; only the order of US vs non-US and returning share swaps.

## Caveats
- In summer 2026 Homepage mobile engagement rose (68% actual vs 52% predicted), so the mobile gap seen earlier in the year narrowed.
- Radio non-US desktop traffic in the test period engages at 33%, above the earlier level, and may still contain automation the filter missed.
- Effects are associations in aggregated data, not causal effects.
