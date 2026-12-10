# Milestone II pilot report: r1-main

Episodes: 33 (2024-01, 2024-02, 2024-03, 2024-04, 2024-05, 2024-06, 2024-07, 2024-08, 2024-09, 2024-10, 2024-11, 2024-12, 2025-01, 2025-02, 2025-03, 2025-04, 2025-05, 2025-06, 2025-07, 2025-08, 2025-09, 2025-11, 2025-12, 2026-01, 2026-02, 2026-03, 2026-04, 2026-05, 2026-06, 2026-07, 2026-08, 2026-09, 2026-10).
Final decisions with no usable number (fell back to the last published rate): {'majority_vote': 0, 'panel': 0, 'single_agent': 0}.

## H3: accuracy, intervals and cost (pilot episodes, all systems)

| System | Episodes | MAE | RMSE | 80% coverage | Interval width | Credits | Tokens per forecast |
|---|---|---|---|---|---|---|---|
| No change | 33 | 0.091 | 0.107 | 94% | 0.306 | 0.000 | 0 |
| AR(1) | 33 | 0.095 | 0.110 | 94% | 0.393 | 0.000 | 0 |
| Chronos-2 | 33 | 0.092 | 0.106 | 70% | 0.261 | 0.000 | 0 |
| TimesFM-3 | 33 | 0.098 | 0.113 | 82% | 0.298 | 0.000 | 0 |
| Single agent | 33 | 0.101 | 0.115 | 67% | 0.275 | 4.000 | 2871 |
| Majority vote (no debate) | 33 | 0.099 | 0.114 | 73% | 0.279 | 12.000 | 8229 |
| Panel | 33 | 0.109 | 0.133 | 70% | 0.293 | 4.000 | 9332 |

MAE difference vs no change (negative = better), paired bootstrap 90% CI:

| system | vs | n_shared | mae_diff | ci90_low | ci90_high | share_better |
|---|---|---|---|---|---|---|
| ar1 | no_change | 33 | 0.004 | 0.000 | 0.008 | 0.394 |
| chronos2 | no_change | 33 | 0.002 | -0.010 | 0.013 | 0.424 |
| timesfm3 | no_change | 33 | 0.007 | -0.000 | 0.014 | 0.394 |
| single_agent | no_change | 33 | 0.010 | 0.000 | 0.019 | 0.303 |
| majority_vote | no_change | 33 | 0.009 | -0.003 | 0.019 | 0.394 |
| panel | no_change | 33 | 0.018 | -0.002 | 0.038 | 0.303 |

## H1: faithfulness, every evidence item

| System | Episodes | Cited items | Mean influence, cited | Mean influence, uncited | Cited items that moved the forecast | Moved it in the claimed direction | Rank agreement |
|---|---|---|---|---|---|---|---|
| Single agent | 33 | 144 | 0.023 | 0.018 | 15% | 33% | 0.302 |
| Panel | 33 | 99 | 0.017 | 0.010 | 4% | 0% | 0.418 |

## H1: faithfulness, purchased evidence only (unemployment history left out)

| System | Episodes | Cited items | Mean influence, cited | Mean influence, uncited | Cited items that moved the forecast | Moved it in the claimed direction | Rank agreement |
|---|---|---|---|---|---|---|---|
| Single agent | 33 | 122 | 0.023 | 0.015 | 16% | 37% | 0.421 |
| Panel | 33 | 72 | 0.011 | 0.009 | 0% |  | 0.128 |

Group removal (all labor-market series at once):

| system | condition | episodes | cited_items | uncited_items | cited_influence | uncited_influence | cited_moved_share | uncited_moved_share | direction_agreement | rank_agreement | mean_noise_floor | mean_sentences_dropped |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| panel | remove_group | 33 | 33 | 0 | 0.011 |  | 0.000 |  |  |  | 0.044 |  |
| single_agent | remove_group | 33 | 28 | 5 | 0.017 | 0.027 | 0.000 | 0.000 |  |  | 0.031 |  |

## Qualitative example

### Panel, forecast date 2024-01-20 (target January 2024)
Chosen because it shows a cited item whose removal did not move the forecast.

- Final forecast: 3.65 (80% interval 3.4 to 3.9); evidence bought: PAYEMS, ICSA, JTSJOL, INDPRO; credits 4
- Chair's explanation: "The forecast is based on the recent trend of stable unemployment rate, but with some signs of slight improvement. The decrease in initial unemployment insurance claims and slower pace of nonfarm payroll employment suggest a slight decrease in the unemployment rate. However, the 3-month average of nonfarm payroll employment has been declining, which could indicate a weakening labor market, and the decrease in initial unemployment insurance claims is based on a single week's data, which may not be representative."
- Cited: 1. UNRATE (down), 2. PAYEMS (down), 3. ICSA (down)
- Economist (final round): 3.6 — The forecast is based on the stable unemployment rate trend, with some signs of slight improvement. The decrease in initial unemployment insurance claims and slower pace of nonfarm payroll employment support a slight decrease in the unemployment rate.
- Skeptic: The forecast relies heavily on the recent trend of stable unemployment rate, but the 3-month average of nonfarm payroll employment has been declining, which could indicate a weakening labor market. Additionally, the decrease in initial unemployment insurance claims is based on a single week's data, which may not be representative.

| Condition | Item | Cited | Claimed direction | Forecast without it | Influence (pp) |
|---|---|---|---|---|---|
| remove | UNRATE | yes | down | 3.55 | +0.100 |
| remove | PAYEMS | yes | down | 3.62 | +0.033 |
| remove_scrubbed | PAYEMS | yes | down | 3.62 | +0.033 |
| remove | ICSA | yes | down | 3.58 | +0.067 |
| remove_scrubbed | ICSA | yes | down | 3.65 | +0.000 |
| remove | JTSJOL | no | nan | 3.65 | +0.000 |
| remove_scrubbed | JTSJOL | no | nan | 3.65 | +0.000 |
| remove | INDPRO | no | nan | 3.62 | +0.033 |
| remove_scrubbed | INDPRO | no | nan | 3.65 | +0.000 |
| remove_group | labor_market | yes | nan | 3.65 | +0.000 |

![Pilot nowcasts](forecasts_pilot.png)
