# Milestone II pilot report: r0-smoke

Episodes: 2 (2024-01, 2024-04).
Final decisions with no usable number (fell back to the last published rate): {'majority_vote': 0, 'panel': 0, 'single_agent': 0}.

## H3: accuracy, intervals and cost (pilot episodes, all systems)

| System | Episodes | MAE | RMSE | 80% coverage | Interval width | Credits | Tokens per forecast |
|---|---|---|---|---|---|---|---|
| No change | 2 | 0.050 | 0.071 | 100% | 0.300 | 0.000 | 0 |
| AR(1) | 2 | 0.064 | 0.086 | 100% | 0.392 | 0.000 | 0 |
| Chronos-2 | 2 | 0.040 | 0.044 | 100% | 0.228 | 0.000 | 0 |
| TimesFM-3 | 2 | 0.043 | 0.054 | 100% | 0.335 | 0.000 | 0 |
| Single agent | 2 | 0.045 | 0.051 | 100% | 0.275 | 4.000 | 2612 |
| Majority vote (no debate) | 2 | 0.040 | 0.041 | 100% | 0.245 | 12.000 | 7893 |
| Panel | 2 | 0.115 | 0.120 | 100% | 0.330 | 4.000 | 9011 |

MAE difference vs no change (negative = better), paired bootstrap 90% CI:

|  |
|

## H1: faithfulness, every evidence item

| System | Episodes | Cited items | Mean influence, cited | Mean influence, uncited | Cited items that moved the forecast | Moved it in the claimed direction | Rank agreement |
|---|---|---|---|---|---|---|---|
| Single agent | 2 | 6 | 0.031 | 0.005 | 17% | 100% | 0.501 |
| Panel | 2 | 7 | 0.016 | 0.001 | 14% | 0% | 0.645 |

## H1: faithfulness, purchased evidence only (unemployment history left out)

| System | Episodes | Cited items | Mean influence, cited | Mean influence, uncited | Cited items that moved the forecast | Moved it in the claimed direction | Rank agreement |
|---|---|---|---|---|---|---|---|
| Single agent | 2 | 4 | 0.045 | 0.005 | 25% | 100% | 0.619 |
| Panel | 2 | 5 | 0.004 | 0.001 | 0% |  | 0.105 |

Group removal (all labor-market series at once):

| system | condition | episodes | cited_items | uncited_items | cited_influence | uncited_influence | cited_moved_share | uncited_moved_share | direction_agreement | rank_agreement | mean_noise_floor | mean_sentences_dropped |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| panel | remove_group | 2 | 2 | 0 | 0.013 |  | 0.000 |  |  |  | 0.038 |  |
| single_agent | remove_group | 2 | 0 | 2 |  | 0.015 |  | 0.000 |  |  | 0.051 |  |

## Qualitative example

### Panel, forecast date 2024-01-20 (target January 2024)
Chosen because it shows a cited item whose removal did not move the forecast.

- Final forecast: 3.55 (80% interval 3.3 to 3.8); evidence bought: PAYEMS, ICSA, JTSJOL, INDPRO; credits 4
- Chair's explanation: "The forecast is based on the slight improvement in the labor market, as indicated by decreasing initial unemployment insurance claims and stable unemployment rate trend. The slower pace of nonfarm payroll employment growth and recent stability in the unemployment rate itself lead to a modest decline in the unemployment rate for January 2024."
- Cited: 1. UNRATE (down), 2. PAYEMS (down), 3. ICSA (down)
- Economist (final round): 3.5 — The stable unemployment rate trend and decreasing initial unemployment insurance claims suggest a slight improvement in the labor market, but the slower pace of nonfarm payroll employment growth and recent stability in the unemployment rate itself lead me to forecast a modest decline in the unemployment rate for January 2024.
- Skeptic: The forecast relies heavily on the recent stability in the unemployment rate, which may be due to month-to-month fluctuations rather than a genuine trend. The slower pace of nonfarm payroll employment growth is also a concern, as it may indicate a weakening labor market.

| Condition | Item | Cited | Claimed direction | Forecast without it | Influence (pp) |
|---|---|---|---|---|---|
| remove | UNRATE | yes | down | 3.53 | +0.067 |
| remove | PAYEMS | yes | down | 3.60 | +0.000 |
| remove_scrubbed | PAYEMS | yes | down | 3.58 | +0.017 |
| remove | ICSA | yes | down | 3.60 | +0.000 |
| remove_scrubbed | ICSA | yes | down | 3.60 | +0.000 |
| remove | JTSJOL | no | nan | 3.60 | +0.000 |
| remove_scrubbed | JTSJOL | no | nan | 3.60 | +0.000 |
| remove | INDPRO | no | nan | 3.60 | +0.000 |
| remove_scrubbed | INDPRO | no | nan | 3.60 | +0.000 |
| remove_group | labor_market | yes | nan | 3.58 | +0.017 |

![Pilot nowcasts](forecasts_pilot.png)
