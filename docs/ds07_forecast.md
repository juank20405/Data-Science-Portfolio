# DS-07 · Demand forecasting, tested the way it will be used

**Data Science** · Time series, Rolling-origin backtest, Conformal prediction, Newsvendor

**Question.** A delivery service fixes its driver rota three weeks ahead. How many orders will each zone have, how wrong can that be, and how many drivers should be scheduled?

- Executed notebook, with every output: [notebooks/ds07_forecast.ipynb](../notebooks/ds07_forecast.ipynb)
- Source (jupytext percent format): [notebooks/ds07_forecast.py](../notebooks/ds07_forecast.py)
- Project page: [https://juancarlosmorales.netlify.app/projects/ds07-demand-forecasting/](https://juancarlosmorales.netlify.app/projects/ds07-demand-forecasting/)

> **75% → 92%** — true coverage of a 90% forecast band: in-sample residuals against conformal intervals from the backtest

## Summary

Six zones, three years of daily orders, and a rota fixed every Monday for the week that starts three weeks later. Under a rolling-origin backtest that reproduces that calendar, a global gradient-boosted model has a WAPE of 13.8%, against 15.6% for exponential smoothing and 17.6% for the seasonal naive forecast. The same model appears to score 9.8% under random cross-validation.

The rota needs a quantile, not a point. Intervals from in-sample residuals claim 90% and cover 75%; conformal intervals built from past backtest errors cover 92%. Feeding that distribution to a whole-driver newsvendor rule lowers the annual staffing cost by 22% against current practice. Two planted traps did not behave as intended and are reported as they came out.

## Key figures

| Measure | Value |
|---|---|
| WAPE 3 to 4 weeks ahead: naive / ETS / boosting | 18% / 16% / 14% |
| True coverage of a 90% band: in-sample → conformal | 75% → 92% |
| Error as it would be reported by random CV | 13.8% → 9.8% |
| Annual staffing cost against current practice | −22% |

## Decisions this analysis supports

1. **Staff each zone-day to the whole number of drivers with the lowest expected cost.** Against current practice that cuts the annual staffing cost from \$688K to \$534K (22%) and serves every order on 73% of zone-days, the rate the cost ratio calls for.
2. **Re-price the two cost parameters every quarter.** At today's costs a fixed 10% buffer is within 1% of the rule. If an unserved order cost \$24, the buffer would cost 14% more than the rule; at \$2, 30% more.
3. **Quote accuracy only from the planning-calendar backtest.** The model's error is 13.8% when tested the way it is used, and appears to be 9.8% under random cross-validation and 11.3% with a feature that does not exist on the planning date.
4. **Replace in-sample error bands with conformal intervals.** A band that claims 90% covers 75% of outcomes when built from training residuals and 92% when built from past out-of-sample errors. Do not use short rolling windows: they cover 78%.

## Chapters

1. City
2. Features
3. Backtest
4. Flattery
5. Intervals
6. Hierarchy
7. Rota
8. Tests
9. Limitations

## Methods

- Rolling-origin backtest at the planning horizon
- Holt-Winters ETS
- Global gradient boosting on level-relative targets
- Leakage and random-CV audit
- Split conformal prediction
- Adaptive conformal inference
- OLS hierarchical reconciliation
- Integer newsvendor staffing rule
- Cost sensitivity analysis

## Stack

Python, statsmodels, scikit-learn, NumPy, pandas, matplotlib, pytest

## Data

Simulated data. Six zones are generated from the model in section 1, including a competitor that enters one zone in the final year, so every component of demand is known. Nothing comes from an employer or a client.

## Run it

```
pip install -r requirements.txt
cd notebooks
jupytext --to ipynb ds07_forecast.py --execute
```

The notebook ends by running its own tests. The seed is fixed, so the figures are the same on every run.
