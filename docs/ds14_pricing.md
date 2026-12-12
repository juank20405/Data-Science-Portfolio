# DS-14 · Price elasticity under endogenous pricing

**Data Science** · Instrumental variables, Panel econometrics, Monte Carlo, Empirical Bayes

**Question.** A grocery chain's own sales history says customers barely react to price. Prices were set by people watching demand, so that history cannot be read at face value.

- Executed notebook, with every output: [notebooks/ds14_pricing.ipynb](../notebooks/ds14_pricing.ipynb)
- Source (jupytext percent format): [notebooks/ds14_pricing.py](../notebooks/ds14_pricing.py)
- Project page: [https://juancarlosmorales.netlify.app/projects/ds14-price-elasticity/](https://juancarlosmorales.netlify.app/projects/ds14-price-elasticity/)

> **76% → 95%** — of the best achievable profit from the same sales history: fixed effects against 2SLS with cost instruments

## Summary

Read from two years of sales history, a 10% price rise in Personal care costs 15% of volume. The true figure is 29%. Prices were raised in the weeks demand was strong, which biases a fixed-effects elasticity toward zero by 1.8 points in every category, with confidence intervals that contain the truth in none of 400 simulated markets.

Two-stage least squares with two cost-side instruments removes the bias. Its 95% intervals cover in 95.6% of simulations, a randomised price test agrees (3.49 ± 0.35 against a true 3.53), and the pricing plan built on it captures 95% of the best achievable profit, against 76% for the naive plan.

## Key figures

| Measure | Value |
|---|---|
| Bias of fixed effects, elasticity points | −1.8 |
| 2SLS interval coverage, nominal 95% | 95.6% |
| First-stage F, mean over simulations | 254 |
| Share of oracle profit: naive → 2SLS | 76% → 95% |

## Decisions this analysis supports

1. **Stop pricing from fixed-effects elasticities.** They are biased by 1.8 points toward zero and say every price should rise. Across 200 simulated markets the plan built on them leaves 2.3% of annual profit on the table compared with the 2SLS plan.
2. **Cut Personal care by the full 10% cap, raise Pantry staples by the cap.** Personal care's elasticity (3.1, confirmed at 3.5 by the price test) is far above its break-even of 2.5; staples sit far below theirs. Raise Beverages by about 8%.
3. **Hold Snacks and run the next price test there.** Its estimate (2.51) lands on the break-even (2.5); the chance of moving the wrong way is 48%. It is the only category where better information changes the action.
4. **Keep the instruments under review.** A passing overidentification test is not clearance: in the stress test it misses violations that have already wrecked interval coverage.

## Chapters

1. Model
2. Estimators
3. Estimates
4. Monte Carlo
5. Stress tests
6. Partial pooling
7. Price test
8. Decision
9. Tests
10. Limitations

## Methods

- Two-way fixed effects
- 2SLS with shift-share instrument
- Cluster-robust inference
- First-stage F, Wu-Hausman, Sargan
- Monte Carlo coverage study
- Weak and invalid instruments
- Empirical-Bayes partial pooling
- ANCOVA on a randomised test
- Decision under estimation uncertainty

## Stack

Python, linearmodels, statsmodels, NumPy, pandas, SciPy, matplotlib, pytest

## Data

Simulated data. The demand and pricing equations are written down in section 1 and every row is drawn from them, so the true elasticities are known and every estimate can be scored. Nothing comes from an employer or a client.

## Run it

```
pip install -r requirements.txt
cd notebooks
jupytext --to ipynb ds14_pricing.py --execute
```

The notebook ends by running its own tests. The seed is fixed, so the figures are the same on every run.
