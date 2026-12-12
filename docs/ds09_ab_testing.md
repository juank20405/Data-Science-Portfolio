# DS-09 · An A/B test that survives peeking, noise, a broken split and subgroup hunting

**Data Science** · Experimentation, CUPED, Sequential testing, Multiple testing

**Question.** Spend per customer went up in a two-week test of a new recommendations module. Is the lift real, who is it for, and should it ship?

- Executed notebook, with every output: [notebooks/ds09_ab_testing.ipynb](../notebooks/ds09_ab_testing.ipynb)
- Source (jupytext percent format): [notebooks/ds09_ab_testing.py](../notebooks/ds09_ab_testing.py)
- Project page: [https://juancarlosmorales.netlify.app/projects/ds09-ab-testing-done-right/](https://juancarlosmorales.netlify.app/projects/ds09-ab-testing-done-right/)

> **22% → 5%** — false-positive rate of a test that is checked every morning, before and after sequential boundaries

## Summary

A recommendations module is tested on 120,000 customers of a grocery app. The true lift in spend is 1.4%, about one 86th of the metric's standard deviation. The analysis recovers it (1.6%, interval 0.5% to 2.7%) using pre-experiment spend to remove 31% of the variance, and locates it in the app (2.6%) and not on the web (-0.2%).

Four routine practices would have produced a different answer, and each is measured: checking daily and stopping at the first significant day raises the false-positive rate from 5% to 22%; treating orders as independent raises it to 13% for basket size; unadjusted subgroup reading finds a winning segment in 25% of null experiments; and an assignment bug that loses under 3% of one arm doubles the estimated effect.

## Key figures

| Measure | Value |
|---|---|
| False-positive rate, daily peeking | 21.8% |
| Same, with O'Brien-Fleming boundaries | 5.0% |
| Variance removed by CUPED | 31% |
| Lift in spend: app / web | 2.6% / −0.2% |

## Decisions this analysis supports

1. **Ship the module to the app.** Lift in spend 2.6% (95% interval 1.2% to 4.0%), probability of a positive effect above 99.9%, worth \$19.1M a year (\$9.0M to \$29.2M).
2. **Do not ship it to the web.** Lift -0.2% (-2.1% to 1.6%): centred on zero. Shipping there has a larger expected loss than holding.
3. **Do not report the guardrail as passed.** Support contacts moved +0.17 points with an upper bound of +0.36, above the 0.3-point margin. Ship behind a 5% holdout and re-test at about 118,000 customers per arm.
4. **Change how tests are run.** CUPED as the primary analysis (31% of variance removed). A sample-ratio check before any outcome is read. Daily monitoring only with sequential boundaries: unadjusted peeking has a 22% false-positive rate.

## Chapters

1. Experiment
2. CUPED
3. Ratio metric
4. Sample ratio
5. Sequential
6. Segments
7. Decision
8. Simulation study
9. Tests
10. Limitations

## Methods

- CUPED variance reduction
- Delta method for ratio metrics
- Sample-ratio mismatch test
- O'Brien-Fleming group-sequential boundaries
- Always-valid p-values (mSPRT)
- Benjamini-Hochberg FDR control
- Empirical-Bayes shrinkage
- Expected-loss decision rule
- Non-inferiority guardrail

## Stack

Python, NumPy, pandas, SciPy, statsmodels, matplotlib, pytest

## Data

Simulated data. The experiment is drawn from the model in section 1 with known effects by segment, so every estimate and every error rate can be checked against the truth. Nothing comes from an employer or a client.

## Run it

```
pip install -r requirements.txt
cd notebooks
jupytext --to ipynb ds09_ab_testing.py --execute
```

The notebook ends by running its own tests. The seed is fixed, so the figures are the same on every run.
