# ML-02 · Fraud and credit: which purchases to block, and which loans to approve

The project covers two decisions about a rare bad outcome and doubles as a tour of rare-event modelling: four
detectors that need no labels, seven ways of handling a rare class, a graph neural network written with NumPy,
out-of-time validation and backtesting, calibration, a credit scorecard, expected loss, and fairness measures. Every
step states why it is done, what a good and a bad result look like, what came out, and the same thing in plain words.

All data is simulated by the code in this folder. Nothing comes from an employer or a client.

## What is in the project

```
notebooks/ml02_fraud_credit.py    the notebook as plain Python (jupytext "percent" format): the single source
ml/p02_fraud_credit/
    data_gen/simulate.py          the simulator: 500,000 card purchases with three planted kinds of fraud, 40,000 loan
                                  applications with a downturn, a hidden driver of default and a sensitive attribute
    src/features.py               purchase columns that only use the past (velocity, the account's usual, merchant risk)
    src/graph.py                  the weekly account-merchant graph and the neighbour columns built by hand
    src/models.py                 the label-free detectors, the boosted model, the loan benchmark
    src/policy.py                 from a probability to a decision and to dollars, for purchases and for loans
    topics.py                     the 50 topics this project must demonstrate, and what each means here
    requirements.txt              exact library versions
ml/mlkit/                         shared kit; this project adds
    imbalance.py                  undersampling, oversampling, SMOTE, focal loss as an XGBoost objective
    graphsage.py                  a two-layer GraphSAGE with hand-written gradients and Adam
    calibration.py                reliability table, ECE, Platt scaling, isotonic regression, Hosmer-Lemeshow
    scorecard.py                  bins, weight of evidence, information value, points
    fairness.py                   two-proportion test, demographic parity, equal opportunity, disparate impact
```

## What the simulator plants on purpose

- **Stolen cards**: bursts of large purchases, online, from a new device, at night or abroad. Visible in the purchase.
- **Fraud rings**: complicit accounts buying at short-lived collusive merchants. Each purchase looks ordinary; the
  pattern exists only in who buys where. Rings replace their merchants every 16 days.
- **A new tactic** (takeover with small test amounts) that starts on day 120, after the training months.
- Labels that arrive 14 days late, so no column may use a recent fraud.
- For loans: a downturn in the last four quarters, a column whose definition changes, a savings cushion that drives
  default and is not in the data, and a `district` column that stands in for the sensitive group.

## How the notebook is organised

CRISP-DM in 13 chapters (summary, business, data, first look, tests, preparation, models, evaluation, calibration,
dollars, fairness and risks, glossary, decision) and a last chapter that runs the tests. Purchases are split by time:
months 1 to 4 train, month 5 chooses and calibrates, month 6 is opened once. Loans are split both ways: a random 30%
of quarters 1 to 8 (out-of-sample) and quarters 9 to 12 (out-of-time).
