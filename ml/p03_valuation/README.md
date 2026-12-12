# ML-03 · Property valuation: which homes are underpriced, and what they return

A fund buys homes to rent them out for five years and sell them. Two thousand are for sale and it can buy a hundred.
The project values every listing, ranks them by expected net present value, shows what the choice is worth in
dollars, and doubles as a tour of regression: 16 models, the tests that check what a regression assumes, and the
metrics of the trade. Every step states why it is done, what a good and a bad result look like, what came out, and
the same thing in plain words.

All data is simulated by the code in this folder. Nothing comes from an employer or a client.

## What is in the project

```
README.md                                this file
notebooks/ml03_property_valuation.py     the notebook as plain Python (jupytext "percent" format): the single source
notebooks/ml03_property_valuation.ipynb  the same notebook, executed, with every output
notebooks/nbstyle.py                     chart style (optional; the notebook runs without it)
ml/p03_valuation/
    data_gen/simulate.py                 the simulator: 20,000 sales, 2,000 listings, fixed seed, known true values
    src/features.py                      feature engineering and the preprocessing Pipeline (fitted on training data only)
    src/models.py                        the 16 models that are compared, and the appraiser's rule they must beat
    src/finance.py                       from a valuation to money: cash flow, cap rate, NPV, IRR, payback, margin
    src/gd.py                            gradient descent written from scratch: batch, mini-batch and SGD
    topics.py                            the 82 topics this project must demonstrate, and what each means here
    requirements.txt                     exact library versions
ml/mlkit/                                small shared kit used by every project of the track
    stats.py                             tests that report assumptions, statistic, p-value and effect size together
    distribution.py                      normality (five tests), equal variances (four tests), one-sample z and t
    outliers.py                          Grubbs, Dixon's Q and Rosner's generalised ESD
    diagnostics.py                       what a regression assumes: Breusch-Pagan, White, Durbin-Watson, Breusch-Godfrey,
                                         RESET, Chow, partial F, likelihood ratio, VIF
    compare.py                           tests for comparing models (corrected resampled t and others)
    story.py                             the reading cards: why / good / bad / here / in plain words
    viz.py                               a few chart helpers
```

## Run it

```
pip install -r ml/p03_valuation/requirements.txt
cd notebooks
jupytext --to ipynb ml03_property_valuation.py --execute
```

It takes several minutes on two cores and ends by running its own tests. The seed is fixed
(`SEED = 20261210` in `data_gen/simulate.py`), so the figures are the same on every run with these versions.

## How the notebook is organised

It follows CRISP-DM in 13 chapters: executive summary, business understanding, the data simulator, exploratory
analysis, statistical tests, preparation and feature engineering, modelling, evaluation, interpretability, from
valuation to dollars, risks and production, the applied glossary, and the decision. A last chapter runs the tests.

Three rules hold throughout:

1. **The truth is known.** The simulator records the fair value of every home, the weights that produce it, the
   month the market turns and which records carry a typing error, so every method is checked against it, including
   the ones that fail.
2. **No leakage.** The test sales are set aside before anything is looked at, and all preparation (including the
   neighbourhood's price level, encoded out of fold) lives in a Pipeline that is fitted on training data only.
3. **No number is typed by hand.** The sentences that report results are built from the computed values, and a test
   fails the build if the summary at the top stops matching them.

## What the simulator plants on purpose

Prices that depend on size with diminishing returns, an age effect shaped like a U, amenities that the columns do not
name (a waterfront, a park, a transit hub), two interactions, negotiation noise that grows with the size of the home,
correlated inputs, a market that rises for 24 months and then falls, missing values of three kinds, luxury homes that
look like outliers and are not, and 0.6% of records with a typing error that are.
