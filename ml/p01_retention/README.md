# ML-01 · Subscriber retention: who to contact with a fixed budget

A streaming service loses about 15% of its subscribers every quarter. The retention desk can contact one customer in
ten. The project decides which ones, shows what the choice is worth in dollars, and doubles as a tour of
classification: 21 models, the statistical tests that tell a real difference from noise, and the metrics that turn a
score into a decision. Every step states why it is done, what a good and a bad result look like, what came out, and
the same thing in plain words.

All data is simulated by the code in this folder. Nothing comes from an employer or a client.

## What is in the project

```
README.md                         this file
notebooks/ml01_retention.py       the notebook as plain Python (jupytext "percent" format): the single source
notebooks/ml01_retention.ipynb    the same notebook, executed, with every output
notebooks/nbstyle.py              chart style (optional; the notebook runs without it)
ml/p01_retention/
    data_gen/simulate.py          the simulator: 50,000 customers, fixed seed, known true effects, planted flaws
    src/features.py               feature engineering and the preprocessing Pipeline (fitted on training data only)
    src/models.py                 the 21 models that are compared
    src/policy.py                 from a score to dollars: who to contact and what it earns
    topics.py                     the 124 topics this project must demonstrate, and what each means here
    requirements.txt              exact library versions
ml/mlkit/                         small shared kit used by every project of the track
    stats.py                      tests that report assumptions, statistic, p-value and effect size together
    compare.py                    tests for comparing models (McNemar, DeLong, 5x2cv, corrected resampled t)
    story.py                      the reading cards: why / good / bad / here / in plain words
    viz.py                        a few chart helpers
```

## Run it

```
pip install -r ml/p01_retention/requirements.txt
cd notebooks
jupytext --to ipynb ml01_retention.py --execute
```

It takes about seven minutes on two cores and ends by running its own tests. The seed is fixed
(`SEED = 20261209` in `data_gen/simulate.py`), so the figures are the same on every run with these versions.

## How the notebook is organised

It follows CRISP-DM in 13 chapters: executive summary, business understanding, the data simulator, exploratory
analysis, statistical tests, preparation and feature engineering, modelling, evaluation, interpretability, from model
to dollars, risks and production, the applied glossary, and the decision. A last chapter runs the tests.

Three rules hold throughout:

1. **The truth is known.** The simulator records each customer's true probability of leaving and which inputs matter,
   so every method is checked against it, including the ones that fail.
2. **No leakage.** The test customers are set aside before anything is looked at, and all preparation lives in a
   Pipeline that is fitted on training data only. One leaked column is planted on purpose and caught.
3. **No number is typed by hand.** The sentences that report results are built from the computed values, and a test
   fails the build if the summary at the top stops matching them.
