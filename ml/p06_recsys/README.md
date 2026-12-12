# ML-06 · Recommender and product experiments: what to put on the home page, and how to prove it converts

The project has two halves. The first builds recommenders: neighbours (item-item and user-user), matrix factorisation
(SVD and implicit ALS), content, a hybrid and a learning-to-rank model (LambdaMART), each scored on the same accounts
with eight ranking measures. The second is about proof: a shadow deployment, an A/A test, an experiment with a control
and three variants that carries a planted logging fault, and bandits as the alternative to a fixed split. Every step
states why it is done, what a good and a bad result look like, what came out, and the same thing in plain words.

All data is simulated by the code in this folder. Nothing comes from an employer or a client.

## What is in the project

```
notebooks/ml06_recsys_experiments.py  the notebook as plain Python (jupytext "percent" format): the single source
ml/p06_recsys/
    data_gen/simulate.py           the simulator: 100,000 accounts, 5,000 titles, 196 days of logs (titles started
                                   and finished, visits, subscriptions), the hidden table of how much every account
                                   would like every title, and an engine that plays out any home page for the live
                                   weeks: one logged experiment, replays of it, and the true effect of every page
    src/recommend.py               the recommenders behind one interface, "score every title for these accounts":
                                   popularity, item-item and user-user neighbours, SVD, ALS written out (numba),
                                   content vectors, and a hybrid whose weights depend on how much history there is
    src/ranker.py                  two-stage learning to rank: candidates from the simpler models, features dated
                                   before the outcomes, LambdaMART (LightGBM) with early stopping on held-out accounts
    src/product.py                 DAU, MAU, stickiness, time to first value, activation, MRR
    topics.py                      the 56 topics this project must demonstrate, and what each means here
    requirements.txt               exact library versions
ml/mlkit/                          shared kit; this project adds
    ranking.py                     Precision@K, Recall@K, hit rate, reciprocal rank, average precision, NDCG, catalogue
                                   coverage, diversity and concentration, one value per account so models can be paired
    experiment.py                  a hash split, power, minimum detectable effect and sample size, chi-square goodness
                                   of fit, the two-proportion z-test, a ratio test over accounts (delta method),
                                   Dunnett's test, and Bonferroni, Holm and Benjamini-Hochberg adjustments
    bandit.py                      epsilon-greedy, UCB1 and Thompson sampling against an equal split, with delayed rewards
```

## What the simulator plants on purpose

- **A hidden truth.** Every account has a taste for every title. Clicks depend on taste, on how famous the title is and
  on its position in the row; finishing depends on taste and on how well the title is made; subscribing depends on the
  titles finished. The logs show only what accounts found.
- **A home row that feeds itself.** For seven months every account saw the same ten popular titles, so 15% of all
  started titles come from the row and only 30% of those are finished, against 86% of what accounts find by search.
- **Accounts and titles with no history**: 14,224 accounts that have started nothing, and more that sign up during the
  experiment.
- **Three variants with known true lifts in conversion** (+0.48, +1.03 and +0.89 points) that all roughly double the
  clicks on the row.
- **A logging fault.** On the day a newsletter brings back many dormant accounts, one variant only logs the visitors who
  used the row. The arm ends up 1,368 accounts short, and its lift is inflated.
- **Measures that no home row can move** (support tickets, e-mail unsubscribes, app ratings), so that false alarms can be
  counted.

The analysis never reads the planted truth. It is used only to score.

## Run it

```
pip install -r ml/p06_recsys/requirements.txt
cd notebooks && jupytext --to ipynb ml06_recsys_experiments.py --execute
```

The notebook runs top to bottom in under three minutes on two cores and ends with its own tests: the simulator is
reproducible, nothing from later weeks reaches a model, no row repeats a title or shows one already started, the ranking
measures match a hand calculation, the tests agree with statsmodels and SciPy, the planted fault is the one that was
found and the repair restores the split, the replays are centred on the true lifts, every topic is demonstrated, and
the figures of the summary are the ones the code produced.

## What came out

- In a four-week experiment the hybrid recommender took conversion to paid from 4.75% to 5.89%: +1.14 points (95%
  interval +0.56 to +1.71, significant after correcting for three variants). That is about 559 more subscribers a
  month and about $74,000 of extra monthly recurring revenue after a year ($36,000 to $111,000).
- The offline winner did not win. LambdaMART had the best NDCG on held-out weeks (0.299 against 0.282 for the hybrid and
  0.032 for today's row); its measured lift was +0.99 points, not distinguishable from the hybrid's. The simpler model
  ships, by a rule written before the experiment.
- Clicks did not separate the variants: all three took the use of the row from 13% of visits to 25-27%. The share of
  row titles that get finished did: 28% today, 59%, 79% and 86% with the three variants.
- A check on the size of the arms found the logging fault before any result was read. As logged, the weakest variant
  showed +0.51 points (p 0.054); after the repair, +0.35 (p 0.218).
- The experiment could only detect lifts of about 0.94 points. Replayed 300 times, it detects the weakest variant's
  true lift (+0.48) in about a third of the replays, and when it does it overstates it by half.
- Content-based recommendation alone was worse than showing popular titles; as the hybrid's ingredient for accounts
  without history it took their NDCG from 0 to 0.15.
- Thompson sampling would have given up 77 subscribers where the equal split gives up 233, if subscriptions were known
  at once. With the answer arriving two weeks' worth of visitors later, more than half of that advantage is gone.
