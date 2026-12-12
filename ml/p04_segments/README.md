# ML-04 · Customer segments and market basket: who the members are, and what to promote together

The project answers two questions without labels and doubles as a tour of unsupervised learning: ten ways of grouping
members, four ways of flattening 23 columns, the tests that compare three or more groups, and two algorithms that find
what is bought together. Every step states why it is done, what a good and a bad result look like, what came out, and
the same thing in plain words.

All data is simulated by the code in this folder. Nothing comes from an employer or a client.

## What is in the project

```
notebooks/ml04_segments_basket.py  the notebook as plain Python (jupytext "percent" format): the single source
ml/p04_segments/
    data_gen/simulate.py           the simulator: a warehouse club with 30,000 members and about a million till lines,
                                   five planted kinds of member, eleven planted product pairs, three false friends,
                                   a survey, the response of each kind of member to five offers, and the flaws of a till file
    src/features.py                cleaning the till file, one row per member from the window only, the RFM grid, baskets
    src/value.py                   KPIs and lifetime value per segment, the value of a plan of offers, a trial with a
                                   control group, and what a suggestion at the checkout is worth
    topics.py                      the 61 topics this project must demonstrate, and what each means here
    requirements.txt               exact library versions
ml/mlkit/                          shared kit; this project adds
    groups.py                      ANOVA, Welch's ANOVA, Kruskal-Wallis, MANOVA with Box's M and Henze-Zirkler, and the
                                   post hoc tests of Tukey, Scheffé, Games-Howell and Dunn
    cluster.py                     k-means with its history, k-medoids (PAM), k-prototypes, EM for a Gaussian mixture,
                                   matching found groups to known ones, the elbow of a curve
    basket.py                      Apriori, FP-Growth and the rules with their support, confidence and lift
```

## What the simulator plants on purpose

- **Five kinds of member** (family stock-up, small business, deal seeker, premium food and wine, occasional). Each
  member's habits are scattered around those of their kind, and most members have only a handful of receipts.
- **Eleven product pairs bought together for a reason**, two of them by one kind of member only, and **three false
  friends**: two best sellers, two substitutes, two products of the same season.
- **How each kind of member responds to five offers.** The right offer earns margin; the wrong one earns little or loses some.
- **The flaws of a real till file**: double scans, returns, missing prices, three guest cards kept at the till, a dozen
  resellers who buy by the pallet, member attributes with missing values that depend on the answer.

The analysis never reads the planted truth. It is used only to score.

## Run it

```
pip install -r ml/p04_segments/requirements.txt
cd notebooks && jupytext --to ipynb ml04_segments_basket.py --execute
```

The notebook runs top to bottom in about two minutes on two cores and ends with its own tests: the simulator is
reproducible, the member columns use only the window, the hand-written tests match SciPy and statsmodels, Apriori and
FP-Growth return the same sets, every planted rule is found, every topic is demonstrated, and the figures of the
summary are the ones the code produced.

## What came out

- Plain k-means on 23 behaviour columns recovers the five kinds (adjusted Rand index 0.62; a model that is told the
  truth reaches 0.69; today's RFM grid, 0.08). k-prototypes ties and is dropped; every other method is behind.
- Sending each segment its own offer adds $197,636 of gross margin a quarter net of costs, against $87,925 for the grid.
  Three internal indices preferred two segments; the money peaks at five.
- The design of the trial that picks the offers matters more than the clustering method: 18 outlier accounts, found by
  DBSCAN, have to be kept out of it.
- All eleven planted pairs are found. The most frequent pair has a lift of 1.00, and 44 pairs of office supplies look
  related only because the same kind of member buys them.
