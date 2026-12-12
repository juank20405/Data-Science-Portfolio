# AI-04 · What 8,000 broadband reviews are really about

**Artificial Intelligence** · NLP, Topic modelling, Weak supervision, Monitoring

**Question.** Nobody can read 8,000 reviews. What are customers talking about, which complaints cost the most stars, and has anything changed recently?

- Executed notebook, with every output: [notebooks/ai04_reviews.ipynb](../notebooks/ai04_reviews.ipynb)
- Source (jupytext percent format): [notebooks/ai04_reviews.py](../notebooks/ai04_reviews.py)
- Project page: [https://juancarlosmorales.netlify.app/projects/ai04-review-mining/](https://juancarlosmorales.netlify.app/projects/ai04-review-mining/)

> **5 → 2** — months to notice that outage complaints in one region had jumped, once the monthly evidence is added up. The rule most teams use fires 197 times a year, and 95% of those are false

## Summary

A simulated corpus of 8,000 reviews of a broadband provider, 14,739 sentences in all, each with a rating, a region and a month. What every sentence is about, and whether it is a complaint, is kept aside to score the pipeline.

The pipeline finds themes without labels and checks them by stability, replaces them with a classifier grown from twenty-one seed words, learns praise and complaint from the star ratings, prices each theme in stars, and watches 84 region-theme series for change. Three steps fail in instructive ways: stable themes that are not the subjects, sentiment that misses 40% of the complaints about price, and a monitoring rule that is 95% false alarms.

## Key figures

| Measure | Value |
|---|---|
| Sentences in the right theme: topic model → seed words | 70% → 100% |
| Complaints about price recognised by star-trained sentiment | 60% |
| Months to notice the outage problem: monthly test → CUSUM | 5 → 2 |
| Right in the first 500 results: keyword → meaning | 261 → 377 |

## Decisions this analysis supports

1. **Rank themes by the stars they cost, not by how often they come up.** Price is mentioned most (41 of every 100 reviews) and is fifth by stars lost. Outages are sixth by mentions and third by stars lost: one complaint costs 1.5 stars against 0.5. Stars lost per 100 reviews: speed 20, support 15, outages 12, billing 10.
2. **Monitor with a running sum, not a monthly threshold.** A rule that flags any series 50% above its base rate fires 197 times in a year, 95% of them false. A limit corrected for 84 series looked at monthly finds the outage problem 5 months late. A CUSUM finds it in 2, with no false alarm.
3. **Use the topic model to read, and seed words to measure.** The most stable number of themes is 7, the number planted, and those themes still miss 3 of the 7 subjects, the costliest among them; 70% of sentences land in the right subject. A classifier grown from twenty-one seed words gets them all.
4. **Do not trust star-trained sentiment on cheap complaints.** Trained on ratings alone, the model reads 93.7% of sentences right (a word list 85.4%) and handles negation. It recognises only 60% of complaints about price, because reviews with a price complaint still average 2.9 stars.
5. **Offer search by meaning for digging, keyword search for the first page.** Among the first 500 results, search by meaning returns 377 reviews of the right kind on average and keyword search 261. For “slow” it finds 147 complaints that never use the word. Where the word is common the two tie.

## Chapters

1. Reviews
2. Themes
3. Sentiment
4. Cost
5. Monitoring
6. Search
7. Tests
8. Limitations

## Methods

- TF-IDF on sentences
- Non-negative matrix factorisation
- Topic stability with Hungarian matching
- Seeded (weakly supervised) classification
- Distant supervision from ratings
- Driver regression with robust errors
- Bonferroni-corrected binomial limits
- Binomial CUSUM calibrated by simulation
- Latent semantic search

## Stack

Python, scikit-learn, statsmodels, SciPy, NumPy, pandas, pytest

## Data

Simulated data. The reviews are generated from phrase pools by the code in section 1; the provider and its regions are fictional. Nothing comes from an employer or a client.

## Run it

```
pip install -r requirements.txt
cd notebooks
jupytext --to ipynb ai04_reviews.py --execute
```

The notebook ends by running its own tests. The seed is fixed, so the figures are the same on every run.
