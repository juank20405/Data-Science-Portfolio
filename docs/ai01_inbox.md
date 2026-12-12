# AI-01 · Smart inbox: routing customer messages

**Artificial Intelligence** · NLP, Text classification, Human in the loop, Label noise

**Question.** Can a model read customer messages and send each to the right team, and know when to ask a person?

- Executed notebook, with every output: [notebooks/ai01_inbox.ipynb](../notebooks/ai01_inbox.ipynb)
- Source (jupytext percent format): [notebooks/ai01_inbox.py](../notebooks/ai01_inbox.py)
- Project page: [https://juancarlosmorales.netlify.app/projects/ai01-smart-inbox/](https://juancarlosmorales.netlify.app/projects/ai01-smart-inbox/)

> **5% → 95%** — of the inbox can be routed automatically at the same accuracy target, before and after re-reading the 5.5% of old messages that the model itself flags as misfiled

## Summary

A simulated support inbox for an online retailer: 9,000 messages in seven intents, with typos, messages about two things, vague messages, and 6% filed under the wrong team, as in any real ticket history. The model is TF-IDF with logistic regression, ported to plain arithmetic and running in this page.

The finding is about labels more than about the model. Against a file that is 6% wrong, a 97% accuracy target can be met on 5% of the inbox. The model itself finds 83% of the misfiled messages; after an audit of those, the same target covers 95%. The last section replays eight weeks in which a new kind of message appears, and shows which monitors notice and which do not.

## Key figures

| Measure | Value |
|---|---|
| Inbox routed automatically at a 97% target: labels as filed → audited | 5% → 95% |
| Automatic routings sent to the right team (test) | 98.5% |
| Misfiled messages the model finds | 83% |
| Recall messages that pass the confidence bar | 95% |

## Decisions this analysis supports

1. **Audit the messages the model flags before choosing a confidence bar.** The model flags 412 of 7,500 historical messages; 95% of them really were misfiled, and they are 83% of all the misfiled ones. Measured on the labels as filed, a 97% target automates 5% of the inbox. Measured on audited labels, the same target automates 95%.
2. **Set the bar where the curve is flat, not at the lowest value that passes.** The lowest bar that reaches 97% on the validation set is 0.27; on the test set it routes 96.7% automatically and 96.8% of that correctly. At 0.30 the last vague messages drop out: 94.9% automated and 98.5% right (97.8% to 99.0%). The errors that remain are messages about two things at once.
3. **Replace the keyword rules.** Against the true intent the model is right on 93.6% of messages and the rules on 82.4%. On messages with two topics it is 86% against 42%.
4. **Do not read the model's confidence as it comes.** Trained on misfiled labels the model is underconfident, and temperature scaling fitted on the same labels made the calibration slightly worse (0.071 to 0.080). After the audit the error is 0.024.
5. **Add a guard for unfamiliar words.** When a product recall brings messages the model has no team for, 95% of them pass the confidence bar and automatic routing goes from 2% wrong to 17%. Sending a message to a person when fewer than 80% of its words are known stops every one of them and costs 0.2 points of automation on ordinary messages.
6. **Monitor unseen words and audit 100 routings a week.** The share routed automatically and the mix of predicted teams do not move when the recall starts (+0.1 and -0.8 standard deviations). The share of unseen words moves 22 and the weekly audit 11.

## Chapters

1. The inbox
2. Rules and model
3. Calibration
4. Audit and bar
5. New messages
6. Tests
7. Limitations

## Methods

- TF-IDF with word pairs
- Multinomial logistic regression
- Browser port tested against scikit-learn
- Expected calibration error
- Temperature scaling
- Confident learning for label errors
- Selective prediction (risk and coverage)
- Wilson interval
- Drift monitors and an out-of-vocabulary guard

## Stack

Python, scikit-learn, NumPy, SciPy, pandas, matplotlib, pytest, JavaScript

## Data

Simulated data. Every message is generated from templates by the code in section 1; the retailer is fictional. Nothing comes from an employer or a client.

## Run it

```
pip install -r requirements.txt
cd notebooks
jupytext --to ipynb ai01_inbox.py --execute
```

The notebook ends by running its own tests. The seed is fixed, so the figures are the same on every run.
