# AI-02 · Reading digits, taught with handwriting nobody wrote

**Artificial Intelligence** · Synthetic data, Sim-to-real gap, Error analysis, Active learning

**Question.** A network is trained only on digits drawn by a program. Can it read real handwriting, how do you find what the synthetic data is missing, and what is the cheapest way to close the gap?

- Executed notebook, with every output: [notebooks/ai02_digits.ipynb](../notebooks/ai02_digits.ipynb)
- Source (jupytext percent format): [notebooks/ai02_digits.py](../notebooks/ai02_digits.py)
- Project page: [https://juancarlosmorales.netlify.app/projects/ai02-digit-recognition-synthetic/](https://juancarlosmorales.netlify.app/projects/ai02-digit-recognition-synthetic/)

> **100% vs 63%** — what a network scored on the program's own handwriting, and on real handwriting, before anyone looked at its mistakes

## Summary

A stroke-based generator draws digits with six levels of variation; a small network trained on each level is scored on 900 real scanned digits it has never seen. Accuracy on fresh synthetic data is 99% or more at every level and says nothing: real accuracy goes from 63% to 81%. Geometric distortion and pen width add nothing measurable; new ways of writing a digit add the rest. A label-free gap measure, how well a classifier separates synthetic from real, turns out to be saturated (1.000 to 0.987) and blind to the change that mattered most. That negative result is reported.

An audit of 300 labelled real images shows which digits fail and why, and the four shapes it suggests fix 108 test images while breaking 28 (exact McNemar p = 3e-12). A label-budget experiment then prices the alternative: with 20 real labels synthetic data is worth 25 points, with 200 it is worth nothing, and uncertainty sampling beats random labelling throughout.

## Key figures

| Measure | Value |
|---|---|
| Accuracy on real digits: first generator → last | 63% → 81% |
| Accuracy on fresh synthetic digits, every level | 99% or more |
| With 20 real labels: real only → synthetic + labels | 61% → 86% |
| Real labels that 3,000 synthetic images are worth | about 47 |

## Decisions this analysis supports

1. **Never judge synthetic data on synthetic data.** On fresh synthetic digits every version of the generator scores 99% or more. On real digits the first scores 63% and the last 81%. Real examples have to be held out from day one, even a few hundred.
2. **Invest in variety, not volume.** Twenty-four times more images from a generator that knows one way to write each digit changed real accuracy from 71% to 68%. Four new stroke definitions, found by auditing 300 real mistakes, added 8 points.
3. **Use synthetic data for the cold start, then buy labels.** With 20 real labels, adding the synthetic data lifts accuracy from 61% to 86%. By about 100 labels the advantage is gone: 3,000 synthetic images are worth roughly 47 real ones.
4. **Spend the label budget on the images the network is least sure about.** It beats random choice at every budget, by up to 3 points, because 60% of those images were being misread against 19% of the pool.

## Chapters

1. Generator
2. Ladder
3. Gap without labels
4. Volume vs variety
5. Audit
6. Label budget
7. Tests
8. Limitations

## Methods

- Procedural data generation
- Domain randomisation
- Sim-to-real evaluation
- Domain classifier (proxy A-distance)
- Volume versus variety experiment
- Error audit
- McNemar's test
- Bootstrap intervals
- Uncertainty sampling
- Label-efficiency curves

## Stack

Python, NumPy, scikit-learn, SciPy, pandas, matplotlib, pytest

## Data

The training data is simulated by the stroke-based generator in synthdigits.py. The real digits used for testing are the public UCI optical-recognition set shipped with scikit-learn. Nothing comes from an employer or a client.

## Run it

```
pip install -r requirements.txt
cd notebooks
jupytext --to ipynb ai02_digits.py --execute
```

The notebook ends by running its own tests. The seed is fixed, so the figures are the same on every run.
