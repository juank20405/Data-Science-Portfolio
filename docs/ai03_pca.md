# AI-03 · PCA: how few numbers does an image need?

**Artificial Intelligence** · PCA, Dimensionality reduction, Model selection, Anomaly detection

**Question.** An image of a digit is 64 numbers. How many of them carry information, and what can you do once you know?

- Executed notebook, with every output: [notebooks/ai03_pca.ipynb](../notebooks/ai03_pca.ipynb)
- Source (jupytext percent format): [notebooks/ai03_pca.py](../notebooks/ai03_pca.py)
- Project page: [https://juancarlosmorales.netlify.app/projects/ai03-pca-image-compression/](https://juancarlosmorales.netlify.app/projects/ai03-pca-image-compression/)

> **64 → 16** — numbers per image, with digit recognition unchanged at 98.2%. Cleaning a noisy image wants 10, spotting a damaged one 5: there is no single right number, and the 95% rule finds none of them

## Summary

The 1,797 handwritten digits that ship with scikit-learn, 8 by 8 pixels each. PCA is written with a singular value decomposition and tested against the library, and so is the likelihood of probabilistic PCA.

The question of how many components to keep is put to four general-purpose criteria, which answer 29, 55, 55 and 9, and then to three jobs with their own held-out scores, which answer 16, 10 to 32, and 5. One of the detectors turns out to be unable to work at any number of components, for a reason that is clear once it is seen.

## Key figures

| Measure | Value |
|---|---|
| Numbers per image needed to recognise the digit | 64 → 16 |
| Digits recognised from those scores (held out) | 98.2% |
| Components four general criteria choose | 29 · 55 · 55 · 9 |
| Blended digits: AUC by reconstruction error → by neighbours | 0.42 → 0.88 |

## Decisions this analysis supports

1. **Choose the number of components by the job, with a held-out score for that job.** Recognising a digit needs 16 scores, cleaning a noisy image 10 to 32 depending on the noise, and spotting a block of ink 5. The four general-purpose criteria say 29, 55, 55 and 9.
2. **Store 16 numbers per image for recognition, not 64.** Nearest neighbours on 16 scores are right on 98.4% of digits in cross-validation and 98.2% on held-out images; on all 64 pixels they are right on 98.3% and 98.2%.
3. **Use fewer components the noisier the input.** At noise of 6 ink levels, 10 components leave an error of 10.6 where the noise put in 36; the 29 components of the 95% rule leave 17.0.
4. **For damage detection, keep the model too small to rebuild the damage.** A block of ink has an AUC of 0.94 with 5 components, 0.91 with 29 and 0.79 with 56.
5. **Test a detector on the damage it is meant to find.** Two digits averaged are easier to rebuild than a real digit, so reconstruction error ranks them as the most normal images of all (AUC 0.05 with one component, never above 0.42). Asking whether the ten nearest training images agree finds them with an AUC of 0.88.
6. **Do not use the 95% rule or held-out reconstruction to pick a number.** The variance rule returns 13, 21, 29, 41 for 80%, 90%, 95% and 99%. Held-out reconstruction and, here, the likelihood of probabilistic PCA both improve all the way to the largest number tried.

## Chapters

1. Images
2. PCA by hand
3. General answers
4. Three jobs
5. Tests
6. Limitations

## Methods

- PCA by singular value decomposition
- Probabilistic PCA likelihood
- Parallel analysis
- Cross-validated model selection (one standard error rule)
- Denoising by projection
- Reconstruction-error anomaly detection
- Nearest-neighbour disagreement score
- Tests against scikit-learn

## Stack

Python, NumPy, scikit-learn, pandas, matplotlib, pytest

## Data

Public data: the handwritten digits dataset distributed with scikit-learn. The damaged and noisy images are made by the code in section 4. Nothing comes from an employer or a client.

## Run it

```
pip install -r requirements.txt
cd notebooks
jupytext --to ipynb ai03_pca.py --execute
```

The notebook ends by running its own tests. The seed is fixed, so the figures are the same on every run.
