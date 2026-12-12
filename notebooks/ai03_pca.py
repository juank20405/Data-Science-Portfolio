# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # PCA: how few numbers does an image need?
#
# **Question.** An image of a digit is 64 numbers. How many of them carry information, and what can you do once
# you know?
#
# **Why the obvious analysis fails.**
#
# - **"Keep 95% of the variance."** The 95 is a habit. Nothing in the data or in the task produces it, and a
#   different habit (90, 99) gives a different answer by a factor of two.
# - **"Pick the number of components that rebuilds unseen images best."** More components always rebuild better,
#   on unseen images too. The curve has no minimum to find.
# - **"There is a right number."** There is one per job. Recognising a digit, cleaning a noisy image and spotting
#   a damaged one each want a different number, and the last two want fewer than the eye would guess.
#
# **Approach.**
#
# 1. Take the 1,797 handwritten digits that ship with scikit-learn (8 by 8 pixels, a public dataset).
# 2. Write PCA with a singular value decomposition and test it against the library.
# 3. Ask how many components four general-purpose criteria choose: a variance threshold, held-out
#    reconstruction, the held-out likelihood of probabilistic PCA, and parallel analysis.
# 4. Ask the same of three jobs, each with its own held-out score: classification, denoising, and detecting
#    damaged images.
#
# The data is a public benchmark. Nothing here comes from an employer or a client.

# %% tags=["setup"]
import json
import platform
import time
import warnings
from importlib.metadata import version
from pathlib import Path

import ipytest
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier

try:  # house chart style; the notebook runs without it
    import nbstyle

    nbstyle.use()
except ImportError:
    pass

warnings.filterwarnings("ignore")
ipytest.autoconfig()
pd.set_option("display.float_format", "{:,.3f}".format, "display.width", 190)
INK = plt.rcParams["text.color"]
T0 = time.time()

# %% [markdown]
# ## 1 · The images
#
# Each image is an 8 by 8 grid of ink levels from 0 to 16. A quarter of the images are held out and never used to
# fit anything.

# %%
digits = load_digits()
X_train, X_test, y_train, y_test = train_test_split(
    digits.data, digits.target, test_size=450, stratify=digits.target, random_state=3
)
print(f"{len(digits.data):,} images of {digits.data.shape[1]} pixels: {len(X_train):,} to fit, {len(X_test)} held out")
print(
    f"pixels that are blank in every training image: {(X_train.std(axis=0) == 0).sum()}; ink ranges from {X_train.min():.0f} to {X_train.max():.0f}"
)
fig, ax = plt.subplots(1, 10, figsize=(11, 1.4))
for d, a in enumerate(ax):
    a.imshow(X_train[y_train == d][0].reshape(8, 8), cmap="Greys")
    a.set(xticks=[], yticks=[])
plt.show()

# %% [markdown]
# ## 2 · PCA by hand
#
# Centre the images, $X_c = X - \bar x$, and decompose: $X_c = U S V^\top$. The rows of $V^\top$ are the
# components, ordered by how much of the variation between images each one carries, $\lambda_i = s_i^2/(n-1)$.
# An image is summarised by its first $k$ scores $z = V_k^\top (x - \bar x)$ and rebuilt as
# $\hat x = \bar x + V_k z$. What it loses is exactly the variance of the components left out.


# %%
def pca_fit(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean image, components (one per row) and the variance each carries."""
    mean = X.mean(axis=0)
    _, s, Vt = np.linalg.svd(X - mean, full_matrices=False)
    return mean, Vt, s**2 / (len(X) - 1)


def scores(X: np.ndarray, k: int) -> np.ndarray:
    """The first k scores of each image."""
    return (X - MEAN) @ VT[:k].T


def rebuild(X: np.ndarray, k: int) -> np.ndarray:
    """Each image rebuilt from its first k scores."""
    return MEAN + scores(X, k) @ VT[:k]


MEAN, VT, VAR = pca_fit(X_train)
CUM = VAR.cumsum() / VAR.sum()
threshold_k = {f"{t:.0%} of the variance": int(np.argmax(CUM >= t) + 1) for t in (0.80, 0.90, 0.95, 0.99)}
print(threshold_k)
print(
    f"the first two components carry {CUM[1]:.0%}, the first ten {CUM[9]:.0%}; components with any variance at all: {(VAR > 1e-9).sum()}"
)

fig, ax = plt.subplots(2, 8, figsize=(11, 3))
for i in range(8):
    ax[0, i].imshow(VT[i].reshape(8, 8), cmap="RdBu", vmin=-0.4, vmax=0.4)
    ax[0, i].set(xticks=[], yticks=[], title=f"{i + 1}: {VAR[i] / VAR.sum():.0%}")
for i, k in enumerate((1, 2, 4, 8, 12, 16, 32, 64)):
    ax[1, i].imshow(rebuild(X_test[:1], k).reshape(8, 8), cmap="Greys", vmin=0, vmax=16)
    ax[1, i].set(xticks=[], yticks=[], xlabel=f"k = {k}")
fig.suptitle(
    "Top: the first eight components and their share of the variance. Bottom: one held-out digit rebuilt from k scores.",
    fontsize=9,
)
plt.show()

# %% [markdown]
# > **Insight.** Three of the 64 pixels are blank in every image, so at most 61 numbers carry anything. The first
# > two components carry 28% of the variation between images and the first ten 74%.
#
# > **Insight.** The variance rule gives 13, 21, 29 or 41 components for 80%, 90%, 95% or 99%. The answer is
# > whichever threshold was typed in.

# %% [markdown]
# ## 3 · Four general-purpose answers
#
# **A variance threshold** was computed above. **Held-out reconstruction** is the error of rebuilding images the
# fit never saw. **Probabilistic PCA** (Tipping and Bishop, 1999) turns PCA into a density: $k$ directions with
# their own variances and one shared variance $\sigma^2$ for everything else, the mean of the discarded
# $\lambda_i$. The log-likelihood of an image is
#
# $$\log p(x) = -\tfrac12\Big[d \log 2\pi + \sum_{i \le k} \log \lambda_i + (d-k)\log \sigma^2 +
# \sum_{i \le k} \frac{z_i^2}{\lambda_i} + \frac{\lVert x - \bar x\rVert^2 - \sum_{i\le k} z_i^2}{\sigma^2}\Big]$$
#
# and, unlike reconstruction error, it can get worse on unseen images when $k$ is too large. **Parallel
# analysis** (Horn, 1965) shuffles each pixel across images, which keeps every pixel's distribution and destroys
# the relations between pixels, and keeps the components whose variance beats what shuffled data produces.


# %%
def ppca_loglik(X: np.ndarray, k: int) -> np.ndarray:
    """Log-likelihood of each image under probabilistic PCA with k components."""
    d, z, sigma2 = X.shape[1], scores(X, k), VAR[k:].mean()
    inside, total = (z**2 / VAR[:k]).sum(axis=1), ((X - MEAN) ** 2).sum(axis=1)
    return -0.5 * (
        d * np.log(2 * np.pi)
        + np.log(VAR[:k]).sum()
        + (d - k) * np.log(sigma2)
        + inside
        + (total - (z**2).sum(axis=1)) / sigma2
    )


def parallel_analysis(X: np.ndarray, shuffles: int = 100, seed: int = 0) -> np.ndarray:
    """95th percentile of each component's variance when the pixels are shuffled independently."""
    rng = np.random.default_rng(seed)
    out = np.empty((shuffles, X.shape[1]))
    for s in range(shuffles):
        out[s] = pca_fit(np.column_stack([rng.permutation(col) for col in X.T]))[2]
    return np.percentile(out, 95, axis=0)


KS = np.arange(1, 56)
held_out_error = np.array([((X_test - rebuild(X_test, k)) ** 2).mean() for k in KS])
held_out_loglik = np.array([ppca_loglik(X_test, k).mean() for k in KS])
train_loglik = np.array([ppca_loglik(X_train, k).mean() for k in KS])
shuffled = parallel_analysis(X_train)
general = pd.Series(
    {
        "95% of the variance": threshold_k["95% of the variance"],
        "held-out reconstruction error (best of 1 to 55)": int(KS[held_out_error.argmin()]),
        "held-out likelihood, probabilistic PCA": int(KS[held_out_loglik.argmax()]),
        "parallel analysis": int(np.argmax(VAR < shuffled)),
    },
    name="components",
)
display(general.to_frame())
print(f"held-out reconstruction error falls at every step: {bool((np.diff(held_out_error) < 0).all())}")
print(
    f"likelihood on the training images peaks at k = {KS[train_loglik.argmax()]}; on held-out images at k = {KS[held_out_loglik.argmax()]}, and is within 0.5 of the best from k = {KS[np.argmax(held_out_loglik >= held_out_loglik.max() - 0.5)]}"
)

fig, ax = plt.subplots(1, 3, figsize=(12, 3.5))
ax[0].plot(KS, held_out_error, color="C0", lw=2)
ax[0].set(title="Held-out reconstruction error", xlabel="Components kept", ylabel="Mean squared error per pixel")
ax[1].plot(KS, train_loglik, color=INK, lw=1, ls="--", label="Training images")
ax[1].plot(KS, held_out_loglik, color="C0", lw=2, label="Held-out images")
ax[1].set(
    title="Likelihood under probabilistic PCA",
    xlabel="Components kept",
    ylabel="Log-likelihood per image",
    ylim=(held_out_loglik.max() - 40, held_out_loglik.max() + 8),
)
ax[1].legend(frameon=False)
ax[2].semilogy(np.arange(1, 41), VAR[:40], color="C0", lw=2, label="The digits")
ax[2].semilogy(np.arange(1, 41), shuffled[:40], color="C1", lw=1.5, ls="--", label="Pixels shuffled (95th percentile)")
ax[2].set(title="Variance of each component", xlabel="Component", ylabel="Variance")
ax[2].legend(frameon=False)
plt.tight_layout()
plt.show()

# %% [markdown]
# > **Insight.** Held-out reconstruction error falls at each of the 54 steps, as it must. Its "best" number is
# > always the largest one tried.
#
# > **Insight (an expectation that failed).** The held-out likelihood of probabilistic PCA was expected to peak at
# > a moderate number and fall after it. It rises all the way to 55, on the held-out images as on the training
# > ones. With 1,347 images of 64 pixels there is enough data for every component to generalise, so this criterion
# > also says "all of them".
#
# > **Insight.** Parallel analysis asks something else: how many components carry more than shuffled pixels would.
# > It says 9. Four general-purpose criteria, then, give 29, 55, 55 and 9.

# %% [markdown]
# ## 4 · Three jobs, three answers
#
# - **Recognising the digit.** A nearest-neighbour classifier (three neighbours) on the first $k$ scores, with
#   five-fold cross-validation on the training images. The choice is the smallest $k$ within one standard error
#   of the best.
# - **Cleaning a noisy image.** Gaussian noise is added to held-out images, each is rebuilt from $k$ scores, and
#   the result is compared with the clean original. Rebuilding removes the noise that lies outside the first $k$
#   components and keeps the noise inside them.
# - **Spotting a damaged image.** Held-out images are damaged in three ways: a 3 by 3 block of solid ink, two
#   different digits averaged, and the pixels of an image shuffled. The score is the reconstruction error from $k$
#   components, and the measure is the AUC against undamaged held-out images.

# %%
JOB_KS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 20, 24, 29, 32, 40, 48, 56, 64]
folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(X_train, y_train))


def cv_accuracy(k: int) -> tuple[float, float]:
    """Mean and standard error of five-fold accuracy of 3-nearest-neighbours on k scores (PCA refitted in each fold)."""
    acc = []
    for fit, hold in folds:
        mean, Vt, _ = pca_fit(X_train[fit])
        Z_fit, Z_hold = (X_train[fit] - mean) @ Vt[:k].T, (X_train[hold] - mean) @ Vt[:k].T
        acc.append(KNeighborsClassifier(3).fit(Z_fit, y_train[fit]).score(Z_hold, y_train[hold]))
    return float(np.mean(acc)), float(np.std(acc, ddof=1) / np.sqrt(len(acc)))


accuracy = pd.DataFrame([cv_accuracy(k) for k in JOB_KS], index=JOB_KS, columns=["accuracy", "se"])
best = accuracy.accuracy.idxmax()
K_CLASSIFY = int(accuracy.index[accuracy.accuracy >= accuracy.accuracy[best] - accuracy.se[best]][0])
test_accuracy = {
    k: KNeighborsClassifier(3).fit(scores(X_train, k), y_train).score(scores(X_test, k), y_test)
    for k in (2, K_CLASSIFY, 29, 64)
}

rng = np.random.default_rng(4)
NOISE = (2.0, 4.0, 6.0)
noisy = {s: X_test + rng.normal(0, s, X_test.shape) for s in NOISE}
denoise = pd.DataFrame({s: [((rebuild(noisy[s], k) - X_test) ** 2).mean() for k in JOB_KS] for s in NOISE}, index=JOB_KS)


def damage(X: np.ndarray, y: np.ndarray, kind: str, rng) -> np.ndarray:
    """Held-out images, damaged."""
    out = X.copy()
    if kind == "a block of ink":
        for img in out:
            r, c = rng.integers(0, 6, 2)
            img.reshape(8, 8)[r : r + 3, c : c + 3] = 16
    elif kind == "two digits averaged":
        partner = np.array([rng.choice(np.flatnonzero(y != label)) for label in y])
        out = (X + X[partner]) / 2
    elif kind == "pixels shuffled":
        out = np.array([rng.permutation(img) for img in X])
    return out


KINDS = ["a block of ink", "two digits averaged", "pixels shuffled"]
damaged = {kind: damage(X_test, y_test, kind, np.random.default_rng(5)) for kind in KINDS}
error = lambda X, k: ((X - rebuild(X, k)) ** 2).sum(axis=1)
anomaly = pd.DataFrame(
    {
        kind: [
            roc_auc_score(np.r_[np.zeros(len(X_test)), np.ones(len(X_test))], np.r_[error(X_test, k), error(bad, k)])
            for k in JOB_KS[:-1]
        ]
        for kind, bad in damaged.items()
    },
    index=JOB_KS[:-1],
)
jobs = pd.DataFrame(
    {
        "components": {
            "recognising the digit": K_CLASSIFY,
            **{f"cleaning noise of {s:.0f} ink levels": int(denoise[s].idxmin()) for s in NOISE},
            **{f"spotting {kind}": int(anomaly[kind].idxmax()) for kind in KINDS},
        },
        "score at that number": {
            "recognising the digit": accuracy.accuracy[K_CLASSIFY],
            **{f"cleaning noise of {s:.0f} ink levels": denoise[s].min() for s in NOISE},
            **{f"spotting {kind}": anomaly[kind].max() for kind in KINDS},
        },
        "score with 29 components (95% of the variance)": {
            "recognising the digit": accuracy.accuracy[29],
            **{f"cleaning noise of {s:.0f} ink levels": denoise.loc[29, s] for s in NOISE},
            **{f"spotting {kind}": anomaly.loc[29, kind] for kind in KINDS},
        },
        "score with no PCA": {
            "recognising the digit": accuracy.accuracy[64],
            **{f"cleaning noise of {s:.0f} ink levels": s**2 for s in NOISE},
            **{f"spotting {kind}": np.nan for kind in KINDS},
        },
    }
)
display(jobs)
print(f"held-out accuracy of 3-nearest-neighbours: {', '.join(f'{k} scores {a:.1%}' for k, a in test_accuracy.items())}")
display(accuracy.loc[[2, 4, 8, 12, 16, 20, 29, 64]].T)
display(anomaly.loc[[1, 2, 4, 8, 12, 16, 20, 29, 40, 56]].T)

neighbours = KNeighborsClassifier(10).fit(scores(X_train, K_CLASSIFY), y_train)


def disagreement(X: np.ndarray) -> np.ndarray:
    """Share of the ten nearest training images that do not carry the majority label."""
    return 1 - neighbours.predict_proba(scores(X, K_CLASSIFY)).max(axis=1)


second_detector = pd.Series(
    {
        kind: roc_auc_score(
            np.r_[np.zeros(len(X_test)), np.ones(len(X_test))], np.r_[disagreement(X_test), disagreement(bad)]
        )
        for kind, bad in damaged.items()
    },
    name="AUC when the score is disagreement among the ten nearest training images",
)
display(second_detector.to_frame())
blend_error = pd.Series(
    {
        "held-out digits": np.median(error(X_test, 16)),
        "two digits averaged": np.median(error(damaged["two digits averaged"], 16)),
    },
    name="median reconstruction error, 16 components",
)
display(blend_error.to_frame())

fig, ax = plt.subplots(1, 3, figsize=(12, 3.5))
ax[0].errorbar(accuracy.index, accuracy.accuracy, yerr=accuracy.se, color="C0", lw=2, capsize=2)
ax[0].axvline(K_CLASSIFY, color=INK, lw=0.8, ls=":")
ax[0].set(title="Recognising the digit (cross-validated)", xlabel="Components kept", ylabel="Accuracy", ylim=(0.5, 1.0))
for i, s in enumerate(NOISE):
    ax[1].plot(denoise.index, denoise[s] / s**2, color=f"C{i}", lw=2, label=f"Noise of {s:.0f} ink levels")
ax[1].axhline(1, color=INK, lw=0.6, ls=":")
ax[1].set(
    title="Cleaning a noisy image", xlabel="Components kept", ylabel="Error left, as a share of the noise", ylim=(0, 2)
)
ax[1].legend(frameon=False, fontsize=8)
for i, kind in enumerate(KINDS):
    ax[2].plot(anomaly.index, anomaly[kind], color=f"C{i}", lw=2, label=kind.capitalize())
ax[2].set(title="Spotting a damaged image", xlabel="Components kept", ylabel="AUC")
ax[2].legend(frameon=False, fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# > **Insight.** Recognising a digit needs 16 scores: 98.4% in cross-validation, the same as 29 scores and as all
# > 64 pixels (98.3%). On the held-out images 16 scores and 64 pixels both give 98.2%. Two scores give 62%.
#
# > **Insight.** Cleaning wants fewer components the noisier the image: 32 for noise of 2 ink levels, 16 for 4 and
# > 10 for 6. At noise of 6, ten components leave an error of 10.6 where the noise put in 36. The 29 components
# > of the variance rule leave 17.0.
#
# > **Insight.** A block of ink is best spotted with 5 components (AUC 0.94). With 29 the AUC is 0.91 and with 56
# > it is 0.79. A model that rebuilds everything well rebuilds the damage too.
#
# > **Insight (the detector that cannot work).** Two digits averaged are easier to rebuild than a real digit: the
# > median error with 16 components is 86 against 175. Reconstruction error therefore ranks them as the most normal
# > images there are, with an AUC of 0.05 at one component and never above 0.42. A different question finds them:
# > do the ten nearest training images agree on which digit this is? That score has an AUC of 0.88 on the blends,
# > and only 0.69 on the block of ink. Shuffled pixels are caught by reconstruction error at any number of
# > components (AUC 1.00), so they test nothing.
#
# > **Decision.** Choose the number of components by the job, with a held-out score for that job: 16 for
# > recognition, 10 to 32 for cleaning depending on the noise, 5 for damage. Before trusting a detector, damage
# > some images the way they are damaged in practice and check that its score moves the right way.

# %% [markdown]
# ## 5 · Tests


# %%
def test_pca_matches_scikit_learn():
    ref = PCA().fit(X_train)
    assert np.allclose(VAR, ref.explained_variance_) and np.allclose(MEAN, ref.mean_)
    assert np.allclose(np.abs(VT[:20]), np.abs(ref.components_[:20]), atol=1e-8)  # components are defined up to sign
    assert np.allclose(np.abs(scores(X_test, 10)), np.abs(ref.transform(X_test)[:, :10]))


def test_components_are_orthonormal_and_all_of_them_rebuild_exactly():
    assert np.allclose(VT @ VT.T, np.eye(len(VT)), atol=1e-10)
    assert np.allclose(rebuild(X_train, 64), X_train) and not np.allclose(rebuild(X_train, 10), X_train)


def test_lost_variance_is_the_variance_of_the_dropped_components():
    for k in (1, 8, 30):
        assert ((X_train - rebuild(X_train, k)) ** 2).sum() / (len(X_train) - 1) == pytest.approx(VAR[k:].sum())


def test_ppca_likelihood_matches_scikit_learn():
    for k in (2, 10, 30):
        assert ppca_loglik(X_test, k).mean() == pytest.approx(PCA(n_components=k).fit(X_train).score(X_test), rel=1e-9)


def test_parallel_analysis_keeps_nothing_from_noise():
    noise = np.random.default_rng(1).normal(size=(400, 20))
    assert (pca_fit(noise)[2] > parallel_analysis(noise, 60)).sum() <= 2


def test_damage_changes_images_and_keeps_their_ink_range():
    for kind, bad in damaged.items():
        assert bad.shape == X_test.shape and not np.allclose(bad, X_test) and bad.min() >= 0 and bad.max() <= 16
    assert np.allclose(np.sort(damaged["pixels shuffled"], axis=1), np.sort(X_test, axis=1))


def test_claim_four_general_answers():
    assert general.to_dict() == {
        "95% of the variance": 29,
        "held-out reconstruction error (best of 1 to 55)": 55,
        "held-out likelihood, probabilistic PCA": 55,
        "parallel analysis": 9,
    }
    assert (np.diff(held_out_error) < 0).all() and list(threshold_k.values()) == [13, 21, 29, 41]
    assert (
        (X_train.std(axis=0) == 0).sum() == 3
        and CUM[1] == pytest.approx(0.28, abs=0.01)
        and CUM[9] == pytest.approx(0.74, abs=0.01)
    )


def test_claim_recognition_needs_sixteen():
    assert (
        K_CLASSIFY == 16
        and accuracy.accuracy[16] == pytest.approx(0.984, abs=0.001)
        and abs(accuracy.accuracy[16] - accuracy.accuracy[64]) < 0.002
    )
    assert test_accuracy[16] == pytest.approx(test_accuracy[64]) and test_accuracy[2] < 0.65


def test_claim_noisier_images_want_fewer_components():
    assert [int(denoise[s].idxmin()) for s in NOISE] == [32, 16, 10]
    assert denoise.loc[10, 6.0] < 0.3 * 36 and denoise.loc[29, 6.0] > 1.5 * denoise.loc[10, 6.0]


def test_claim_damage_detection():
    block, blend = anomaly["a block of ink"], anomaly["two digits averaged"]
    assert (
        int(block.idxmax()) == 5 and block.max() > 0.94 and block[56] < 0.8 and (anomaly["pixels shuffled"] > 0.999).all()
    )
    assert (
        blend.max() < 0.43 and blend[1] < 0.06 and blend_error["two digits averaged"] < 0.5 * blend_error["held-out digits"]
    )
    assert second_detector["two digits averaged"] > 0.87 and second_detector["a block of ink"] < 0.7


exit_code = ipytest.run("-q", "-rA", "--no-header", "-p", "no:cacheprovider", "--color=no")
assert exit_code == 0, "tests failed"

# %% [markdown]
# ## 6 · Limitations
#
# - **Small, clean, centred images.** On photographs the leading components are lighting and position, and a
#   linear method needs far more of them. The argument about choosing by the job carries over; the numbers do not.
# - **PCA is linear.** An autoencoder can rebuild these digits from fewer numbers. It is also harder to test line
#   by line against a library, and its components cannot be drawn.
# - **The damage was invented here.** Three kinds, chosen to be different. A detector should be tuned on the
#   damage that occurs in practice, which is rarely available in advance.
# - **Nearest neighbours as the classifier.** A model that weighs the scores itself, such as logistic regression,
#   is less sensitive to keeping too many components and may put the knee elsewhere.
# - **One split.** The held-out set has 450 images; a difference of 0.2 points of accuracy is one image.

# %% tags=["export"]
pick = [int(np.flatnonzero(y_test == d)[1]) for d in (0, 1, 2, 3, 4, 5, 7, 8)]
show = np.random.default_rng(9).choice(len(X_train), 700, replace=False)
Z = scores(X_train, 3)
results = {
    "images": int(len(digits.data)),
    "train": int(len(X_train)),
    "test": int(len(X_test)),
    "threshold_k": threshold_k,
    "cum": CUM.tolist(),
    "var_share": (VAR / VAR.sum()).tolist(),
    "general": general.to_dict(),
    "loglik": {
        "k": KS.tolist(),
        "held_out": held_out_loglik.tolist(),
        "train": train_loglik.tolist(),
        "error": held_out_error.tolist(),
    },
    "loglik_peaks": {
        "train": int(KS[train_loglik.argmax()]),
        "held_out": int(KS[held_out_loglik.argmax()]),
        "near": int(KS[np.argmax(held_out_loglik >= held_out_loglik.max() - 0.5)]),
    },
    "shuffled": shuffled[:40].tolist(),
    "var": VAR[:40].tolist(),
    "job_ks": JOB_KS,
    "accuracy": accuracy.round(4).to_dict("list"),
    "k_classify": K_CLASSIFY,
    "test_accuracy": {str(k): float(v) for k, v in test_accuracy.items()},
    "denoise": {str(int(s)): denoise[s].tolist() for s in NOISE},
    "anomaly": {kind: anomaly[kind].tolist() for kind in KINDS},
    "jobs": jobs.reset_index(names="job").to_dict("records"),
    "second_detector": second_detector.to_dict(),
    "blend_error": blend_error.to_dict(),
    "widget": {
        "mean": MEAN.round(3).tolist(),
        "comps": VT[:32].round(4).tolist(),
        "samples": X_test[pick].tolist(),
        "cum": CUM[:32].tolist(),
    },
    "components": VT[:16].reshape(16, 8, 8).round(3).tolist(),
    "map": {
        "pc1": Z[show, 0].round(2).tolist(),
        "pc2": Z[show, 1].round(2).tolist(),
        "pc3": Z[show, 2].round(2).tolist(),
        "digit": [f"Digit {d}" for d in y_train[show]],
    },
}
Path("_out").mkdir(exist_ok=True)
Path("_out/ai03_pca.results.json").write_text(json.dumps(results))
print(
    f"Python {platform.python_version()} | numpy {version('numpy')} | scikit-learn {version('scikit-learn')} | ran in {time.time() - T0:.0f} s"
)
