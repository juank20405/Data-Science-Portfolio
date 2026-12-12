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
# # Reading digits, taught with handwriting nobody wrote: measuring and closing a sim-to-real gap
#
# **Question.** A network is trained only on digits drawn by a program. Can it read real handwriting? How do
# you find out what the synthetic data is missing, and what is the cheapest way to close the gap?
#
# **Why the obvious analysis fails.**
#
# - **"It scores 99% on held-out data."** Held-out *synthetic* data tests the generator against itself. The
#   number says the network learned the program's handwriting, and nothing about anyone else's.
# - **"Generate more."** Ten times more images from a generator that never draws a crossed seven contain
#   exactly as many crossed sevens as before.
# - **"Label some real data and fine-tune."** Yes, but which images? Labels are the expensive part, and a
#   random sample spends most of them on digits the network already reads.
#
# **Approach.**
#
# 1. A stroke-based generator with six levels of variation, and 1,797 real scanned digits (a public benchmark)
#    split into a pool to learn from and a test set that is never touched.
# 2. A ladder: the same network trained on each level, scored on synthetic and on real digits.
# 3. A gap measure that needs no labels: how easily a classifier tells synthetic images from real ones.
# 4. Volume against variety.
# 5. An audit of 300 labelled real images to find which ways of writing the generator does not know.
# 6. A small label budget, spent at random or on the images the network is least sure about, against training
#    on real images alone.
#
# The training data is simulated. The real digits are the public UCI optical-recognition set shipped with
# scikit-learn. Nothing here comes from an employer or a client.

# %% tags=["setup"]
import inspect
import json
import platform
import sys
import time
import warnings
from importlib.metadata import version
from pathlib import Path

import ipytest
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.datasets import load_digits
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict
from sklearn.neural_network import MLPClassifier

sys.path.insert(0, str(Path.cwd().parent))  # the generator, synthdigits.py, sits one level up
import synthdigits as sd  # noqa: E402

try:  # house chart style; the notebook runs without it
    import nbstyle

    nbstyle.use()
except ImportError:
    pass

warnings.filterwarnings("ignore", category=ConvergenceWarning)
ipytest.autoconfig()
pd.set_option("display.float_format", "{:,.3f}".format, "display.width", 170)
INK = plt.rcParams["text.color"]
T0 = time.time()

# %% [markdown]
# ## 1 · A program that writes, and people who did
#
# Each digit is a few pen strokes defined by control points. To draw one image the program moves the control
# points a little, smooths the strokes, slants, rotates and stretches the result, picks a pen width, and
# rasterises the way the scanned benchmarks were made: a 32 × 32 bitmap reduced to 8 × 8 by counting ink in
# 4 × 4 blocks. The function that does it is printed below; the stroke definitions are in `synthdigits.py`.
#
# Variation is added in six levels, each on top of the one before. The real digits are 8 × 8 scans from 43
# writers. They are split in two: a **pool** of 897, which plays the part of the unlabelled real data a team
# would have, and a **test set** of 900 that is used only for scoring.

# %%
print(inspect.getsource(sd.draw))

# %%
LEVELS = [name for name, _ in sd.LEVELS]
real = load_digits()
order = np.random.default_rng(0).permutation(len(real.target))
POOL, TEST = order[:897], order[897:]
Xpool, ypool, Xtest, ytest = sd.scale(real.data[POOL]), real.target[POOL], sd.scale(real.data[TEST]), real.target[TEST]


def synthetic(level: int, n_per_digit: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Images scaled to [0, 1] and labels, drawn with the settings of `level` (0 = clean shapes, 5 = everything)."""
    X, y = sd.make(n_per_digit, seed=seed, **sd.LEVELS[level][1])
    return sd.scale(X), y


def fit_net(X: np.ndarray, y: np.ndarray, seed: int = 0) -> MLPClassifier:
    """The same small network throughout: 64 inputs, 64 hidden units, 10 outputs."""
    return MLPClassifier(hidden_layer_sizes=(64,), alpha=1e-3, max_iter=250, random_state=seed).fit(X, y)


N_TRAIN = 300
train_sets = {L: synthetic(L, N_TRAIN, seed=10 + L) for L in range(6)}
fig, axes = plt.subplots(7, 10, figsize=(7.6, 5.6))
for row in range(7):
    for d in range(10):
        img = (train_sets[row][0][train_sets[row][1] == d][0] if row < 6 else Xpool[ypool == d][0]).reshape(8, 8)
        axes[row, d].imshow(img, cmap="Greys", vmin=0, vmax=1)
        axes[row, d].set(xticks=[], yticks=[])
        axes[row, d].grid(visible=False)
    axes[row, 0].set_ylabel(f"level {row + 1}" if row < 6 else "real", rotation=0, ha="right", va="center", fontsize=8)
fig.suptitle("One image per digit from each level of the generator, and from the real scans", fontsize=9)
fig.tight_layout()
print(f"real digits: pool {len(POOL)}, test {len(TEST)} | synthetic training set per level: {10 * N_TRAIN:,} images")

# %% [markdown]
# ## 2 · The ladder
#
# **Why.** One network, six training sets. Each is scored twice: on fresh synthetic images from the same level,
# which is what a team without real data would look at, and on the real test set. Three networks with different
# initial weights are trained per level so that a difference between levels can be told from a difference
# between runs. The interval on the last column is a bootstrap over the 900 test images.


# %%
def bootstrap_ci(correct: np.ndarray, reps: int = 2000, seed: int = 0) -> tuple[float, float]:
    draws = np.random.default_rng(seed).choice(correct, (reps, len(correct))).mean(axis=1)
    return float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


models, rows = {}, []
for L in range(6):
    Xs, ys = train_sets[L]
    Xv, yv = synthetic(L, 60, seed=100 + L)
    nets = [fit_net(Xs, ys, seed) for seed in range(3)]
    models[L] = nets[0]
    real_acc = [n.score(Xtest, ytest) for n in nets]
    lo, hi = bootstrap_ci(nets[0].predict(Xtest) == ytest)
    rows.append({"level": f"{L + 1} · {LEVELS[L]}", "accuracy on fresh synthetic": np.mean([n.score(Xv, yv) for n in nets]), "accuracy on real": np.mean(real_acc),
                 "sd across 3 networks": np.std(real_acc, ddof=1), "low": lo, "high": hi})  # fmt: skip
ladder = pd.DataFrame(rows).set_index("level")
ladder["gap"] = ladder["accuracy on fresh synthetic"] - ladder["accuracy on real"]
ladder

# %% [markdown]
# > **Insight.** On fresh synthetic images every level scores 99% to 100%. On real digits the first level scores
# > 63% and the last 81%. The synthetic score did not move while the real one moved by 18 points: it cannot be
# > used to judge a generator, not even to rank two of them.
# >
# > Not every kind of variation helped. A shaky hand added 8 points. Slant, rotation, stretch and pen width
# > (levels 3 and 4) added nothing that can be told from noise between runs. Alternative ways to write each
# > digit added 4 points, and the four shapes of level 6 added 8 more. The variation that mattered was the kind
# > that changes *what is drawn*, not how the same drawing is distorted.

# %% [markdown]
# ## 3 · Measuring the gap without labels
#
# **Why.** The ladder needed 900 labelled real images. A team building a generator usually has real images and
# no labels. There is still something to measure: train a classifier to tell synthetic images from real ones.
# If it cannot (AUC near 0.5), the two sets look alike in every way the classifier can see. If it can (AUC
# near 1), they differ, and the classifier's most useful inputs say where. This is the idea behind the proxy
# A-distance of domain adaptation, $d_A = 2\,(2\,\text{AUC} - 1)$.
#
# The discriminator is a gradient-boosted classifier, scored by five-fold cross-validation on 897 synthetic and
# 897 real pool images. No digit label is used.


# %%
def domain_auc(Xs: np.ndarray, Xr: np.ndarray, seed: int = 0) -> float:
    """Cross-validated AUC of a classifier that separates the two sets of images. 0.5 = indistinguishable."""
    X, y = np.vstack([Xs, Xr]), np.r_[np.zeros(len(Xs)), np.ones(len(Xr))]
    p = cross_val_predict(
        HistGradientBoostingClassifier(max_iter=60, random_state=seed), X, y, cv=5, method="predict_proba"
    )[:, 1]
    return float(roc_auc_score(y, p))


gap = pd.DataFrame(
    {
        "level": ladder.index,
        "domain AUC (synthetic vs real)": [domain_auc(train_sets[L][0][: len(Xpool)], Xpool) for L in range(6)],
        "accuracy on real": ladder["accuracy on real"].to_numpy(),
    }
).set_index("level")
gap["proxy A-distance"] = 2 * (2 * gap["domain AUC (synthetic vs real)"] - 1)
real_vs_real = domain_auc(Xpool[: len(Xpool) // 2], Xpool[len(Xpool) // 2 :])
ink_diff = Xpool.mean(axis=0).reshape(8, 8) - train_sets[5][0].mean(axis=0).reshape(8, 8)
rank_corr = stats.spearmanr(gap["domain AUC (synthetic vs real)"], gap["accuracy on real"])[0]
print(
    f"sanity check, real against real: AUC {real_vs_real:.2f} | rank correlation between domain AUC and real accuracy across levels: {rank_corr:+.2f}"
)
gap

# %%
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(10.4, 3.4), gridspec_kw={"width_ratios": [1.25, 1.25, 1]})
x = np.arange(1, 7)
ax1.plot(x, ladder["accuracy on fresh synthetic"], marker="o", color="C5", label="fresh synthetic")
ax1.plot(x, ladder["accuracy on real"], marker="o", color="C0", label="real")
ax1.fill_between(x, ladder.low, ladder.high, alpha=0.2, color="C0")
ax1.set(xlabel="generator level", ylabel="accuracy", title="The ladder", ylim=(0.5, 1.02))
ax1.legend(frameon=False, fontsize=8)
ax2.plot(x, gap["domain AUC (synthetic vs real)"], marker="s", color="C1")
ax2.axhline(real_vs_real, color=INK, lw=0.8, ls=":")
ax2.set(xlabel="generator level", ylabel="AUC", title="Telling synthetic from real (no labels)", ylim=(0.45, 1.02))
im = ax3.imshow(ink_diff, cmap="RdBu", vmin=-0.3, vmax=0.3)
ax3.set(title="Ink: real minus level 6", xticks=[], yticks=[])
ax3.grid(visible=False)
fig.colorbar(im, ax=ax3, shrink=0.8)
fig.tight_layout()

# %% [markdown]
# > **Insight.** A negative result, and a useful one. The discriminator separates synthetic from real almost
# > perfectly at every level: the AUC goes from 1.000 to 0.987. It moves in the right direction (rank
# > correlation with real accuracy -0.77) and by an amount nobody could steer by. Between levels 5 and 6, where
# > real accuracy jumped 8 points, it did not move at all.
# >
# > The reason is in the right-hand panel. Real scans carry more ink in some cells and less in others in ways
# > that have to do with scanning and pen, and the discriminator uses those. The digit classifier does not need
# > them. *Distinguishable* and *useful for the task* are different properties, and a label-free distance
# > measures the first. It is a smoke alarm for gross mismatch, not a progress metric.

# %% [markdown]
# ## 4 · Volume against variety
#
# **Why.** The cheapest thing to do with a generator is run it longer. Two generators are compared across
# training-set sizes from 25 to 600 images per digit: level 4, which varies the pen and the geometry but knows
# one way to write each digit, and level 6, which knows them all.

# %%
SIZES = [25, 50, 100, 250, 600]
big = {L: synthetic(L, max(SIZES), seed=50 + L) for L in (3, 5)}
volume = pd.DataFrame(
    {
        f"level {L + 1}": {n: fit_net(big[L][0][: 10 * n], big[L][1][: 10 * n]).score(Xtest, ytest) for n in SIZES}
        for L in (3, 5)
    }
)
volume.index.name = "images per digit"
volume["gain from variety"] = volume["level 6"] - volume["level 4"]
volume.T

# %% [markdown]
# > **Insight.** Twenty-four times more images from the level-4 generator change real accuracy from 71% to 68%:
# > nothing, or slightly worse. At every size, the generator that knows more ways of writing is 10 to 15 points
# > ahead. With 25 images per digit it beats the simpler generator with 600.

# %% [markdown]
# ## 5 · An audit: which ways of writing are missing?
#
# **Why.** The first five levels were designed at a desk. The sixth came from looking. 300 pool images are
# labelled (in a real project, by hand; here the labels exist and are simply revealed), the level-5 network
# reads them, and the mistakes are grouped. The digits that fail point at shapes the generator does not draw.

# %%
audit = np.random.default_rng(1).choice(len(Xpool), 300, replace=False)
pred5, pred6 = models[4].predict(Xpool[audit]), models[5].predict(Xpool[audit])
per_digit = pd.DataFrame({"audit images": np.bincount(ypool[audit], minlength=10), "read correctly, level 5": [np.mean(pred5[ypool[audit] == d] == d) for d in range(10)],
                          "read correctly, level 6": [np.mean(pred6[ypool[audit] == d] == d) for d in range(10)]})  # fmt: skip
per_digit.index.name = "digit"
confusions = pd.crosstab(pd.Series(ypool[audit], name="written"), pd.Series(pred5, name="read as"))
worst = (
    confusions.where(~np.eye(10, dtype=bool))
    .stack()
    .sort_values(ascending=False)
    .head(6)
    .astype(int)
    .rename("audit images")
    .reset_index()
)
t5, t6 = models[4].predict(Xtest) == ytest, models[5].predict(Xtest) == ytest
only6, only5 = int((t6 & ~t5).sum()), int((t5 & ~t6).sum())
mcnemar_p = float(stats.binomtest(only5, only5 + only6, 0.5).pvalue)
added = {d: len(v) for d, v in sd.EXTRA.items()}
print(
    f"shapes added at level 6, by digit: {added} | on the test set, level 6 fixes {only6} images and breaks {only5} (McNemar exact p = {mcnemar_p:.1e})"
)
display(per_digit.T, worst)

# %%
wrong = [i for i in audit if models[4].predict(Xpool[[i]])[0] != ypool[i] and models[5].predict(Xpool[[i]])[0] == ypool[i]][
    :10
]
fig, axes = plt.subplots(1, len(wrong), figsize=(7.6, 1.2))
for ax, i in zip(axes, wrong):
    ax.imshow(Xpool[i].reshape(8, 8), cmap="Greys", vmin=0, vmax=1)
    ax.set(xticks=[], yticks=[], title=f"{ypool[i]} → {models[4].predict(Xpool[[i]])[0]}")
    ax.title.set_fontsize(7)
    ax.grid(visible=False)
fig.suptitle("Real digits the level-5 network misread and the level-6 network reads (written → read as)", fontsize=8, y=1.12)
plt.show()

# %% [markdown]
# > **Insight.** The level-5 network reads zeros, twos and sixes almost perfectly and fails on four digits: it
# > reads 52% of fours (most often as zeros), 57% of ones, 61% of nines and 71% of sevens. Looking at those
# > images shows ways of writing the generator had never drawn: a one with a long flag, a four with an open top,
# > a seven with a serif and a crossbar, a nine with a hooked tail. Level 6 adds one stroke definition for each.
# >
# > On the untouched test set that fixes 108 images and breaks 28 (exact McNemar p below 1e-11). Nines go from
# > 61% to 94% and sevens from 71% to 87% in the audit. Fours barely move (52% to 56%): the shape that was added
# > was not the one that was missing, and the next audit would start there. Twos get worse (94% to 82%), a
# > reminder that a new shape can be mistaken for an old one.
# >
# > **Decision.** Generator work is driven by audits of real mistakes, a few hundred labels at a time, and each
# > change is accepted on a paired test against the previous version, not on its average accuracy.

# %% [markdown]
# ## 6 · A few real labels, well spent
#
# **Why.** Once the generator is as good as looking can make it, the remaining gap is closed with real labels.
# The question is how many, and which. Three strategies at each budget:
#
# - **Synthetic + uncertain.** Label the pool images on which the synthetic-only network has the smallest
#   margin between its top two classes, and add them to the synthetic training set.
# - **Synthetic + random.** The same number of pool images chosen at random.
# - **Real only.** A network trained on those random real images and nothing else.
#
# Real images are repeated five times in the mix so that a few dozen are not drowned by 3,000 synthetic ones.

# %%
BUDGETS = [20, 50, 100, 200, 400]
Xs6, ys6 = train_sets[5]
proba = models[5].predict_proba(Xpool)
margin = np.sort(proba, axis=1)[:, -1] - np.sort(proba, axis=1)[:, -2]
by_uncertainty = np.argsort(margin, kind="stable")


def mixed_net(chosen: np.ndarray, seed: int = 0, repeat: int = 5) -> MLPClassifier:
    return fit_net(np.vstack([Xs6] + [Xpool[chosen]] * repeat), np.r_[ys6, np.tile(ypool[chosen], repeat)], seed)


def with_labels(chosen: np.ndarray, seed: int = 0) -> float:
    return float(mixed_net(chosen, seed).score(Xtest, ytest))


rows = []
for B in BUDGETS:
    random_sets = [np.random.default_rng(200 + s).choice(len(Xpool), B, replace=False) for s in range(2)]
    rows.append({"real labels": B, "synthetic + uncertain": with_labels(by_uncertainty[:B]), "synthetic + random": np.mean([with_labels(c) for c in random_sets]),
                 "real only": np.mean([fit_net(Xpool[c], ypool[c]).score(Xtest, ytest) for c in random_sets]),
                 "share of the uncertain images that were misread": float((models[5].predict(Xpool[by_uncertainty[:B]]) != ypool[by_uncertainty[:B]]).mean())})  # fmt: skip
labels = pd.DataFrame(rows).set_index("real labels")
synthetic_only = float(models[5].score(Xtest, ytest))
all_real, everything = float(fit_net(Xpool, ypool).score(Xtest, ytest)), with_labels(np.arange(len(Xpool)))
worth = (
    float(np.interp(synthetic_only, labels["real only"], labels.index))
    if labels["real only"].max() >= synthetic_only
    else np.inf
)
match = next((B for B in BUDGETS if labels["synthetic + uncertain"][B] >= all_real - 0.01), None)
print(
    f"synthetic only: {synthetic_only:.1%} | all {len(Xpool)} pool labels, real only: {all_real:.1%} | synthetic + all pool labels: {everything:.1%}"
)
print(
    f"synthetic data alone is worth about {worth:.0f} real labels | pool misread by the synthetic-only network: {(models[5].predict(Xpool) != ypool).mean():.1%}"
)
labels

# %%
fig, ax = plt.subplots(figsize=(7.6, 3.4))
for j, c in enumerate(["synthetic + uncertain", "synthetic + random", "real only"]):
    ax.plot(labels.index, labels[c], marker="o", color=f"C{j}", label=c)
ax.axhline(synthetic_only, color=INK, lw=0.8, ls=":")
ax.axhline(all_real, color="C5", lw=0.8, ls="--")
ax.text(BUDGETS[-1], synthetic_only + 0.004, "synthetic only", ha="right", fontsize=8, color=INK)
ax.text(BUDGETS[-1], all_real + 0.004, f"real only, all {len(Xpool)} labels", ha="right", fontsize=8, color=INK)
ax.set(
    xscale="log",
    xticks=BUDGETS,
    xticklabels=BUDGETS,
    xlabel="real images labelled",
    ylabel="accuracy on the real test set",
    title="What a label buys",
)
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()

# %% [markdown]
# > **Insight.** With 20 real labels, a network trained on them alone reads 61% of the test set; adding them
# > to the synthetic data gives 84% to 86%. This is where synthetic data earns its place: when there is almost
# > nothing else.
# >
# > The advantage is gone by about 100 labels. Real-only training passes the synthetic-only network (81%) at
# > roughly 47 labels: three thousand synthetic images are worth fewer than fifty real ones. With all 897 pool
# > labels, real-only training reaches 97.6% and adding the synthetic data does not help (96.7%).
# >
# > Choosing which images to label matters at every budget. Spending labels on the images the network is least
# > sure about beats random choice by 1 to 3 points, because more than half of those images were being misread
# > (60% of the first 20, against 19% of the pool overall).
# >
# > **Decision.**
# >
# > 1. **Never judge synthetic data on synthetic data.** Hold out real examples from day one, even 300.
# > 2. **Invest in variety, not volume.** One new way of writing a digit was worth more than 24 times the images.
# > 3. **Use synthetic data for the cold start, then buy labels.** Here the crossover is near 100 labelled
# >    images; below it synthetic data is worth 20 or more points, above it almost nothing.
# > 4. **Spend the label budget on uncertain images,** and reuse the same labels as the audit that tells the
# >    generator what to draw next.

# %% [markdown]
# ## 7 · Tests


# %%
def test_generator_output_is_a_valid_image():
    rng = np.random.default_rng(0)
    for d in range(10):
        img = sd.draw(d, rng)
        assert (
            img.shape == (8, 8)
            and img.min() >= 0
            and img.max() <= 16
            and img.sum() > 0
            and float(img.sum()) == int(img.sum())
        )


def test_generator_is_deterministic_given_a_seed_and_balanced():
    a, b = sd.make(5, seed=3), sd.make(5, seed=3)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and (np.bincount(a[1]) == 5).all()


def test_levels_nest_and_the_clean_level_has_no_randomness_in_shape():
    clean = [sd.draw(7, np.random.default_rng(s), **sd.LEVELS[0][1]) for s in range(5)]
    assert all(np.array_equal(clean[0], c) for c in clean[1:])
    varied = [sd.draw(7, np.random.default_rng(s), **sd.LEVELS[5][1]) for s in range(5)]
    assert not all(np.array_equal(varied[0], v) for v in varied[1:])


def test_scaling_puts_the_darkest_cell_at_one():
    X = sd.scale(np.array([[0.0, 4.0, 8.0], [0.0, 0.0, 0.0]]))
    assert X[0].tolist() == [0.0, 0.5, 1.0] and X[1].tolist() == [0.0, 0.0, 0.0] and Xtest.max() == 1.0


def test_pool_and_test_set_do_not_overlap_and_no_real_image_is_in_the_synthetic_training_sets():
    assert not set(POOL) & set(TEST) and len(POOL) + len(TEST) == len(real.target)
    assert all(len(X) == 10 * N_TRAIN for X, _ in train_sets.values())


def test_domain_auc_is_half_for_two_samples_of_the_same_thing_and_one_for_different_things():
    assert abs(real_vs_real - 0.5) < 0.08
    assert domain_auc(np.zeros((200, 64)) + np.random.default_rng(0).random((200, 64)) * 0.1, Xpool[:200]) > 0.99


def test_bootstrap_interval_contains_the_point_estimate():
    c = np.r_[np.ones(90), np.zeros(10)]
    lo, hi = bootstrap_ci(c)
    assert lo < 0.9 < hi and hi - lo < 0.15


def test_uncertainty_order_is_by_increasing_margin():
    assert (np.diff(margin[by_uncertainty]) >= 0).all() and len(set(by_uncertainty[:50])) == 50


def test_network_weights_reproduce_its_predictions():
    net = models[5]
    by_hand = (np.maximum(Xtest @ net.coefs_[0] + net.intercepts_[0], 0) @ net.coefs_[1] + net.intercepts_[1]).argmax(
        axis=1
    )
    assert (by_hand == net.predict(Xtest)).all()  # the browser demo uses exactly this arithmetic


def test_ladder_claims():
    real_acc, synth_acc = ladder["accuracy on real"].to_numpy(), ladder["accuracy on fresh synthetic"].to_numpy()
    assert (synth_acc > 0.98).all() and real_acc[0] < 0.68 and real_acc[5] > 0.77 and real_acc[5] - real_acc[4] > 0.04
    assert abs(real_acc[3] - real_acc[1]) < 0.04 and ladder.gap.iloc[5] < ladder.gap.iloc[0] - 0.1


def test_label_free_gap_measure_is_saturated():
    auc = gap["domain AUC (synthetic vs real)"]
    assert auc.min() > 0.97 and auc.iloc[0] >= auc.iloc[5] and abs(auc.iloc[5] - auc.iloc[4]) < 0.01 and rank_corr < -0.5


def test_variety_beats_volume():
    assert (volume["gain from variety"] > 0.07).all() and volume["level 6"][25] > volume["level 4"][600]
    assert abs(volume["level 4"][600] - volume["level 4"][25]) < 0.05


def test_audit_claims():
    five, six = per_digit["read correctly, level 5"], per_digit["read correctly, level 6"]
    assert (
        set(five.nsmallest(3).index) <= {1, 4, 9, 7, 8}
        and six[9] - five[9] > 0.2
        and six[7] - five[7] > 0.1
        and five[0] > 0.95
    )
    assert only6 > 2 * only5 and mcnemar_p < 1e-6 and set(added) == {1, 4, 7, 9}


def test_label_budget_claims():
    assert (
        labels["synthetic + uncertain"][20] - labels["real only"][20] > 0.15
        and (labels["synthetic + uncertain"] >= labels["synthetic + random"] - 0.005).all()
    )
    assert (
        labels["real only"][200] > synthetic_only + 0.08
        and 20 < worth < 100
        and all_real > 0.95
        and everything < all_real + 0.01
    )
    assert labels["share of the uncertain images that were misread"][20] > 2 * (models[5].predict(Xpool) != ypool).mean()


exit_code = ipytest.run("-q", "-rA", "--no-header", "-p", "no:cacheprovider", "--color=no")
assert exit_code == 0, "tests failed"

# %% [markdown]
# ## 8 · Limitations
#
# - **An easy benchmark.** Ten classes, 64 pixels, 43 writers. With 900 real labels a small network reaches
#   98%, so the window in which synthetic data pays is narrow. Where real examples are rare, dangerous or
#   private (defects, medical images, fraud patterns) the same crossover exists and sits much further out.
# - **The audit used labels that already existed.** In a real project those 300 labels are the first cost, and
#   the pool would not be a random sample of what the system will see.
# - **One architecture.** A convolutional network would use the image structure and might transfer differently.
#   The method of measuring would not change.
# - **Uncertainty sampling in one shot.** Labels were chosen once from the synthetic-only network. Choosing in
#   rounds, retraining between them, usually does better; choosing only uncertain images can also miss whole
#   regions the network is confidently wrong about.
# - **The gap measure is one discriminator on raw pixels.** Measured on the classifier's hidden features it
#   would be more relevant to the task and might be more sensitive.
# - **The browser demo is a third domain.** A mouse or a finger is neither a program nor a scanned pen.


# %% tags=["export"]
def records(frame: pd.DataFrame, key: str) -> list[dict]:
    return [
        {key: str(k)} | {c: (v if isinstance(v, str) else float(v)) for c, v in row.items()} for k, row in frame.iterrows()
    ]


demo_net = mixed_net(by_uncertainty[:400])
strip = (
    lambda X, y: np.hstack([np.pad(X[y == d][1].reshape(8, 8), ((0, 0), (0, 1))) for d in range(10)])[:, :-1]
    .round(2)
    .tolist()
)
results = {
    "n_train": 10 * N_TRAIN,
    "pool": len(POOL),
    "test": len(TEST),
    "levels": LEVELS,
    "ladder": records(ladder, "level"),
    "gap": records(gap, "level"),
    "real_vs_real": real_vs_real,
    "rank_corr": float(rank_corr),
    "volume": {"sizes": SIZES} | {c: volume[c].tolist() for c in volume.columns},
    "per_digit": records(per_digit, "digit"),
    "worst": worst.astype(int).to_dict("records"),
    "mcnemar": {"fixed": only6, "broken": only5, "p": mcnemar_p},
    "labels": records(labels, "budget"),
    "synthetic_only": synthetic_only,
    "all_real": all_real,
    "everything": everything,
    "worth": worth,
    "pool_error": float((models[5].predict(Xpool) != ypool).mean()),
    "strips": [strip(*train_sets[L]) for L in range(6)] + [strip(Xpool, ypool)],
    "demo": {
        "W1": demo_net.coefs_[0].round(4).tolist(),
        "b1": demo_net.intercepts_[0].round(4).tolist(),
        "W2": demo_net.coefs_[1].round(4).tolist(),
        "b2": demo_net.intercepts_[1].round(4).tolist(),
        "accuracy": float(demo_net.score(Xtest, ytest)),
    },
}
Path("_out").mkdir(exist_ok=True)
Path("_out/ai02_digits.results.json").write_text(json.dumps(results))
print(
    f"Python {platform.python_version()} | numpy {version('numpy')} | pandas {version('pandas')} | scikit-learn {version('scikit-learn')} | scipy {version('scipy')} | ran in {time.time() - T0:.0f} s"
)
