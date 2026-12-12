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
# # Visual inspection: finding the defective plate on the line, and where its defect is
#
# **Question.** A plant stamps and brushes metal cover plates on three lines. At the end of each line a person looks
# at every plate and rejects the ones with a scratch, a stain or a crack. The customer accepts at most 1% defective
# plates in what it receives. Two things are asked of a camera placed where the inspector stands. Can it tell a
# defective plate from a sound one better than a person does, at line speed? And can it say where the defect is
# and how large, so that a small one is polished instead of the whole plate being scrapped, and so that the
# maintenance team learns which machine made it?
#
# **How this notebook is written.** It is a story in the order a project is actually done (CRISP-DM). Every step is
# followed by a short card that answers the same questions:
#
# - **Why:** what the step is for.
# - **Good / Bad:** what a good and a bad result look like, in general.
# - **Here:** what came out in this project and what it means.
# - **In plain words:** the same thing without jargon.
#
# Chapters 2 to 5 are about the plant before any network: what a defect costs, the pictures and their flaws, how the
# lines run (OEE, Cp, Cpk, defect rate), and what classical image processing and the human inspector achieve.
# Chapters 6 and 7 open a neural network and look inside: a neuron, a hidden layer, how an error becomes a
# correction for every weight, and what makes training work or fail. Chapters 8 to 10 train the classifier that
# reads plates, move it to a new product with few examples, and compare models with the proper tests. Chapters 11
# to 14 ask the harder questions: where the defect is, what to do about a defect nobody has seen before, whether a
# machine can draw more examples of a rare one, and how to read the lot label. Chapter 15 is the exam and the
# money, chapter 16 the rollout plan. The last chapters are a glossary of all 57 terms, defined by what they did
# here, and the decisions.
#
# **What is simulated and what is trained.** Every picture is drawn by a simulator that is part of the project, so
# the exact pixels of every defect are known. Nothing comes from an employer or a client, and no photograph was
# used. Every network is trained here, from zero, in seconds, on two processor cores and no graphics card: nothing is downloaded, which
# also means that no network pre-trained on millions of photographs is used. Where the industry would start from
# such a network (transfer learning, object detection, image generation), this notebook builds the same idea in
# miniature and says so. One thing is shown but not run: the Keras version of a network, because TensorFlow is not
# installed in the environment that builds this page.

# %% tags=["setup"]
import copy
import json
import platform
import sys
import time
import warnings
from importlib.metadata import version
from pathlib import Path

import cv2
import ipytest
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
from scipy import stats as st
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold, KFold
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

try:  # house chart style; the notebook runs without it
    import nbstyle

    nbstyle.use()
except ImportError:
    pass

sys.path.insert(0, str(Path("..") / "ml"))  # the shared kit (mlkit) and this project's modules (p08_inspection)
from mlkit import compare, deep, groups, repeated, stats, story  # noqa: E402
from mlkit import shopfloor as floor  # noqa: E402
from mlkit import vision as vi  # noqa: E402
from mlkit import viz  # noqa: E402
from mlkit.story import chapter, cover, covered, explain, guide, say, show_source  # noqa: E402
from p08_inspection.data_gen import render  # noqa: E402
from p08_inspection.data_gen import simulate as sim  # noqa: E402
from p08_inspection.src import features as feat  # noqa: E402
from p08_inspection.src import imagine, locate, nets, ocr, train  # noqa: E402
from p08_inspection.topics import MEANING, TOPICS  # noqa: E402

warnings.filterwarnings("ignore")
ipytest.autoconfig()
torch.set_num_threads(2)
pd.set_option(
    "display.width", 170, "display.max_columns", 30, "display.max_colwidth", 110, "display.float_format", "{:,.3f}".format
)
T0 = time.time()
SEED = sim.SEED
BLUE, ORANGE, GREEN, AMBER, PINK, GREY, INK = "C0", "C1", "C2", "C3", "C4", "C5", "#0f1b2a"
usd = lambda v: ("-$" if v < 0 else "$") + f"{abs(v):,.0f}"  # noqa: E731
pct = lambda v, nd=1: f"{100 * v:.{nd}f}%"  # noqa: E731
pct_axis = lambda v, _: f"{v:.0%}"  # noqa: E731
day_text = lambda d: f"{pd.Timestamp(d).day} {pd.Timestamp(d):%b %Y}"  # noqa: E731
CLASSES = ("good", "scratch", "stain", "crack")  # what the classifier answers; the order is the class number
KINDS = CLASSES[1:]
SPEC, COST, EVENTS = sim.SPEC, sim.COST, sim.EVENTS


def show_plates(pictures, titles=None, columns=8, size=1.25, boxes=None, cmap="gray", vmin=0, vmax=255, suptitle=None):
    """A row (or several) of small pictures. `boxes` may give, per picture, a list of (x0, y0, x1, y1, colour)."""
    rows = int(np.ceil(len(pictures) / columns))
    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(size * columns, size * rows + (0.3 if titles else 0) + (0.25 if suptitle else 0)),
        squeeze=False,
    )
    for k, ax in enumerate(axes.ravel()):
        ax.axis("off")
        if k >= len(pictures):
            continue
        ax.imshow(pictures[k], cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
        if titles:
            ax.set_title(titles[k], fontsize=7.5, pad=2)
        for x0, y0, x1, y1, colour in (boxes[k] if boxes else []):
            ax.add_patch(plt.Rectangle((x0 - 0.5, y0 - 0.5), x1 - x0, y1 - y0, fill=False, edgecolor=colour, linewidth=1.1))
    if suptitle:
        fig.suptitle(suptitle, fontsize=9.5, x=0.01, ha="left")
    fig.tight_layout(pad=0.4)
    plt.show()


world = sim.simulate()  # the plant's records, and the truth behind them
hidden = world.truth  # what only the simulator knows; never used to build anything, only to score and to explain


# %% [markdown]
# ## 1 · Executive summary
#
# - **The decision.** Put a camera at the end of the three lines, set its alarm level by what errors cost, polish the
#   small defects it measures instead of scrapping them, and change the roller it points at. Do not promise the
#   customer 1% on the strength of the camera alone.
# - **The data.** An invented plant: **233,423** plates in 2026, from a documented simulator that draws every
#   picture. **6,000** pictures examined by the lab teach the models, **4,000** audited in summer set the levels, and
#   **6,000** audited in autumn are the exam, opened once. Double shots, blurred frames, labels that miss faint
#   defects and an ageing lamp are planted and dealt with.
# - **The plant before the camera.** OEE **80.9%**. Line B runs off-centre (Cpk **0.87**), line C varies too much
#   (Cp **0.91**) and its thin plates crack. The customer found **2.0%** defective plates in its last sample, against
#   a limit of 1%. Poor quality costs about **$587,774** a year, most of it in plates the customer receives.
# - **Detecting.** On the summer audit, with the same **1.4%** of sound plates rejected: classical image processing
#   catches **54.4%** of the defective plates, the inspector **64.6%**, a small convolutional network **78.5%**.
# - **The exam.** On autumn plates the inspector catches **60.7%**. The network catches **82.0%** at the inspector's
#   false-reject rate and **85.0%** at its cheapest level, where it rejects **2.9%** of sound plates. It also rejects
#   **100%** of the plates carrying a defect nobody had shown it, under a wrong name.
# - **Locating.** A miniature detector reaches mAP@0.5 **0.47**; boxes read from a U-Net's masks do better
#   (**0.70**), and the masks match the lab's outlines at Dice **0.77**. Added up, they show **72%** of line B's
#   defect pixels in one stripe around column **44**: a worn roller, which no count of rejects could have named.
# - **In money.** In autumn conditions the cost of quality falls from **$918,169** to **$366,935** a year, a saving
#   of **$551,235**; the station pays for itself in **1.1** months. Defective plates among those sent: **2.67%**
#   today, **0.87%** with the camera, which a sample cannot tell from 1%; with the process back to its spring level,
#   **0.47%**.
# - **Tried and not kept.** A residual network (**79.0%**, no better than the plain one). Three generative models
#   for rare cracks: the best reaches **0.75** where pasting real cracks on other plates gives **0.83**. An
#   autoencoder as detector of unknown defects: **59%** of the new defect, where the best simple detector finds
#   **100%**.
# - **Also.** The lot label is read right for **91.9%** of labels, and the reader knows which to hand to a person.
# - **What is not real.** Every picture is simulated. Every network is a miniature trained here in seconds; none was
#   downloaded, so no network pre-trained on photographs is used. The Keras version of the classifier is shown, not
#   run.


# %% [markdown]
# ## 2 · The business: what a defect costs, and what is asked of the camera

# %%
chapter("2 · Business")
plates, shifts, lots, claims = world.plates, world.shifts, world.lots, world.claims
year_plates = len(plates)
price_list = pd.DataFrame(
    {
        "what happens": [
            "a plate is scrapped",
            "a small scratch or stain is polished out (rework)",
            "a defective plate reaches the customer",
            "a cracked plate reaches the customer",
            "a person inspects one plate",
            "camera station, once",
            "camera station, every year",
        ],
        "cost": [
            COST["scrap"],
            COST["rework"],
            COST["escape"],
            COST["escape_crack"],
            COST["inspector_per_plate"],
            COST["camera_once"],
            COST["camera_per_year"],
        ],
        "who says so": [
            "cost accounting: material and work up to the end of the line",
            "the polishing cell",
            "the customer contract: sorting, replacement and penalty",
            "the same contract: a crack fails in use",
            "two inspectors per shift and line, divided by the plates they see",
            "supplier quote: camera, lighting, industrial computer, installation",
            "maintenance and re-training",
        ],
    }
)
display(price_list.style.format({"cost": "${:,.2f}"}).hide(axis="index"))
crisp = pd.DataFrame(
    {
        "CRISP-DM phase": [
            "Business understanding",
            "Data understanding",
            "Data preparation",
            "Modelling",
            "Evaluation",
            "Deployment",
        ],
        "the question it answers": [
            "what decision changes, and what an error costs",
            "what the plant records, what the pictures look like, what is wrong with them",
            "which pictures may teach, which may only judge, and how they are scaled",
            "a baseline, then networks, each compared with the one before",
            "an exam opened once, with the proper tests, in money",
            "how it runs on the line, what is watched, who decides",
        ],
        "chapters": ["2", "3 and 4", "3 and 5", "5 to 14", "10 and 15", "16 and 18"],
    }
)
guide(crisp, topics=["CRISP-DM"])
explain(
    "The decision, and the price of each way of being wrong",
    why="A model is judged by what it changes. Here the decision is taken for every plate at the end of the line: send it, polish it, or scrap it. The two ways of being wrong do not cost the same, and a project that ignores this optimises the wrong thing.",
    good="The cost of each error is written down before any model is trained, by the people who pay it.",
    bad="The model is tuned for accuracy. With 95 sound plates in 100, a model that says 'sound' every time is 95% accurate and useless.",
    here=f"A defective plate that reaches the customer costs {usd(COST['escape'])} ({usd(COST['escape_crack'])} if it is cracked); scrapping a sound plate costs {usd(COST['scrap'])}. One escape costs as much as "
    f"{COST['escape'] / COST['scrap']:.0f} wrongly scrapped plates, so the camera should lean towards rejecting. The plant made {year_plates:,} plates in 2026. The customer's limit is {SPEC['outgoing_defect_rate']:.0%} defective in what it receives. "
    f"The notebook follows CRISP-DM, the usual order of a data project: the table above says which chapter does what.",
    plain="Letting a bad plate through is about thirteen times worse than throwing a good one away. Everything that follows is tuned with that in mind.",
)

# %% [markdown]
# ## 3 · The data: a year of plates, and the pictures the lab looked at
#
# The plant keeps five tables. `shifts`: one row per line and shift, with the minutes it ran and the plates it made.
# `plates`: one row per plate. `lots`: one row per batch of 400 plates, with the label printed on it. `frames`: the
# pictures a quality technician examined one by one and named. `claims`: what the customer found in the samples it
# checks every quarter.

# %%
chapter("3 · Data")
print(sim.__doc__)
frames = world.frames
for name, table in (("shifts", shifts), ("plates", plates), ("lots", lots), ("frames", frames), ("claims", claims)):
    print(f"\n{name}: {len(table):,} rows")
    display(table.head(3))
pictures, true_masks, true_boxes = world.pictures(frames)  # every picture the lab examined, drawn once
plate_of = frames["plate_id"].to_numpy()
true_kind, true_defect = hidden["kind"][plate_of], hidden["defective"][plate_of]
again = sim.simulate()
same_plant = bool(
    again.plates.equals(world.plates)
    and again.frames.equals(world.frames)
    and (again.pictures(frames.head(50))[0] == pictures[:50]).all()
)
explain(
    "One seed, one plant",
    why="Every number in this notebook must come out the same tomorrow, on another machine. A simulation, a split, the starting weights of a network and the order of the training pictures all use random numbers; each of them takes its randomness from a seed that is written down.",
    good="Running the notebook twice gives the same tables, the same pictures and the same results, and the tests at the end check it.",
    bad="A result that cannot be reproduced: nobody can tell an improvement from luck.",
    here=f"The seed is {SEED}. The simulator was just run a second time: same {len(plates):,} plates, same {len(frames):,} examined pictures, same pixels ({'yes' if same_plant else 'NO'}). Each plate draws its picture from its own random stream "
    f"(the seed and the plate number), so any single picture can be redrawn without drawing the others. Library versions are pinned in requirements.txt and printed at the end.",
    plain="The plant is invented, but it is always the same invented plant. Anyone who runs this gets exactly these numbers.",
    topics=["seed", "reproducibility"],
)

# %%
example = lambda mask, k=1, seed=0: list(
    np.random.default_rng(seed).choice(np.flatnonzero(mask), size=k, replace=False)
)  # noqa: E731
visible = hidden["seen"][plate_of] > 0.8
line_f, date_f = frames["line"].to_numpy(), frames["date"]
finish_f = plates["finish"].to_numpy()[plate_of]
brushed_f = finish_f == "brushed"
gallery = (
    example((true_kind == "good") & brushed_f, 2, 1)
    + example((true_kind == "scratch") & visible & ~hidden["roller"][plate_of], 2, 2)
    + example(hidden["roller"][plate_of] & visible, 1, 3)
    + example((true_kind == "stain") & visible, 2, 4)
    + example(true_kind == "crack", 2, 5)
    + example(true_kind == "pit", 1, 6)
    + example((hidden["blur"][plate_of] > 1.1) & (true_kind == "scratch"), 1, 7)
    + example((line_f == "C") & (date_f > "2026-12-01").to_numpy() & brushed_f, 1, 8)
    + example((finish_f == "satin") & (true_kind == "scratch") & visible, 1, 9)
    + example((finish_f == "blasted") & (true_kind == "stain") & visible, 1, 10)
    + example((true_kind == "scratch") & (hidden["seen"][plate_of] < 0.3), 2, 11)
)
names = [
    "sound",
    "sound",
    "scratch",
    "scratch",
    "scratch from\nthe worn roller",
    "stain",
    "stain",
    "crack",
    "crack",
    "pitting (new\nin October)",
    "scratch, camera\nshook",
    "line C in December\n(old lamp)",
    "satin finish,\nscratch",
    "blasted finish,\nstain",
    "faint scratch",
    "faint scratch",
]
show_plates([pictures[i] for i in gallery], names, columns=8, size=1.45)
explain(
    "What the camera sees",
    why="Before any number, look at the thing itself. A model can only find what is visible in the picture it is given, and a person who has looked at fifty pictures knows what will be easy and what will not.",
    good="The defects that matter are visible at the resolution chosen, and the nuisances (light, blur, dust) are known before modelling starts.",
    bad="Training starts on files nobody opened. The network then learns the nuisance (for instance which lamp took the picture) instead of the defect.",
    here="Each picture is 64 by 64 grey pixels. The surface is brushed, so it is covered with horizontal streaks; a scratch is a thin straight line, a stain a soft blob, a crack a dark jagged line. Three things will make life hard: scratches as faint as "
    "the streaks around them (last two pictures), pictures taken while the camera shook, and the lamp over line C, which dims through the year. Two things appear late in the year and are kept for later chapters: pitting, a defect nobody had "
    "named before October, and two new finishes: satin, a finer brushing, and blasted, with no brushing at all.",
    plain="A plate is a grey square with horizontal brush marks. Defects are lines, blobs and cracks on top. Some are obvious; some a person would miss too.",
    topics=["EDA"],
)

# %%
# --- which pictures teach, which choose, which judge: a split by time
duplicate = frames["take"].to_numpy() == 1  # the camera fired twice on the same plate
in_set = {name: (frames["set"] == name).to_numpy() for name in frames["set"].unique()}
before_exam = (frames["date"] < sim.EXAM_START).to_numpy()
is_learn = in_set["library"] & ~duplicate
is_choose, is_exam = in_set["choose"], in_set["exam"]
cracks_choose, cracks_exam = in_set["crack_file"] & before_exam, in_set["crack_file"] & ~before_exam
NEW_FINISHES = ("satin", "blasted")
new_learn, new_exam = {f: in_set[f"{f}_learn"] for f in NEW_FINISHES}, {f: in_set[f"{f}_exam"] for f in NEW_FINISHES}
label = frames["label"].to_numpy()
is_defect = label != "good"  # what the lab said
class_of = np.array([CLASSES.index(k) if k in CLASSES else -1 for k in label])  # pitting has no class yet: -1
set_rows = {
    "library (learn)": is_learn,
    "audit, summer (choose)": is_choose,
    "crack file, summer": cracks_choose,
    "audit, autumn (exam)": is_exam,
    "crack file, autumn": cracks_exam,
    "satin finish, October": new_learn["satin"],
    "satin finish, Nov-Dec": new_exam["satin"],
    "blasted finish, October": new_learn["blasted"],
    "blasted finish, Nov-Dec": new_exam["blasted"],
}
sets_table = (
    pd.DataFrame({name: pd.Series(label[rows]).value_counts() for name, rows in set_rows.items()}).T.fillna(0).astype(int)
)
sets_table = sets_table.reindex(columns=["good", "scratch", "stain", "crack", "pit"], fill_value=0)
sets_table.insert(0, "from", [str(frames.loc[rows, "date"].min().date()) for rows in set_rows.values()])
sets_table.insert(1, "to", [str(frames.loc[rows, "date"].max().date()) for rows in set_rows.values()])
sets_table["share defective"] = 1 - sets_table["good"] / sets_table[["good", "scratch", "stain", "crack", "pit"]].sum(
    axis=1
)
display(sets_table.style.format({"share defective": "{:.1%}"}))
line_rate = float(hidden["defective"][(plates["date"] <= sim.LEARN_END).to_numpy()].mean())
library_rate, choose_rate = float(is_defect[is_learn].mean()), float(is_defect[is_choose].mean())
explain(
    "Three sets, split by time, and a library that does not look like the line",
    why="A model must be judged on plates made after the ones it learned from, because that is how it will be used. And the pictures available for learning are rarely a fair sample of production.",
    good="Learn on the past, choose settings on a later period, and open the last period once. Know how each set was collected.",
    bad="Shuffling all pictures before splitting. Plates of the same lot, even two pictures of the same plate, end up on both sides, and the score flatters the model.",
    here=f"The library ({int(is_learn.sum()):,} pictures, January to June) is what the lab had on file: {sim.SETS['library_rejects']:,} plates the inspectors had rejected and {sim.SETS['library'] - sim.SETS['library_rejects']:,} they had let through. "
    f"That is why {library_rate:.0%} of it is defective, while the line made {line_rate:.1%} defective plates in those months. The two audits are random samples of production, each plate examined by the lab: summer ({int(is_choose.sum()):,}) to "
    f"choose settings, autumn ({int(is_exam.sum()):,}) for the exam. A random sample holds too few cracks to measure anything ({int((label[is_choose] == 'crack').sum())} and {int((label[is_exam] == 'crack').sum())}), so the plant's "
    f"file of confirmed cracks is used as well: a cracked plate always comes back, either caught at the line or returned by the customer ({int(cracks_choose.sum())} in summer, {int(cracks_exam.sum())} in autumn).",
    plain="The model studies old plates, its settings are picked on summer plates, and it sits its exam on autumn plates. The study material has far more bad plates than real life, which must be remembered when setting the alarm level.",
)

# %%
# --- the flaws, found the way they would be found in a real project
dup_plates = frames.loc[duplicate, "plate_id"].to_numpy()
first_take = {int(p): i for i, p in enumerate(plate_of) if frames["take"].iat[i] == 0 and in_set["library"][i]}
dup_difference = float(
    np.mean(
        [
            np.abs(pictures[np.flatnonzero(duplicate)[k]].astype(float) - pictures[first_take[int(p)]].astype(float)).mean()
            for k, p in enumerate(dup_plates)
        ]
    )
)
sharpness = np.array(
    [cv2.Laplacian(img, cv2.CV_32F).var() for img in pictures]
)  # a blurred picture has weak second derivatives
blurred_truth = hidden["blur"][plate_of] > 0
blur_cut = float(np.quantile(sharpness[is_learn], 0.03))
flag_blur = sharpness < blur_cut
blur_found = vi.binary_scores(blurred_truth[is_learn], flag_blur[is_learn])
wrong_label = (label != true_kind) & ~in_set["crack_file"]
missed_by_lab = (label == "good") & true_defect
month = frames["date"].dt.to_period("M")
grey = pictures.reshape(len(pictures), -1).mean(1) / 255
audit_rows = is_learn | is_choose | is_exam
grey_by = (
    pd.DataFrame({"grey": grey[audit_rows], "line": line_f[audit_rows], "month": month[audit_rows].astype(str)})
    .groupby(["month", "line"])["grey"]
    .mean()
    .unstack()
)
fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.1))
for ln, colour in zip("ABC", (BLUE, GREEN, ORANGE)):
    axes[0].plot(range(len(grey_by)), grey_by[ln], marker="o", ms=3.5, color=colour, label=f"line {ln}")
axes[0].set_xticks(range(0, len(grey_by), 2), [m[5:] for m in grey_by.index[::2]])
axes[0].set_xlabel("month of 2026"), axes[0].set_ylabel("mean grey level of the pictures"), axes[0].set_title(
    "The lamp over line C dims from May"
), axes[0].legend(frameon=False, fontsize=8)
axes[1].hist(sharpness[is_learn & ~blurred_truth], bins=40, color=BLUE, alpha=0.8, label="sharp"), axes[1].hist(
    sharpness[is_learn & blurred_truth], bins=20, color=ORANGE, alpha=0.9, label="camera shook (simulator)"
)
axes[1].axvline(blur_cut, color=INK, ls="--", lw=1), axes[1].set_xlabel("sharpness (variance of the Laplacian)"), axes[
    1
].set_ylabel("pictures in the library"), axes[1].set_title("Blurred frames can be flagged"), axes[1].set_ylim(
    0, axes[1].get_ylim()[1] * 1.3
), axes[
    1
].legend(
    frameon=False, fontsize=8, loc="upper right"
)
seen_lib = hidden["seen"][plate_of]
bins = np.array([0.1, 0.25, 0.4, 0.6, 1.0, 5.0])
share_missed = [
    float(missed_by_lab[is_learn & true_defect & (seen_lib >= lo) & (seen_lib < hi)].mean())
    for lo, hi in zip(bins[:-1], bins[1:])
]
axes[2].bar(range(len(share_missed)), share_missed, color=AMBER)
axes[2].set_xticks(range(len(share_missed)), [f"{lo:g}-{hi:g}" for lo, hi in zip(bins[:-1], bins[1:])], fontsize=8), axes[
    2
].yaxis.set_major_formatter(pct_axis)
axes[2].set_xlabel("how visible the defect is (simulator's scale)"), axes[2].set_ylabel(
    "defects the lab filed as sound"
), axes[2].set_title("The labels miss the faint defects")
fig.tight_layout()
plt.show()
lamp_drop = float(1 - grey_by["C"].iloc[-1] / grey_by["C"].iloc[:4].mean())
explain(
    "Four flaws, each with its repair",
    why="Real pictures arrive with problems nobody announced. Each one found here would otherwise have biased a result further on.",
    good="Each flaw is counted, its effect is understood, and the repair is written into the pipeline so that it is applied the same way every time.",
    bad="Flaws discovered after the model is in production, as unexplained drops in performance.",
    here=f"(1) Duplicates: the camera fired twice on {int(duplicate.sum())} plates of the library. The two pictures differ by {dup_difference:.1f} grey levels of sensor noise, so comparing files finds nothing; the plate number does. One copy is kept, "
    f"otherwise the same plate could sit in two folds of a cross-validation. (2) Blur: {blurred_truth[is_learn].mean():.1%} of frames were taken while the camera shook. A sharpness measure flags the lowest 3%: it finds {blur_found['recall']:.0%} "
    f"of them with a precision of {blur_found['precision']:.0%}. They are kept for training (the line will produce them too) and counted separately in the exam. (3) Labels: the technician filed {missed_by_lab[is_learn].sum()} defective plates "
    f"of the library as sound, {missed_by_lab[is_learn].sum() / true_defect[is_learn].sum():.1%} of its defects, nearly all of them faint (right panel). Only the simulator knows this; the model will be taught, and judged, with these labels, "
    f"and chapter 15 measures what that does. (4) Light: the pictures of line C are {lamp_drop:.0%} darker in December than in spring. A network that has only seen bright pictures may not like dark ones; chapter 8 tests it.",
    plain="Some plates were photographed twice, some photos are blurred, some bad plates were filed as good, and one lamp is getting old. None of this is fatal if it is known in advance.",
    topics=["EDA"],
)

# %%
# --- from here on, pictures are numbers scaled with what the library alone says
MEAN, STD = float(pictures[is_learn].mean() / 255), float(pictures[is_learn].std() / 255)
X = train.tensor(pictures, MEAN, STD)  # every examined picture as a tensor; rows are selected with the masks above
print(
    f"grey level of the library: mean {MEAN:.3f}, spread {STD:.3f}; tensor {tuple(X.shape)}, {X.numel() * 4 / 1e6:.0f} MB"
)


# %% [markdown]
# ## 4 · How the plant runs today: OEE, capability, defect rate and the cost of waste
#
# No picture is needed for this chapter, only the plant's tables. It answers the questions a plant manager asks
# before paying for a camera: how good are the lines, where do defects come from, does the customer get what the
# contract promises, and what does poor quality cost today.

# %%
chapter("4 · Plant indicators")
by_line = shifts.groupby("line")[["planned_min", "run_min", "produced", "good"]].sum()
oee_table = pd.DataFrame(
    {ln: floor.oee(r.planned_min, r.run_min, r.produced, r.good, sim.IDEAL_CYCLE_MIN) for ln, r in by_line.iterrows()}
).T
total = shifts[["planned_min", "run_min", "produced", "good"]].sum()
oee_table.loc["plant"] = floor.oee(total.planned_min, total.run_min, total.produced, total.good, sim.IDEAL_CYCLE_MIN)
display(oee_table.style.format("{:.1%}"))
fig, ax = plt.subplots(figsize=(7.4, 2.9))
parts = ["availability", "performance", "quality", "OEE"]
for k, (ln, colour) in enumerate(zip("ABC", (BLUE, GREEN, ORANGE))):
    ax.bar(np.arange(4) + (k - 1) * 0.26, oee_table.loc[ln, parts], 0.25, color=colour, label=f"line {ln}")
ax.axhline(0.85, color=INK, ls="--", lw=1, label="85%: the usual 'world class' mark")
ax.set_xticks(
    range(4),
    ["availability\n(did it run?)", "performance\n(at full speed?)", "quality\n(good first time?)", "OEE\n(the product)"],
), ax.set_ylim(0.6, 1.07), ax.set_yticks(np.arange(0.6, 1.001, 0.05)), ax.yaxis.set_major_formatter(pct_axis), ax.legend(
    frameon=False, fontsize=8, ncol=4, loc="upper center"
)
plt.show()
worst_line = oee_table.loc[list("ABC"), "OEE"].idxmin()
worst_part = oee_table.loc[worst_line, parts[:3]].idxmin()
quality_is_best = bool(
    (oee_table.loc[list("ABC"), "quality"] >= oee_table.loc[list("ABC"), ["availability", "performance"]].max(axis=1)).all()
)
losses = (1 - oee_table.loc["plant", parts[:3]]).sort_values(ascending=False)
explain(
    "OEE: how much of the planned time made good plates at full speed",
    why="Overall equipment effectiveness multiplies three shares: of the time planned, how much the line ran (availability); while running, how close to the ideal pace (performance); of what it made, how much was good first time (quality). It says where the capacity goes before anyone argues about which machine to buy.",
    good="An OEE around 85% is the usual mark of a very good line. More useful than the level is the split: the smallest of the three factors is where to look first.",
    bad="A single plant-wide number that hides one bad line, or a quality factor computed after rework so that it looks better than the first pass was.",
    here=f"The plant runs at an OEE of {oee_table.loc['plant', 'OEE']:.1%}: availability {oee_table.loc['plant', 'availability']:.1%}, performance {oee_table.loc['plant', 'performance']:.1%}, quality {oee_table.loc['plant', 'quality']:.1%}. "
    f"Line {worst_line} is the weakest ({oee_table.loc[worst_line, 'OEE']:.1%}), and what it loses most is {worst_part}. {'Quality is the best of the three factors on every line' if quality_is_best else 'Quality is not the weakest factor'}, which sets expectations: a camera works on the quality factor, and the "
    f"quality factor here is the plates the inspector passed, false rejects included. Better inspection moves OEE by a point or two at most; stops and slow running cost more.",
    plain=f"Out of every 100 minutes the plant planned to run, about {100 * oee_table.loc['plant', 'OEE']:.0f} produced a good plate at full speed. The rest was lost, from the largest loss to the smallest, to {', '.join(losses.index)}.",
    topics=["OEE"],
)

# %%
# --- is the process able to hold the thickness the customer asks for?
LOW, HIGH = SPEC["thickness_low"], SPEC["thickness_high"]
cap_rows, checks = {}, {}
for ln in "ABC":
    x = plates.loc[plates["line"] == ln, "thickness"].to_numpy()
    cap_rows[ln] = floor.capability(x, LOW, HIGH)
    sample = np.random.default_rng(SEED).choice(
        x, 400, replace=False
    )  # with 70,000 values any test rejects; 400 is what a capability study uses
    weekly = plates[plates["line"] == ln].groupby("week")["thickness"].mean()
    checks[ln] = {
        "Shapiro-Wilk p (400 plates)": float(st.shapiro(sample).pvalue),
        "weekly means, spread (mm)": float(weekly.std()),
        "weekly means, trend (mm per week)": float(np.polyfit(np.arange(len(weekly)), weekly.to_numpy(), 1)[0]),
    }
cap_table = pd.DataFrame(cap_rows).T[["mean", "sigma", "Cp", "Cpk", "expected_out_ppm", "observed_out_ppm"]]
display(
    cap_table.style.format(
        {
            "mean": "{:.3f}",
            "sigma": "{:.4f}",
            "Cp": "{:.2f}",
            "Cpk": "{:.2f}",
            "expected_out_ppm": "{:,.0f}",
            "observed_out_ppm": "{:,.0f}",
        }
    )
)
display(
    pd.DataFrame(checks).T.style.format(
        {
            "Shapiro-Wilk p (400 plates)": "{:.2f}",
            "weekly means, spread (mm)": "{:.4f}",
            "weekly means, trend (mm per week)": "{:+.5f}",
        }
    )
)
fig, axes = plt.subplots(1, 3, figsize=(11.4, 2.7), sharey=True)
grid = np.linspace(1.86, 2.16, 300)
for ax, ln, colour in zip(axes, "ABC", (BLUE, GREEN, ORANGE)):
    x = plates.loc[plates["line"] == ln, "thickness"]
    ax.hist(x, bins=60, range=(1.86, 2.16), density=True, color=colour, alpha=0.75)
    ax.plot(grid, st.norm.pdf(grid, cap_rows[ln]["mean"], cap_rows[ln]["sigma"]), color=INK, lw=1)
    ax.axvline(LOW, color="crimson", ls="--", lw=1), ax.axvline(HIGH, color="crimson", ls="--", lw=1), ax.axvline(
        SPEC["thickness_target"], color=GREY, ls=":", lw=1
    )
    ax.set_title(f"Line {ln}: Cp {cap_rows[ln]['Cp']:.2f}, Cpk {cap_rows[ln]['Cpk']:.2f}", fontsize=9.5), ax.set_xlabel(
        "thickness (mm)"
    ), ax.set_yticks([])
plt.show()
not_normal = [ln for ln, v in checks.items() if v["Shapiro-Wilk p (400 plates)"] <= 0.05]
normal_text = (
    "all three Shapiro-Wilk p-values are above 0.05"
    if not not_normal
    else f"line {' and '.join(not_normal)} falls below 0.05 in the Shapiro-Wilk test while the plates found outside the tolerance match what a bell curve predicts (last two columns), so the indices are quoted with that caveat"
)
explain(
    "Cp and Cpk: does the process fit inside its tolerance?",
    why="The tolerance is what the customer accepts (1.90 to 2.10 mm). The process has its own natural spread, six standard deviations wide. Cp divides one by the other: could the process fit if it were centred? Cpk asks the same about the nearer limit only, so it also "
    "punishes a process that is off-centre. Both are honest only if the process is stable and its values follow a bell curve, so those two things are checked first.",
    good="Cp and Cpk both above 1.33 (the tolerance is a third wider than the process) and close to each other (the process is centred).",
    bad="Cpk below 1: the nearer limit is less than three standard deviations away and out-of-tolerance plates are routine. Cp fine but Cpk poor: the spread is fine, the aim is off, which is usually the cheaper thing to fix.",
    here=f"Checks: the weekly means do not drift (table) and for the bell curve, on a sample of 400 plates per line, {normal_text}. "
    f"Line A: Cp {cap_rows['A']['Cp']:.2f}, Cpk {cap_rows['A']['Cpk']:.2f}, capable. Line B: Cp {cap_rows['B']['Cp']:.2f} but Cpk {cap_rows['B']['Cpk']:.2f}: its spread is as good as A's, but it runs {1000 * (cap_rows['B']['mean'] - SPEC['thickness_target']):.0f} "
    f"thousandths of a millimetre thick, and {cap_rows['B']['observed_out_ppm']:,.0f} plates per million come out above the limit; re-centring the press would repair it. Line C: Cp {cap_rows['C']['Cp']:.2f}: it is centred but varies too much; "
    f"no adjustment of the aim can help, the machine itself needs work.",
    plain="Line A hits the thickness comfortably. Line B is accurate but aims too thick. Line C aims right but shakes. These are two different repairs, and the two numbers tell them apart.",
    topics=["Cp (process capability)", "Cpk (process capability, off-centre)"],
)

# %%
# --- thin plates crack: three ways of putting a number on it
second_half = (plates["date"] > sim.LEARN_END).to_numpy() & (
    plates["finish"] == "brushed"
).to_numpy()  # since July every cracked plate is on file
known_crack = np.zeros(len(plates), bool)
known_crack[frames.loc[(frames["label"] == "crack") & (frames["date"] > sim.LEARN_END), "plate_id"].to_numpy()] = True
thick_cracked, thick_sound = (
    plates.loc[second_half & known_crack, "thickness"].to_numpy(),
    plates.loc[second_half & ~known_crack, "thickness"].to_numpy(),
)
t_test = stats.two_means(thick_cracked, thick_sound, equal_var=False)
mw = stats.mann_whitney(thick_cracked, thick_sound)
THIN = 1.95
thin = (plates["thickness"] < THIN).to_numpy()
crack_table = pd.DataFrame(
    [
        [int((thin & known_crack & second_half).sum()), int((thin & ~known_crack & second_half).sum())],
        [int((~thin & known_crack & second_half).sum()), int((~thin & ~known_crack & second_half).sum())],
    ],
    index=[f"thinner than {THIN} mm", "not thinner"],
    columns=["cracked", "not cracked"],
)
odds, odds_lo, odds_hi, risk_ratio = stats.odds_ratio(crack_table)
risk_thin, risk_rest = (
    crack_table.iloc[0, 0] / crack_table.iloc[0].sum(),
    crack_table.iloc[1, 0] / crack_table.iloc[1].sum(),
)
display(crack_table)
t_test.show(
    "Cohen's d: how far apart are cracked and sound plates in thickness?",
    why="A difference of means says nothing until it is compared with the spread. Cohen's d is the difference divided by the standard deviation: 0.2 is small, 0.5 medium, 0.8 large. With 100,000 plates any difference is 'significant', so the size is what matters.",
    here=f"Cracked plates average {thick_cracked.mean():.3f} mm, the others {thick_sound.mean():.3f} mm ({len(thick_cracked)} cracked plates on file since July). The test used is Welch's, which does not assume equal spreads.",
    plain=f"Cracked plates are thinner than the rest by about {abs(t_test.effect):.1f} standard deviations. That is a {t_test.effect_size} difference, and it points at the press, not at the camera.",
    topics=["Cohen's d"],
)
thinner_share = (1 + abs(mw.effect)) / 2
explain(
    "Rank-biserial r: the same question without trusting the bell curve",
    why="The Mann-Whitney test compares ranks instead of values, so one odd plate cannot move it. Its effect size, the rank-biserial r, has a plain reading: take one cracked and one sound plate at random; r is how much more often the cracked one is the thinner "
    "of the two than the thicker. It runs from -1 to 1, and 0.1, 0.3 and 0.5 are the usual marks for small, medium and large.",
    good="The same direction and a similar size as Cohen's d: the finding does not depend on the bell-curve assumption.",
    bad="The two disagree: a few extreme plates were driving the difference of means.",
    here=f"Assumptions: plates are independent of each other and thickness can be ranked. Result: {mw.line()} The cracked plate is the thinner of the pair in {thinner_share:.0%} of the pairs. Cohen's d calls the shift {t_test.effect_size} and r calls it {mw.effect_size}: the same real shift, of modest size, read on two scales.",
    plain=f"Pick a cracked plate and a sound one at random: the cracked one is the thinner {thinner_share:.0%} of the time, where a coin would give 50%.",
    topics=["rank-biserial r"],
)
explain(
    "Odds ratio and relative risk: how much more often does a thin plate crack?",
    why="For a yes/no cause and a yes/no outcome, the 2 x 2 table is summarised in two ways. Relative risk divides the two rates: it is what people mean by 'three times as likely'. The odds ratio divides the two odds; it is what a logistic regression estimates "
    "and what a case-control study can measure. When the outcome is rare the two are almost equal; when it is common the odds ratio is the larger and must not be read as 'times as likely'.",
    good="An interval for the ratio that excludes 1, and a ratio large enough to justify acting on the cause.",
    bad="Quoting an odds ratio as a risk for a common outcome, or a ratio with no interval.",
    here=f"Since July, {risk_thin:.2%} of plates thinner than {THIN} mm cracked, against {risk_rest:.2%} of the others. Relative risk {risk_ratio:.1f}; odds ratio {odds:.1f} (95% interval {odds_lo:.1f} to {odds_hi:.1f}). Cracks are rare, so the two "
    f"ratios agree. Line C makes most of the thin plates (its Cp is the poor one): reducing its spread would remove cracks at the source, which no camera can do.",
    plain=f"A thin plate is about {risk_ratio:.0f} times as likely to crack as a normal one. The camera can catch cracks; fixing line C would prevent them.",
    topics=["odds ratio and relative risk"],
)

# %%
# --- the lamp, measured: how much of the variation in grey level is explained by the line?
autumn = is_exam & brushed_f
grey_groups = {f"line {ln}": grey[autumn & (line_f == ln)] for ln in "ABC"}
lamp_test = groups.anova(grey_groups)
lamp_welch = groups.welch_anova(grey_groups)  # the same question without assuming that the three lines have the same spread
spread_ratio = max(v.var() for v in grey_groups.values()) / min(v.var() for v in grey_groups.values())
explain(
    "Eta squared: how much of the grey level is the line?",
    why="When more than two groups are compared, the effect size is the share of the total variation that the grouping explains: eta squared, between 0 and 1. Here the groups are the three lines and the measure is the mean grey level of each picture in the autumn "
    "audit. The classical test (one-way ANOVA) assumes the groups have the same spread; when they do not, Welch's version is the one to read.",
    good="For a nuisance like lighting, a small eta squared: the pictures look alike whichever line took them.",
    bad="A large one: the picture carries the signature of the line, and a network can learn 'this is line C' instead of 'this is a defect'.",
    here=f"Mean grey level in autumn: {', '.join(f'{k} {v.mean():.3f}' for k, v in grey_groups.items())}. The spreads differ (the largest variance is {spread_ratio:.1f} times the smallest), so the p-value is taken from Welch's ANOVA: "
    f"{stats.fmt_p(lamp_welch.p)}. Eta squared is {lamp_test.effect:.2f} ({lamp_test.effect_size}): most of the variation in brightness between pictures is the line.",
    plain=f"In autumn, {lamp_test.effect:.0%} of the differences in brightness between pictures come from which line took them. A human does not notice; a network might.",
    topics=["eta squared"],
)

# %%
# --- the defect rate, week by week: when did line B change?
weekly = plates.groupby(["week", "line"]).agg(made=("plate_id", "size"), rejected=("rejected", "sum")).reset_index()
b_weeks = weekly[weekly["line"] == "B"].reset_index(drop=True)
baseline_weeks = (b_weeks["week"] <= sim.LEARN_END).to_numpy()
chart_b = floor.p_chart(b_weeks["rejected"], b_weeks["made"], baseline_weeks)
out_weeks = b_weeks.loc[chart_b["out"], "week"]
early_rings = out_weeks[out_weeks < EVENTS["roller"]["start"] - pd.Timedelta(days=6)]
late_weeks = b_weeks.loc[b_weeks["week"] >= EVENTS["roller"]["start"], "week"]
late_rings = out_weeks[out_weeks >= EVENTS["roller"]["start"]]
ring_roller = (
    late_rings.min() + pd.Timedelta(days=6) if len(late_rings) else None
)  # a week's rate is known when the week ends
bad_lots = set(hidden["bad_coil"].index[hidden["bad_coil"].to_numpy()])
coil_weeks = set(plates.loc[plates["lot"].isin(bad_lots) & (plates["line"] == "B"), "week"])
early_from_coils = int(sum(w in coil_weeks for w in early_rings))
fig, ax = plt.subplots(figsize=(9.6, 2.9))
for ln, colour in zip("ABC", (BLUE, GREEN, ORANGE)):
    part = weekly[weekly["line"] == ln]
    ax.plot(part["week"], part["rejected"] / part["made"], color=colour, lw=1.4, label=f"line {ln}")
ax.plot(b_weeks["week"], chart_b["upper"], color=GREEN, ls="--", lw=0.9, label="upper limit, line B")
ax.axvline(EVENTS["roller"]["start"], color=INK, ls=":", lw=1), ax.annotate(
    "roller worn",
    (EVENTS["roller"]["start"], ax.get_ylim()[1] * 0.97),
    xytext=(5, 0),
    textcoords="offset points",
    fontsize=8,
    va="top",
)
ax.yaxis.set_major_formatter(pct_axis), ax.set_ylabel("plates rejected by the inspector"), ax.legend(
    frameon=False, fontsize=8, ncol=4, loc="upper left"
)
plt.show()
after = (plates["date"] >= EVENTS["roller"]["start"]).to_numpy()
by_line_after = pd.crosstab(
    plates.loc[after, "line"], plates.loc[after, "rejected"].map({True: "rejected", False: "passed"})
)
line_test = stats.chi2_independence(by_line_after)
before_b, after_b = float(plates.loc[~after & (plates["line"] == "B"), "rejected"].mean()), float(
    plates.loc[after & (plates["line"] == "B"), "rejected"].mean()
)
explain(
    "Defect rate on a control chart",
    why="The defect rate is the share of plates rejected. It moves from week to week by chance alone, so the question is never 'did it go up' but 'did it go up by more than chance allows'. A p-chart draws that allowance: three standard errors above the usual rate, "
    "for the number of plates made that week.",
    good="Points inside the limits: the process is doing what it always does, and reacting to them would only add noise. A point outside is a signal to look for a cause that week.",
    bad="No chart: a problem is noticed when the customer complains. Or limits recomputed every week from recent data, which lets a slow deterioration move the limits with it.",
    here=f"The limits of line B are set on January to June. Its reject rate went from {before_b:.1%} to {after_b:.1%} when a roller wore out on {day_text(EVENTS['roller']['start'])}; from that week on the chart is out of its limits in {len(late_rings)} weeks of {len(late_weeks)}, "
    f"the first known on {day_text(ring_roller) if ring_roller is not None else 'no date'}. It had rung {len(early_rings)} times earlier in the year, single weeks, {early_from_coils} of them while a bad coil was being processed (the simulator's knowledge): "
    f"defects come in clusters, which makes isolated alarms more frequent than the binomial limits assume. One week out is a question; every week out is an answer. The chart says that something changed and when. It does not say what: the inspector's record has no place for where the scratch is. Chapter 11 finds the roller from the pictures.",
    plain=f"Line B went from rejecting {before_b:.0%} of its plates to {after_b:.0%} in mid-August. A simple chart shows it within a week. Why it happened is not in the numbers the plant keeps today.",
    topics=["defect rate"],
)
rate_by_line = ", ".join(f"line {ln} {by_line_after.loc[ln, 'rejected'] / by_line_after.loc[ln].sum():.1%}" for ln in "ABC")
explain(
    "Chi-square and Cramér's V: does the reject rate depend on the line?",
    why="The chi-square test asks whether two classifications are independent, here the line and the inspector's verdict since mid-August. With 85,000 plates it will find any difference, so the strength is read from Cramér's V, which runs from 0 (no link) to 1 "
    "(the line decides everything); 0.1, 0.3 and 0.5 are the usual marks for small, medium and large.",
    good="A p-value below 0.05 and a V large enough to matter for the decision at hand.",
    bad="Reading a tiny p-value as a strong link. The p-value measures how sure we are that the link is not zero, not how big it is.",
    here=f"Assumptions: each plate counted once; every expected count is at least 5 (the smallest is {line_test.assumptions[0][2].split('is ')[-1].rstrip(')')}). Result: {line_test.line()} Rejected since {day_text(EVENTS['roller']['start'])}: {rate_by_line}. "
    f"The link is certain and, on V's scale, {line_test.effect_size}: knowing the line barely helps to guess the verdict of one plate, because most plates of every line pass.",
    plain="The line a plate comes from does change its chance of being rejected, but most plates of every line are fine, so the link looks weak on a 0-to-1 scale. A weak link on a rate of a few percent can still be a large bill: line B's rate has doubled.",
    topics=["Cramér's V"],
)

# %%
# --- does the customer get what the contract promises?
claim_tests = {
    row.quarter: floor.exact_binomial(row.defective, row.checked, SPEC["outgoing_defect_rate"])
    for row in claims.itertuples()
}
claim_table = pd.DataFrame(
    {
        q: {
            "checked": int(claims.set_index("quarter").loc[q, "checked"]),
            "defective": int(r.statistic),
            "rate": r.extra["rate"],
            "95% interval, low": r.ci[0],
            "95% interval, high": r.ci[1],
            "p (rate above 1%)": r.p,
            "p, normal approximation": r.extra["normal_approx_p"],
            "Cohen's h": r.effect,
        }
        for q, r in claim_tests.items()
    }
).T
display(
    claim_table.style.format(
        {
            "checked": "{:.0f}",
            "defective": "{:.0f}",
            "rate": "{:.2%}",
            "95% interval, low": "{:.2%}",
            "95% interval, high": "{:.2%}",
            "p (rate above 1%)": "{:.4f}",
            "p, normal approximation": "{:.4f}",
            "Cohen's h": "{:.3f}",
        }
    )
)
sent_all = ~plates["rejected"].to_numpy() & (plates["finish"] == "brushed").to_numpy()
true_outgoing = (
    pd.Series(hidden["defective"][sent_all])
    .groupby(plates.loc[sent_all, "date"].dt.to_period("Q").astype(str).to_numpy())
    .mean()
)
first_q, last_q = claims["quarter"].iloc[0], claims["quarter"].iloc[-1]
first_alarm = next((q for q, r in claim_tests.items() if r.p < 0.05), None)
approx_differs = [q for q, r in claim_tests.items() if (r.p < 0.05) != (r.extra["normal_approx_p"] < 0.05)]
approx_text = (
    "The normal approximation reaches the same verdicts here, with p-values that are too small."
    if not approx_differs
    else f"The normal approximation would have declared a breach in {' and '.join(approx_differs)} (p {claim_tests[approx_differs[0]].extra['normal_approx_p']:.3f}) where the exact test does not (p {claim_tests[approx_differs[0]].p:.3f}): "
    f"with 15 defective plates expected, the shortcut is not safe."
)
claim_tests[last_q].show(
    "Exact binomial test: is the rate of defective plates received above 1%?",
    why=f"The customer checks 1,500 plates each quarter and counts the defective ones. The contract says at most 1%. Finding 1.4% in a sample does not prove a breach: a line running at exactly 1% would give 21 or more defective plates in 1,500 about once in "
    f"{1 / st.binom.sf(20, 1500, 0.01):.0f} samples. The exact binomial test computes that chance from the binomial law itself, with no bell-curve shortcut, which is the safe choice when the expected count is small (15 here).",
    good="A p-value above 0.05: the sample is compatible with the contract. Read it with the interval: 'compatible with 1%' is not 'proved below 1%'.",
    bad="A p-value below 0.05: the rate is above the limit beyond what sampling explains. Or a conclusion drawn from the rate alone, without the test.",
    here=f"The table has all four quarters; the card shows {last_q}. In {first_q} the sample ({int(claim_tests[first_q].statistic)} defective) is compatible with the contract, yet the simulator knows the true rate sent was already {true_outgoing[first_q]:.2%}: "
    f"a sample of 1,500 cannot tell 1.2% from 1.0%. The first quarter in which the test rejects is {first_alarm if first_alarm else 'none'}. By {last_q} the rate found is {claim_tests[last_q].extra['rate']:.1%}, {claim_tests[last_q].extra['rate'] / SPEC['outgoing_defect_rate']:.1f} "
    f"times the limit. Cohen's h, the usual effect size for two proportions, rates even that as {claim_tests[last_q].effect_size}, because on its scale all rates of a few percent are close together; for a contract the ratio to the limit is the number that matters. "
    f"{approx_text}",
    plain=f"The customer has been receiving more bad plates than the contract allows all year, but its sample could prove it only from {first_alarm[-2:] if first_alarm else 'no quarter'} on. A person at the end of the line is not enough.",
    topics=["exact binomial test"],
)

# %%
# --- what poor quality costs today
rejected_year, sound_rejected = int(plates["rejected"].sum()), int(
    (plates["rejected"].to_numpy() & ~hidden["defective"]).sum()
)
escaped = ~plates["rejected"].to_numpy() & hidden["defective"]
escape_cost_true = float(np.where(hidden["kind"][escaped] == "crack", COST["escape_crack"], COST["escape"]).sum())
escaped_estimate = float(
    sum(
        r.extra["rate"] * (sent_all & (plates["date"].dt.to_period("Q").astype(str) == q).to_numpy()).sum()
        for q, r in claim_tests.items()
    )
)  # what the plant can estimate: the customer's rate times what was sent
waste_today = {
    "scrap: every rejected plate": rejected_year * COST["scrap"],
    "escapes: defective plates the customer received (estimated from its samples)": escaped_estimate * COST["escape"],
    "inspection: two people per line and shift": year_plates * COST["inspector_per_plate"],
}
waste_table = pd.DataFrame({"per year": waste_today})
waste_table.loc["total"] = waste_table["per year"].sum()
waste_table["per 1,000 plates"] = waste_table["per year"] / year_plates * 1000
display(waste_table.style.format("${:,.0f}"))
explain(
    "The cost of waste today",
    why="This is the bill the project is measured against. It has three lines: what is thrown away, what reaches the customer, and what it costs to look. The plant sees the first and the third in its accounts; the second it can only estimate from the customer's samples.",
    good="A bill in which no line dominates by accident, and whose assumptions (the price of an escape above all) are written down so that they can be varied later.",
    bad="Counting only scrap. Scrap is the visible part; a plant that 'reduces waste' by rejecting less simply moves the cost to the customer.",
    here=f"Scrap: {rejected_year:,} plates rejected, {usd(waste_today['scrap: every rejected plate'])}. Today everything rejected is scrapped, small scratches included, and the simulator knows that {sound_rejected:,} of the rejected plates were sound. "
    f"Escapes: about {escaped_estimate:,.0f} defective plates sent, {usd(escaped_estimate * COST['escape'])} at {usd(COST['escape'])} each (the simulator's own count, with cracks at their higher price, is {usd(escape_cost_true)}). Inspection: "
    f"{usd(year_plates * COST['inspector_per_plate'])}. Total about {usd(waste_table.loc['total', 'per year'])} a year, {usd(waste_table.loc['total', 'per 1,000 plates'])} per thousand plates. {'Escapes are the largest line, and they are the one the plant does not see.' if waste_table['per year'].iloc[:3].idxmax().startswith('escapes') else 'The three lines are of the same order.'}",
    plain=f"Bad quality costs the plant roughly {usd(round(waste_table.loc['total', 'per year'], -4))} a year. The biggest part is not what goes in the scrap bin; it is the bad plates that customers receive.",
    topics=["cost of waste"],
)


# %% [markdown]
# ## 5 · Before any network: a baseline, and the benchmark to beat
#
# Two reference points are fixed before the first network is trained. The **baseline** is the simplest thing that
# could work: classical image processing, a dozen measurements per picture and a logistic regression. The
# **benchmark** is what the plant has today: the inspector. A network that does not beat the first is not worth its
# complexity; one that does not beat the second is not worth buying.

# %%
chapter("5 · Baseline and benchmark")
rows_classic = np.flatnonzero(is_learn | is_choose | is_exam | in_set["crack_file"])
F = pd.DataFrame(np.nan, index=range(len(frames)), columns=feat.NAMES)
F.iloc[rows_classic] = feat.table(pictures[rows_classic]).to_numpy()
squash = lambda table: np.sign(table) * np.log1p(
    np.abs(table)
)  # noqa: E731  (the counts have long tails; the logarithm tames them)
show_source(feat.residual)
k = example(is_learn & (label == "scratch") & visible, 1, 21)[0]
res = feat.residual(pictures[k])
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5))
for ax, img, title, kw in zip(
    axes,
    (pictures[k], res, feat.rough_mask(pictures[k])),
    ("the picture", "minus its horizontal average", "pixels that stand out"),
    ({"cmap": "gray", "vmin": 0, "vmax": 255}, {"cmap": "RdBu_r", "vmin": -8, "vmax": 8}, {"cmap": "gray_r"}),
):
    ax.imshow(img, interpolation="nearest", **kw), ax.set_title(title, fontsize=9), ax.axis("off")
fig.tight_layout()
plt.show()
display(F[is_learn].groupby(label[is_learn]).median().T.style.format("{:.3g}"))


# %%
def at_false_reject_rate(score, truth, rate):
    """The alarm level at which `rate` of the sound plates would be rejected."""
    return float(np.quantile(score[~truth], 1 - rate))


def verdicts(truth, said):
    return vi.binary_scores(truth, said)


inspector_said = plates["rejected"].to_numpy()[plate_of]
bench = verdicts(is_defect[is_choose], inspector_said[is_choose])
inspector_false_reject = 1 - bench["specificity"]
one_number = F["strongest odd pixel"].to_numpy()
baseline = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(squash(F[is_learn]), is_defect[is_learn])
score_baseline = np.full(len(frames), np.nan)
score_baseline[rows_classic] = baseline.predict_proba(squash(F.iloc[rows_classic]))[:, 1]
cut_baseline = at_false_reject_rate(score_baseline[is_choose], is_defect[is_choose], inspector_false_reject)
base = verdicts(is_defect[is_choose], score_baseline[is_choose] >= cut_baseline)
cut_one = at_false_reject_rate(one_number[is_choose], is_defect[is_choose], inspector_false_reject)
one = verdicts(is_defect[is_choose], one_number[is_choose] >= cut_one)
ladder = pd.DataFrame(
    {
        "one measurement with a threshold": one,
        "baseline: 12 measurements, logistic regression": base,
        "benchmark: the inspector": bench,
    }
).T[["recall", "specificity", "precision", "F1", "TP", "FP", "FN", "TN"]]
ladder.insert(
    0,
    "AUC",
    [
        roc_auc_score(is_defect[is_choose], one_number[is_choose]),
        roc_auc_score(is_defect[is_choose], score_baseline[is_choose]),
        np.nan,
    ],
)
display(
    ladder.style.format(
        {
            "AUC": "{:.3f}",
            "recall": "{:.1%}",
            "specificity": "{:.1%}",
            "precision": "{:.1%}",
            "F1": "{:.3f}",
            "TP": "{:.0f}",
            "FP": "{:.0f}",
            "FN": "{:.0f}",
            "TN": "{:.0f}",
        },
        na_rep="-",
    )
)
fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.1), gridspec_kw={"width_ratios": [1.25, 1, 1]})
for name, score, colour in (("one measurement", one_number, GREY), ("baseline", score_baseline, BLUE)):
    fpr, tpr, _ = roc_curve(is_defect[is_choose], score[is_choose])
    axes[0].plot(fpr, tpr, color=colour, label=name)
axes[0].scatter([inspector_false_reject], [bench["recall"]], color=ORANGE, zorder=5, s=45, label="the inspector")
axes[0].set_xlim(0, 0.1), axes[0].set_ylim(0, 1), axes[0].xaxis.set_major_formatter(pct_axis), axes[
    0
].yaxis.set_major_formatter(pct_axis)
axes[0].set_xlabel("sound plates rejected (1 - specificity)"), axes[0].set_ylabel("defective plates caught (recall)"), axes[
    0
].legend(frameon=False, fontsize=8, loc="lower right"), axes[0].set_title("Summer audit", fontsize=9.5)
vi_confusion = lambda ax, s, title: (
    viz.confusion(ax, np.array([[s["TN"], s["FP"]], [s["FN"], s["TP"]]]), labels=("sound", "defective")),
    ax.set_title(title, fontsize=9.5),
)  # noqa: E731
vi_confusion(axes[1], bench, "The inspector"), vi_confusion(axes[2], base, "Baseline, same false rejects")
fig.tight_layout()
plt.show()
guide(
    pd.DataFrame(
        {
            "score": ["recall", "specificity", "precision", "F1"],
            "question it answers": [
                "of the defective plates, how many were rejected?",
                "of the sound plates, how many were let through?",
                "of the plates rejected, how many were really defective?",
                "one number for precision and recall together (their harmonic mean)",
            ],
            "who cares": [
                "the customer: 1 - recall is what escapes",
                "the scrap bin: 1 - specificity is sound plates thrown away",
                "whoever re-checks the rejects",
                "nobody in particular; useful to compare models at a glance",
            ],
            "the inspector, summer audit": [
                f"{bench['recall']:.1%}",
                f"{bench['specificity']:.1%}",
                f"{bench['precision']:.1%}",
                f"{bench['F1']:.3f}",
            ],
        }
    )
)
explain(
    "Baseline and benchmark",
    why="A baseline is the cheapest method that could do the job; it tells how hard the problem is and what the fancy model must justify. A benchmark is an outside reference, here the process the plant already has. They are fixed first, on the same plates, so that "
    "no later choice can be tuned to make them look bad.",
    good="The model beats the baseline by more than chance, and beats the benchmark by enough to pay for itself.",
    bad="Reporting '97% accuracy' alone. With 95% sound plates that says almost nothing; and with no benchmark nobody knows whether the plant gains anything.",
    here=f"On the summer audit ({int(is_choose.sum()):,} plates, {int(is_defect[is_choose].sum())} defective) the inspector catches {bench['recall']:.1%} of the defective plates and rejects {inspector_false_reject:.1%} of the sound ones. Every method below is "
    f"compared at that same rate of false rejects. One measurement with a threshold catches {one['recall']:.1%}; the baseline, a logistic regression on twelve measurements, {base['recall']:.1%}. Classical image processing is "
    f"{'below' if base['recall'] < bench['recall'] else 'level with or above'} the human eye here: averaging along the brushing removes the streaks, but it also removes any scratch that runs along them, and soft stains barely stand out. "
    f"The numbers to beat are {base['recall']:.1%} (baseline) and {bench['recall']:.1%} (benchmark).",
    plain=f"Today's inspector catches about {round(10 * bench['recall'])} bad plates in 10. Old-fashioned image processing catches about {round(10 * base['recall'])} in 10 for the same number of good plates thrown away. A network must beat both.",
    topics=["baseline", "benchmark"],
)


# %% [markdown]
# ## 6 · Inside a neural network, part one: from one neuron to backpropagation
#
# The next two chapters open the box before using it. Everything here is small enough to compute by hand, and the
# code is plain NumPy (`mlkit/deep.py`), checked against PyTorch in the tests at the end. The examples use the
# hand-made measurements of chapter 5 as inputs, because two numbers can be drawn on a page and 4,096 pixels cannot.

# %%
chapter("6 · Inside a network: neuron to backpropagation")
rng6 = np.random.default_rng(SEED)
balanced = np.r_[
    rng6.choice(np.flatnonzero(is_learn & is_defect), 800, replace=False),
    rng6.choice(np.flatnonzero(is_learn & ~is_defect), 800, replace=False),
]
two = ["strongest odd pixel", "largest odd patch"]
raw2 = squash(F.loc[balanced, two]).to_numpy()
mu2, sd2 = raw2.mean(0), raw2.std(0)
x2, y2 = (raw2 - mu2) / sd2, is_defect[balanced].astype(float)
weights, bias = np.zeros(2), 0.0
for _ in range(400):  # gradient descent, written out: guess, measure the error, move every weight a little against it
    guess = deep.neuron(x2, weights, bias)
    weights -= 0.5 * (x2.T @ (guess - y2)) / len(y2)
    bias -= 0.5 * float((guess - y2).mean())
neuron_right = float(((deep.neuron(x2, weights, bias) > 0.5) == y2).mean())
fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.4))
shown = rng6.choice(len(x2), 500, replace=False)
line_x = np.array([-2.5, 3.5])
for ax, shifts_, title in (
    (axes[0], (0.0,), "One neuron draws one straight line"),
    (axes[1], (-1.5, 0.0, 1.5), "The bias moves the line, the weights turn it"),
):
    ax.scatter(x2[shown, 0], x2[shown, 1], c=np.where(y2[shown] == 1, ORANGE, BLUE), s=7, alpha=0.7, linewidths=0)
    for shift, style in zip(shifts_, ("-",) if len(shifts_) == 1 else (":", "-", "--")):
        ax.plot(
            line_x,
            -(weights[0] * line_x + bias + shift) / weights[1],
            color=INK,
            ls=style,
            lw=1.3,
            label=f"bias {bias + shift:+.1f}",
        )
    ax.set_xlim(-2.5, 3.5), ax.set_ylim(-2.5, 3.5), ax.set_xlabel(f"{two[0]} (standardised)"), ax.set_ylabel(
        f"{two[1]} (standardised)"
    ), ax.set_title(title, fontsize=9.5)
axes[1].legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
fig.tight_layout()
plt.show()
bias_effect = {shift: vi.binary_scores(y2 == 1, deep.neuron(x2, weights, bias + shift) > 0.5) for shift in (-1.5, 0.0, 1.5)}
explain(
    "A neuron, its weights and its bias",
    why="A neuron is the unit every network is made of. It multiplies each input by a weight, adds the results, adds one more number called the bias, and squeezes the total between 0 and 1. The weights say how much each input counts and in which direction; "
    "the bias says how much evidence is needed before the neuron answers yes.",
    good="For a problem that one straight line can solve, a single neuron is the whole model, and it is exactly a logistic regression.",
    bad="Expecting one neuron to solve a problem whose answer is not on one side of a line (next card).",
    here=f"Two inputs, on 1,600 library plates, half of them defective. After 400 small corrections the neuron has weights {weights[0]:+.2f} and {weights[1]:+.2f} and bias {bias:+.2f}: both measurements push towards 'defective', and it is right on "
    f"{neuron_right:.1%} of the plates. Its frontier is the straight line where the weighted sum is zero (left). Changing only the bias slides that line without turning it (right): with the bias lowered by 1.5 it catches "
    f"{bias_effect[-1.5]['recall']:.0%} of the defective plates and lets {bias_effect[-1.5]['specificity']:.0%} of the sound ones pass; raised by 1.5, {bias_effect[1.5]['recall']:.0%} and {bias_effect[1.5]['specificity']:.0%}. "
    f"The bias is the neuron's own alarm level.",
    plain="A neuron is a weighted vote. The weights decide whose opinion counts; the bias decides how easily it says yes.",
    topics=["neuron", "weights", "bias term"],
)

# %%
# --- a problem one neuron cannot solve: a plate is out of tolerance when it is too thin OR too thick
thickness_all = plates["thickness"].to_numpy()
outside = np.flatnonzero((thickness_all < SPEC["thickness_low"]) | (thickness_all > SPEC["thickness_high"]))
inside = rng6.choice(
    np.flatnonzero((thickness_all >= SPEC["thickness_low"]) & (thickness_all <= SPEC["thickness_high"])),
    len(outside),
    replace=False,
)
tol_rows = np.r_[outside, inside]
minute = (
    (plates["time"].dt.hour * 60 + plates["time"].dt.minute).to_numpy()[tol_rows].astype(float)
)  # an input that has nothing to do with the answer, on purpose
xb = np.c_[(thickness_all[tol_rows] - SPEC["thickness_target"]) / 0.05, (minute - minute.mean()) / minute.std()]
yb = np.r_[np.ones(len(outside)), np.zeros(len(inside))].astype(int)


class OneNeuron:
    """A single neuron with the interface the drawing helper expects."""

    def __init__(self, x, y, steps=600, rate=0.5):
        self.w, self.b = np.zeros(x.shape[1]), 0.0
        for _ in range(steps):
            g = deep.neuron(x, self.w, self.b) - y
            self.w -= rate * (x.T @ g) / len(y)
            self.b -= rate * float(g.mean())

    def predict(self, x):
        return (deep.neuron(x, self.w, self.b) > 0.5).astype(int)


lonely = OneNeuron(xb, yb)
hidden_net = deep.TinyNet(2, 6, 2, activation="ReLU", init="He", seed=SEED)
hidden_net.fit(xb, yb, deep.Adam(0.02), epochs=60, seed=SEED)
lonely_right, hidden_right = float((lonely.predict(xb) == yb).mean()), float((hidden_net.predict(xb) == yb).mean())
fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.5))
viz.boundary(axes[0], lonely, xb, yb, f"One neuron: right on {lonely_right:.0%}", show=450, seed=1)
viz.boundary(axes[1], hidden_net, xb, yb, f"A hidden layer of 6 neurons: right on {hidden_right:.0%}", show=450, seed=1)
for ax in axes:
    ax.set_xlabel("thickness  (0 = target; -2 and +2 = the tolerance limits)", fontsize=8), ax.set_ylabel(
        "time of day (irrelevant on purpose)", fontsize=8
    )
fig.tight_layout()
plt.show()
too_thick_share = float((thickness_all[outside] > SPEC["thickness_high"]).mean())
explain(
    "A hidden layer",
    why="Put several neurons side by side, feed all of them the same inputs, and feed their outputs to one more neuron: that middle row is a hidden layer. Each hidden neuron draws its own line; the last neuron combines them. The combination can enclose a region "
    "that no single line can.",
    good="The hidden layer solves a problem a single neuron cannot, with few neurons.",
    bad="Adding layers to a problem a line already solves: more weights to fit, nothing gained.",
    here=f"A question with a known answer, chosen for that reason: is the plate outside its thickness tolerance? All {len(outside):,} plates of the year that are outside ({too_thick_share:.0%} of them too thick, the rest too thin) and as many that are inside. "
    f"Nobody needs a network for this rule; the point is to watch what each model can express. One neuron can draw one line: whichever side it guards, it is wrong on the other, and it ends {'no better than a coin' if lonely_right < 0.6 else 'well short of the rule'}, right on {lonely_right:.1%}. "
    f"Six hidden neurons draw two cuts and are right on {hidden_right:.1%}. Both ignore the time of day, which carries no information.",
    plain="One neuron can only say 'beyond this line is bad'. Several neurons together can say 'bad if too thin or too thick'. That is all a hidden layer is.",
    topics=["hidden layer"],
)

# %%
# --- activation functions: what each neuron does to its weighted sum
z = np.linspace(-5, 5, 300)
fig, axes = plt.subplots(1, 3, figsize=(11.2, 2.9))
for name, colour in (("ReLU", BLUE), ("sigmoid", ORANGE), ("tanh", GREEN)):
    f, slope = deep.ACTIVATION[name]
    axes[0].plot(z, f(z), color=colour, label=name), axes[1].plot(z, slope(z), color=colour, label=name)
axes[0].set_ylim(-1.2, 3), axes[0].set_title("The function", fontsize=9.5), axes[0].set_xlabel(
    "weighted sum going in"
), axes[0].legend(frameon=False, fontsize=8)
axes[1].set_title("Its slope: what a correction is multiplied by", fontsize=9.5), axes[1].set_xlabel(
    "weighted sum going in"
)
rows12 = np.r_[
    rng6.choice(np.flatnonzero(is_learn & is_defect), 1200, replace=False),
    rng6.choice(np.flatnonzero(is_learn & ~is_defect), 1200, replace=False),
]
raw12 = squash(F.loc[rows12]).to_numpy()
mu12, sd12 = raw12.mean(0), raw12.std(0)
x12, y12 = (raw12 - mu12) / sd12, is_defect[rows12].astype(int)
activation_runs = {}
for name, colour in (("ReLU", BLUE), ("sigmoid", ORANGE), ("tanh", GREEN)):
    net = deep.TinyNet(12, 16, 2, activation=name, init="He" if name == "ReLU" else "Xavier", seed=SEED)
    activation_runs[name] = net.fit(x12, y12, deep.SGD(0.1), epochs=25, seed=SEED)
    axes[2].plot(range(1, 26), activation_runs[name], color=colour, label=name)
axes[2].set_title("Same small network, same training, three activations", fontsize=9.5), axes[2].set_xlabel(
    "pass over the training plates"
), axes[2].set_ylabel("loss"), axes[2].legend(frameon=False, fontsize=8)
fig.tight_layout()
plt.show()
best_activation, worst_activation = min(activation_runs, key=lambda k: activation_runs[k][-1]), max(
    activation_runs, key=lambda k: activation_runs[k][-1]
)
explain(
    "Activation functions: ReLU, sigmoid, tanh",
    why="Without something non-linear between layers, ten layers collapse into one: a weighted sum of weighted sums is still a weighted sum. The activation function is that something. Sigmoid squeezes into 0 to 1, tanh into -1 to 1, ReLU keeps positive values "
    "and replaces negative ones by zero. What matters for training is the slope (middle panel), because every correction sent backwards through a neuron is multiplied by it.",
    good="A slope that stays near 1 where the neuron is active, so corrections pass through many layers undiminished: that is ReLU's strength and the reason it is the default in hidden layers.",
    bad="Sigmoid's slope never exceeds 0.25 and is almost zero for large inputs: stack ten of them and the correction reaching the first layer is multiplied by 0.25 ten times (chapter 7 shows it happening).",
    here=f"Twelve inputs, sixteen hidden neurons, 25 passes of plain gradient descent, only the activation changed. Final loss: {', '.join(f'{k} {v[-1]:.3f}' for k, v in activation_runs.items())}. {best_activation} learns fastest here and "
    f"{worst_activation} slowest. With one hidden layer the gap is modest; it becomes decisive with depth. Sigmoid keeps one job nobody disputes: at the very end of a network that must output a probability for a yes/no question.",
    plain="The activation is the bend in each neuron. ReLU, the simplest ('negative becomes zero'), is the one that lets deep networks learn, and it is what the rest of this notebook uses.",
    topics=["ReLU activation", "sigmoid activation", "tanh activation"],
)

# %%
# --- softmax: from four scores to four probabilities
rows4 = np.r_[
    tuple(
        rng6.choice(np.flatnonzero(is_learn & (label == k)), min(600, int((is_learn & (label == k)).sum())), replace=False)
        for k in CLASSES
    )
]
x4 = (squash(F.loc[rows4]).to_numpy() - mu12) / sd12
y4 = class_of[rows4]
four = deep.TinyNet(12, 16, 4, activation="ReLU", init="He", seed=SEED)
four.fit(x4, y4, deep.Adam(0.01), epochs=40, seed=SEED)
four_right = float((four.predict(x4) == y4).mean())
one_plate = int(np.flatnonzero(y4 == 3)[4])  # a cracked plate
four.forward(x4[[one_plate]])
scores = (four.h @ four.p["W2"] + four.p["b2"])[0]
soft_table = pd.DataFrame(
    {
        "score": scores,
        "exp(score)": np.exp(scores),
        "softmax": deep.softmax(scores),
        "temperature 0.5": deep.softmax(scores, 0.5),
        "temperature 3": deep.softmax(scores, 3.0),
    },
    index=CLASSES,
)
soft_table.loc["sum"] = soft_table.sum()
display(soft_table.style.format("{:.3f}"))
plate_loss = float(-np.log(deep.softmax(scores)[3]))
explain(
    "Softmax",
    why="A classifier with four possible answers ends with four neurons, one score each. Scores can be any number, negative included. Softmax turns them into four positive numbers that add up to 1: raise e to each score, divide by the total. The largest score "
    "gets the largest share, and the gaps between scores decide how sure the answer looks.",
    good="Probabilities that add up to 1 and can be compared with a threshold. The loss used for training, cross-entropy, is simply minus the logarithm of the probability given to the right answer.",
    bad="Reading softmax outputs as calibrated truth. They express the network's scores, and a network can be confidently wrong; dividing the scores by a 'temperature' before softmax changes how sure it sounds without changing which answer wins.",
    here=f"A small network on the twelve measurements, with four outputs (right on {four_right:.1%} of 4-class training plates). For one cracked plate its scores are {', '.join(f'{k} {v:+.2f}' for k, v in zip(CLASSES, scores))}. Softmax gives "
    f"{', '.join(f'{k} {v:.1%}' for k, v in zip(CLASSES, deep.softmax(scores)))}; the loss for this plate is -log({deep.softmax(scores)[3]:.3f}) = {plate_loss:.3f}. At temperature 0.5 the same scores read {deep.softmax(scores, 0.5).max():.1%} for the top "
    f"answer; at temperature 3, {deep.softmax(scores, 3.0).max():.1%}. Same ranking, different confidence. The plate classifier of chapter 8 ends with exactly this layer, and 'probability of a defect' will mean 1 minus the share given to 'good'.",
    plain="Softmax converts the network's four raw scores into four percentages that add up to 100. The biggest score wins; how big the win looks depends on the gaps.",
    topics=["softmax"],
)

# %%
# --- backpropagation: how the error at the output becomes a correction for every weight
show_source(deep.TinyNet.backward, "Backpropagation of the small network, in full")
check = deep.TinyNet(12, 16, 4, activation="tanh", init="Xavier", seed=1)
batch_x, batch_y = x4[:256], y4[:256]
by_hand = check.backward(batch_x, batch_y)
positions, by_nudging = check.numeric_gradient(batch_x, batch_y, "W1")
w1, b1, w2, b2 = (torch.tensor(check.p[name], requires_grad=True) for name in ("W1", "b1", "W2", "b2"))
torch_loss = nn.functional.cross_entropy(torch.tanh(torch.tensor(batch_x) @ w1 + b1) @ w2 + b2, torch.tensor(batch_y))
torch_loss.backward()
gap_nudging = float(np.abs(by_hand["W1"].ravel()[positions] - by_nudging).max())
gap_torch = float(
    max(np.abs(by_hand[name] - t.grad.numpy()).max() for name, t in (("W1", w1), ("b1", b1), ("W2", w2), ("b2", b2)))
)
loss_before = check.loss(batch_x, batch_y)
deep.SGD(0.5).step(check.p, by_hand)
loss_after = check.loss(batch_x, batch_y)
n_weights = sum(v.size for v in check.p.values())
explain(
    "Backpropagation",
    why="Training means changing every weight a little in the direction that reduces the error. That needs, for each weight, the answer to: if this weight grew slightly, how would the loss change? Backpropagation computes all those answers in one sweep from "
    "the output back to the input, by applying the chain rule layer by layer: the error at the output, times the weights it came through, times the slope of each activation it crossed.",
    good="The gradients computed by the formula agree with the slow, undeniable method (nudge one weight, measure the loss again) to many decimal places.",
    bad="A sign or a transpose wrong in the backward pass: the network still 'trains', only badly. Checking against nudging is the standard test for hand-written gradients.",
    here=f"The function above is the whole algorithm for one hidden layer: eight lines. For a network with {n_weights} weights it agrees with nudging 30 of them one at a time to within {gap_nudging:.1e}, and with PyTorch's automatic differentiation on every "
    f"weight to within {gap_torch:.1e}. One step against the gradient lowers the loss on that batch from {loss_before:.4f} to {loss_after:.4f}. Nudging would need two evaluations of the network per weight; backpropagation gets all {n_weights} "
    f"slopes for the price of about two. That saving is what makes networks with millions of weights trainable.",
    plain="Backpropagation is how the network finds out who is to blame for a mistake: the error is passed backwards, and each weight receives its share. PyTorch does this automatically; here it is done by hand once, and the two agree.",
    topics=["backpropagation"],
)


# %% [markdown]
# ## 7 · Inside a neural network, part two: what makes training work, and what breaks it
#
# Backpropagation says in which direction every weight should move. This chapter is about everything else that
# decides whether a network learns: how big a step to take and how to take it (optimisers and learning-rate
# calendars), where the weights start, why deep stacks stop learning or blow up, and the two layers added to almost
# every modern network to prevent it (batch normalisation and dropout). It ends with the same network written in
# the two usual frameworks.

# %%
chapter("7 · Inside a network: training")
optimiser_set = {
    "plain gradient descent": (lambda: deep.SGD(0.018), GREY),
    "SGD with momentum": (lambda: deep.SGD(0.004, momentum=0.9), BLUE),
    "RMSProp": (lambda: deep.RMSProp(0.1), GREEN),
    "Adam": (lambda: deep.Adam(0.3), ORANGE),
}
paths = {name: deep.descend(make(), steps=60) for name, (make, _) in optimiser_set.items()}
fig, axes = plt.subplots(1, 2, figsize=(11, 3.3))
gx, gy = np.meshgrid(np.linspace(-4.6, 1.2, 160), np.linspace(-1.7, 1.7, 120))
axes[0].contour(
    gx, gy, 0.5 * (gx**2 + deep.STEEP * gy**2), levels=[0.05, 0.5, 2, 5, 10, 20, 40, 80], colors="#c9d1da", linewidths=0.8
)
for name, (_, colour) in optimiser_set.items():
    axes[0].plot(paths[name][:, 0], paths[name][:, 1], color=colour, lw=1.2, marker="o", ms=2.2, label=name)
axes[0].scatter([0], [0], color=INK, marker="*", s=70, zorder=5), axes[0].set_title(
    "60 steps down a long narrow valley (hand-written update rules)", fontsize=9.5
), axes[0].legend(frameon=False, fontsize=7.5, loc="lower right")
axes[0].set_xlabel("weight 1 (the flat direction)"), axes[0].set_ylabel("weight 2 (the steep direction)")
real_runs = {}
for name, (make, colour) in optimiser_set.items():
    net = deep.TinyNet(12, 16, 2, activation="ReLU", init="He", seed=SEED)
    step = {
        "plain gradient descent": deep.SGD(0.05),
        "SGD with momentum": deep.SGD(0.05, momentum=0.9),
        "RMSProp": deep.RMSProp(0.003),
        "Adam": deep.Adam(0.003),
    }[name]
    real_runs[name] = net.fit(x12, y12, step, epochs=25, seed=SEED)
    axes[1].plot(range(1, 26), real_runs[name], color=colour, label=name)
axes[1].set_title("The same four on the small network of chapter 6", fontsize=9.5), axes[1].set_xlabel(
    "pass over the training plates"
), axes[1].set_ylabel("loss"), axes[1].legend(frameon=False, fontsize=7.5)
fig.tight_layout()
plt.show()
valley_left = {name: deep.valley(p[-1])[0] for name, p in paths.items()}
valley_text = (
    "Plain descent cannot take a step large enough for the flat direction without bouncing out of the steep one, and is still far from the bottom; the three others get there or close to it."
    if valley_left["plain gradient descent"] == max(valley_left.values())
    else f"The slowest of the four here is {max(valley_left, key=valley_left.get)}."
)
show_source(deep.Adam, "Adam, written out")
explain(
    "Optimisers: SGD with momentum, RMSProp and Adam",
    why="The gradient gives a direction; the optimiser decides the step. Plain gradient descent takes the same fraction of the gradient everywhere, which is too much across a steep valley (it bounces from wall to wall) and too little along its flat floor "
    "(it crawls). Momentum keeps a running sum of past gradients, so the bounces cancel and the crawl accumulates. RMSProp divides each weight's step by the recent size of its own gradient, so steep and flat directions advance alike. Adam does both, "
    "and corrects its averages for their slow start.",
    good="A loss that falls quickly and smoothly. Adam is the safe first choice because it works over a wide range of learning rates; SGD with momentum, tuned, often generalises as well or better and is the classic choice for image networks.",
    bad="A loss that oscillates (step too large across the valley) or barely moves (step too small along it). An optimiser never rescues a learning rate that is wrong by a factor of 100.",
    here=f"Left: a loss shaped like a valley {deep.STEEP:.0f} times steeper in one direction than in the other, starting from a loss of {deep.valley(paths['Adam'][0])[0]:.0f}, 60 steps each, every rule with the largest step it tolerates. What is left of the "
    f"loss: {', '.join(f'{k} {v:.3f}' for k, v in valley_left.items())}. {valley_text} Right: on a real small network, loss after 25 passes: {', '.join(f'{k} {v[-1]:.3f}' for k, v in real_runs.items())}. The three update rules are written in NumPy in `mlkit/deep.py`; the tests at the end check that each "
    f"follows exactly the same path as PyTorch's own optimiser. The networks from chapter 8 on use Adam.",
    plain="All four walk downhill. The plain one zigzags; momentum remembers where it was going; RMSProp and Adam adjust the stride for every weight. Adam is the default because it is hard to get badly wrong.",
    topics=["SGD with momentum", "RMSProp", "Adam"],
)

# %%
# --- where the weights start
DEPTH = 30
init_cases = [
    ("too small (0.01)", "tanh", "too small", GREY),
    ("too large (1.0)", "tanh", "too large", PINK),
    ("Xavier, with tanh", "tanh", "Xavier", GREEN),
    ("He, with ReLU", "ReLU", "He", BLUE),
    ("Xavier, with ReLU", "ReLU", "Xavier", AMBER),
]
spreads = {name: deep.spread_by_layer(DEPTH, 128, act, how, seed=SEED) for name, act, how, _ in init_cases}
fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.1), gridspec_kw={"width_ratios": [1.5, 1]})
for name, _, _, colour in init_cases:
    axes[0].semilogy(range(1, DEPTH + 1), np.maximum(spreads[name], 1e-20), color=colour, label=name)
axes[0].set_xlabel("layer"), axes[0].set_ylabel("spread of the signal (log scale)"), axes[0].set_title(
    "A signal sent through 30 layers before any training", fontsize=9.5
), axes[0].legend(frameon=False, fontsize=7.5, ncol=2), axes[0].set_ylim(1e-12, 1e3)
zero_net = deep.TinyNet(12, 16, 2, activation="tanh", init="zeros", seed=SEED)
zero_net.p["W2"] = np.full_like(
    zero_net.p["W2"], 0.1
)  # even with a non-zero last layer, identical hidden neurons stay identical
zero_net.p["W1"] = np.full_like(zero_net.p["W1"], 0.1)
zero_net.fit(x12, y12, deep.SGD(0.1), epochs=25, seed=SEED)
he_net = deep.TinyNet(12, 16, 2, activation="tanh", init="Xavier", seed=SEED)
he_net.fit(x12, y12, deep.SGD(0.1), epochs=25, seed=SEED)
distinct = lambda net: len({tuple(np.round(col, 6)) for col in net.p["W1"].T})  # noqa: E731
axes[1].imshow(
    np.c_[zero_net.p["W1"], np.full((12, 1), np.nan), he_net.p["W1"]], cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto"
)
axes[1].set_title("First-layer weights after training:\nall equal at the start (left) vs random (right)", fontsize=9), axes[
    1
].set_xlabel("hidden neuron"), axes[1].set_ylabel("input"), axes[1].set_xticks([]), axes[1].set_yticks([])
fig.tight_layout()
plt.show()
same_right, random_right = float((zero_net.predict(x12) == y12).mean()), float((he_net.predict(x12) == y12).mean())
explain(
    "Weight initialisation",
    why="Training starts from random weights, and how random matters. Each layer multiplies the signal by its weights: if they are a little too small the signal shrinks at every layer until nothing is left, a little too large and it grows until the activations "
    "saturate or overflow. Xavier initialisation picks the spread that keeps the signal's size constant for tanh and sigmoid (variance 2 / (inputs + outputs)); He initialisation does the same for ReLU, which silences half of its inputs and so needs twice "
    "the variance (2 / inputs).",
    good="The spread of the signal stays of the same order from the first layer to the last (flat lines in the left panel).",
    bad="A line that dives (the last layers receive nothing) or climbs (they receive numbers too big to use). And never start all weights at the same value: neurons that start identical receive identical corrections and stay identical for ever.",
    here=f"After {DEPTH} layers the spread of the signal is {spreads['too small (0.01)'][-1]:.0e} with weights that are too small, {spreads['too large (1.0)'][-1]:.2f} (every tanh pinned at -1 or +1, where its slope is zero) with weights that are too large, "
    f"{spreads['Xavier, with tanh'][-1]:.2f} with Xavier and tanh, {spreads['He, with ReLU'][-1]:.2f} with He and ReLU. Xavier with ReLU, the wrong pairing, decays to {spreads['Xavier, with ReLU'][-1]:.0e}. Right: sixteen hidden neurons started "
    f"at the same value are still one neuron repeated sixteen times after training ({distinct(zero_net)} distinct column, right on {same_right:.1%}); started at random they become {distinct(he_net)} different detectors (right on {random_right:.1%}). "
    f"The cost is small on this problem only because a single neuron already solves most of it; a network that reads pictures needs its neurons to differ. "
    f"PyTorch and Keras apply a sensible scheme by default, which is why this is rarely seen, and why it is baffling when it is.",
    plain="Start the weights too small and the signal dies on the way; too big and it saturates; all equal and every neuron learns the same thing. The right amount of randomness is a formula, and the libraries apply it for you.",
    topics=["weight initialisation"],
)

# %%
# --- deep stacks: the gradient that vanishes, the gradient that explodes, and batch normalisation
rows7 = np.r_[
    rng6.choice(np.flatnonzero(is_learn & is_defect), 1100, replace=False),
    rng6.choice(np.flatnonzero(is_learn & ~is_defect), 1100, replace=False),
]
rng6.shuffle(rows7)
tr7, va7 = rows7[:1500], rows7[1500:]
measure = lambda rows: torch.tensor(
    (squash(F.loc[rows]).to_numpy() - mu12) / sd12, dtype=torch.float32
)  # noqa: E731  (the twelve measurements, standardised as in chapter 6)
x7, y7, xv7, yv7 = measure(tr7), torch.tensor(is_defect[tr7]).long(), measure(va7), torch.tensor(is_defect[va7]).long()
LAYERS = 24
stacks = {
    "sigmoid, Xavier": dict(activation="sigmoid", init="Xavier"),
    "ReLU, weights twice too large": dict(activation="ReLU", init="too large"),
    "ReLU, He": dict(activation="ReLU", init="He"),
    "sigmoid, Xavier + batch norm": dict(activation="sigmoid", init="Xavier", norm=True),
    "ReLU, too large + batch norm": dict(activation="ReLU", init="too large", norm=True),
}
colours7 = dict(zip(stacks, (ORANGE, PINK, BLUE, GREEN, AMBER)))
grad_table, learned = {}, {}
for name, kw in stacks.items():
    model = deep.mlp([12] + [64] * LAYERS + [2], seed=SEED, **kw)
    grad_table[name] = deep.gradient_by_layer(model, x7[:256], y7[:256])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        history = train.fit(model, x7, y7, epochs=6, lr=0.02, batch=64, seed=SEED, optimiser="sgd", schedule="constant")
    learned[name] = history["loss"][-1]
fig, ax = plt.subplots(figsize=(8.6, 3.2))
for name in stacks:
    ax.semilogy(
        range(1, LAYERS + 2),
        np.maximum(grad_table[name], 1e-30),
        color=colours7[name],
        label=name,
        ls="--" if "batch" in name else "-",
    )
ax.set_xlabel("layer (1 = nearest the input, where the correction arrives last)"), ax.set_ylabel(
    "mean size of the gradient (log scale)"
), ax.legend(frameon=False, fontsize=7.5, ncol=2, loc="lower right")
ax.set_title(f"The correction that reaches each of {LAYERS + 1} layers, before training", fontsize=9.5)
plt.show()
chance_loss = float(np.log(2))
status = lambda v: (
    "diverged" if not np.isfinite(v) or v > 5 else ("did not learn" if v > 0.95 * chance_loss else "learned")
)  # noqa: E731
depth_table = pd.DataFrame(
    {
        "gradient at layer 1": {k: v[0] for k, v in grad_table.items()},
        "gradient at the last layer": {k: v[-1] for k, v in grad_table.items()},
        "loss after 6 passes": learned,
        "verdict": {k: status(v) for k, v in learned.items()},
    }
)
display(
    depth_table.style.format(
        {"gradient at layer 1": "{:.1e}", "gradient at the last layer": "{:.1e}", "loss after 6 passes": "{:.3f}"}
    )
)
explain(
    "Vanishing and exploding gradients, and batch normalisation",
    why="Backpropagation multiplies the correction by a weight and a slope at every layer it crosses. Multiply 24 numbers smaller than 1 and almost nothing is left: the first layers stop learning (vanishing gradient). Multiply 24 numbers larger than 1 and the "
    "correction becomes astronomically large: the weights are thrown far away and the loss becomes 'not a number' (exploding gradient). Batch normalisation is a layer that re-centres and re-scales the signal after every layer, using the mean and the "
    "spread of the current batch, so the product stays under control whatever the weights are doing.",
    good="Gradients of a similar order of magnitude from the first layer to the last, and a loss that goes below what guessing gives (0.693 for two balanced classes).",
    bad="A gradient thousands of times smaller, or larger, at the first layer than at the last. In practice: a loss stuck at 0.693, or 'nan' after a few steps.",
    here=f"A stack of {LAYERS} hidden layers of 64 neurons on the twelve measurements. Sigmoid: the gradient at the first layer is {grad_table['sigmoid, Xavier'][0]:.0e}, against {grad_table['sigmoid, Xavier'][-1]:.0e} at the last, and the network "
    f"{status(learned['sigmoid, Xavier'])}. ReLU with weights twice too large: {grad_table['ReLU, weights twice too large'][0]:.0e} at the first layer, and it {status(learned['ReLU, weights twice too large'])}. ReLU with He initialisation: "
    f"{grad_table['ReLU, He'][0]:.0e} to {grad_table['ReLU, He'][-1]:.0e}, {status(learned['ReLU, He'])}. With batch normalisation after every layer, the sigmoid stack {status(learned['sigmoid, Xavier + batch norm'])} and the badly initialised ReLU "
    f"stack {status(learned['ReLU, too large + batch norm'])} (dashed lines). The other standard cure, the shortcut connection of residual networks, is used in chapter 9.",
    plain="In a deep network the correction is whispered from the last layer back to the first. Without care it either fades to nothing or turns into a shout. Batch normalisation resets the volume at every layer.",
    topics=["vanishing gradients", "exploding gradients", "batch normalization"],
)

# %%
# --- too few pictures, too many weights: dropout, and what batch normalisation does on the side
few = tr7[:300]
xf, yf = x7[:300], y7[:300]
regular = {
    "nothing": dict(),
    "dropout 0.5": dict(dropout=0.5),
    "batch norm": dict(norm=True),
    "batch norm + dropout 0.5": dict(norm=True, dropout=0.5),
}
fit_table, kept_models = {}, {}
for name, kw in regular.items():
    model = deep.mlp([12, 256, 256, 2], init="He", seed=SEED, **kw)
    train.fit(model, xf, yf, epochs=150, lr=2e-3, batch=32, seed=SEED, schedule="constant")
    fit_table[name] = {
        "right on the 300 training plates": float((train.predict(model, xf).argmax(1) == yf.numpy()).mean()),
        "right on 700 other plates": float((train.predict(model, xv7).argmax(1) == yv7.numpy()).mean()),
    }
    kept_models[name] = model
fit_frame = pd.DataFrame(fit_table).T
fit_frame["gap"] = fit_frame.iloc[:, 0] - fit_frame.iloc[:, 1]
display(fit_frame.style.format("{:.1%}"))
both = kept_models["batch norm + dropout 0.5"]
with torch.no_grad():
    both.train()  # the classic mistake: predicting with the network still in training mode
    torch.manual_seed(SEED)
    said_in_training_mode = both(xv7).argmax(1).numpy()
said_in_eval_mode = train.predict(both, xv7).argmax(1)
flipped = float((said_in_training_mode != said_in_eval_mode).mean())
best_regular = fit_frame["right on 700 other plates"].idxmax()
explain(
    "Dropout and batch normalisation against overfitting",
    why="A network with 70,000 weights shown 300 plates can simply memorise them. Dropout switches off a random half of the neurons at every training step, so no neuron can rely on a particular other one and the network is forced to spread what it knows. "
    "Batch normalisation, built to stabilise training, has a similar side effect: each plate is scaled with the statistics of whichever plates happen to share its batch, which is a small noise. Both behave differently when predicting: dropout is switched "
    "off, and batch normalisation uses averages remembered from training instead of the current batch.",
    good="A small gap between the training plates and plates never seen, and a higher score on the unseen ones.",
    bad="100% on the training plates and much less elsewhere. And the classic slip: predicting with the network left in training mode, so that dropout is still removing neurons and the answer for one plate depends on the other plates in its batch.",
    here=f"Two hidden layers of 256 neurons, 300 training plates, 150 passes. Without anything it scores {fit_frame.loc['nothing'].iloc[0]:.1%} on its training plates and {fit_frame.loc['nothing'].iloc[1]:.1%} on 700 others. With dropout: "
    f"{fit_frame.loc['dropout 0.5'].iloc[0]:.1%} and {fit_frame.loc['dropout 0.5'].iloc[1]:.1%}; with batch normalisation: {fit_frame.loc['batch norm'].iloc[0]:.1%} and {fit_frame.loc['batch norm'].iloc[1]:.1%}; with both: "
    f"{fit_frame.loc['batch norm + dropout 0.5'].iloc[0]:.1%} and {fit_frame.loc['batch norm + dropout 0.5'].iloc[1]:.1%}. The best on unseen plates is '{best_regular}'. The slip, measured: the last network, left in training mode, gives a different "
    f"verdict for {flipped:.1%} of the 700 plates. In PyTorch the switch is `model.eval()`; every prediction in this notebook goes through one function that sets it.",
    plain="A big network shown few plates learns them by heart. Dropout makes it forget a random half of itself at each step, so it has to learn the idea and not the examples. And a network must be told when it is no longer training.",
    topics=["dropout", "batch normalization"],
)

# %%
# --- how the learning rate changes during training
calendars = ["constant", "step", "cosine", "warmup+cosine"]
TOTAL = 12 * int(np.ceil(len(x7) / 64))
fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.0))
for name, colour in zip(calendars, (GREY, GREEN, BLUE, ORANGE)):
    axes[0].plot([train.lr_at(s, TOTAL, 1.0, name) for s in range(TOTAL)], color=colour, label=name)
axes[0].set_xlabel("training step"), axes[0].set_ylabel("learning rate, as a share of its peak"), axes[0].legend(
    frameon=False, fontsize=8
), axes[0].set_title("Four calendars", fontsize=9.5)
calendar_runs = {}
for label_, peak_rate, schedule in (
    ("constant, too low (0.001)", 0.001, "constant"),
    ("constant (0.05)", 0.05, "constant"),
    ("constant, too high (0.6)", 0.6, "constant"),
    ("step from 0.2", 0.2, "step"),
    ("cosine from 0.2", 0.2, "cosine"),
    ("warm-up + cosine from 0.2", 0.2, "warmup+cosine"),
):
    scores = []
    for s in range(3):
        model = deep.mlp([12, 128, 64, 2], init="He", norm=True, seed=SEED + s)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            history = train.fit(
                model, x7, y7, epochs=12, lr=peak_rate, batch=64, seed=SEED + s, optimiser="sgd", schedule=schedule
            )
        scores.append((history["loss"][-1], float((train.predict(model, xv7).argmax(1) == yv7.numpy()).mean())))
    calendar_runs[label_] = {
        "training loss at the end": float(np.mean([a for a, _ in scores])),
        "right on unseen plates": float(np.mean([b for _, b in scores])),
        "spread over 3 starts": float(np.std([b for _, b in scores])),
    }
calendar_frame = pd.DataFrame(calendar_runs).T
axes[1].barh(
    range(len(calendar_frame)), calendar_frame["training loss at the end"], color=[GREY, GREY, GREY, GREEN, BLUE, ORANGE]
)
axes[1].set_yticks(range(len(calendar_frame)), calendar_frame.index, fontsize=8), axes[1].invert_yaxis(), axes[1].set_xlim(
    0.3, 0.45
), axes[1].set_xlabel("loss on the training plates after 12 passes (lower is better)")
viz.label_bars(axes[1], "{:.3f}")
axes[1].set_title("Same network, same 12 passes", fontsize=9.5)
fig.tight_layout()
plt.show()
display(
    calendar_frame.style.format(
        {"training loss at the end": "{:.3f}", "right on unseen plates": "{:.1%}", "spread over 3 starts": "{:.1%}"}
    )
)
best_calendar = calendar_frame["right on unseen plates"].idxmax()
calendar_range = float(
    calendar_frame["right on unseen plates"].iloc[3:].max() - calendar_frame["right on unseen plates"].iloc[3:].min()
)
explain(
    "Learning-rate schedules",
    why="The learning rate is the size of every step, and the best size is not the same at the start and at the end. Early on, large steps cover ground; late, they bounce around the bottom without settling. A schedule lowers the rate during training: in "
    "steps (divide by ten at fixed moments), along a cosine curve (smoothly to zero), or with a warm-up first (start low for a few hundred steps, while the first gradients are still unreliable, then rise and decay).",
    good="A schedule that starts as high as training tolerates and ends near zero: it reaches a lower loss than any constant rate in the same number of passes.",
    bad="One constant rate chosen without trying others. Too low and the budget ends before the network has learned; too high and the loss jumps around or diverges.",
    here=f"Same network and 12 passes, three starts each. Loss on the training plates at the end: constant and too low {calendar_frame.iloc[0, 0]:.3f} (the budget ran out before it got there), constant at a sensible value {calendar_frame.iloc[1, 0]:.3f}, "
    f"constant and too high {calendar_frame.iloc[2, 0]:.3f} (it keeps bouncing); step {calendar_frame.iloc[3, 0]:.3f}, cosine {calendar_frame.iloc[4, 0]:.3f}, warm-up + cosine {calendar_frame.iloc[5, 0]:.3f}. On plates never seen the six land between "
    f"{calendar_frame['right on unseen plates'].min():.1%} and {calendar_frame['right on unseen plates'].max():.1%}, with '{best_calendar}' on top; the three decaying calendars differ from each other by {calendar_range:.1%}, about what two random "
    f"starts of the same recipe differ ({calendar_frame['spread over 3 starts'].iloc[3:].mean():.1%}). What matters is the order of magnitude of the rate and that it decays; which curve it follows matters little at this scale. "
    f"The networks below use the cosine calendar, or its one-cycle variant with a warm-up.",
    plain="Take big steps at first and small steps at the end. How exactly the steps shrink matters much less than starting with the right size.",
    topics=["learning-rate schedules"],
)

# %%
# --- the same network in the two usual frameworks
KERAS_VERSION = """
import keras
from keras import layers

def plate_net(classes=4, width=16, dropout=0.2):
    inputs = keras.Input(shape=(64, 64, 1))                      # height, width, channels: Keras puts the channel last
    x = inputs
    for filters, kernel, stride, pool in ((width, 5, 2, True), (2 * width, 3, 1, True), (4 * width, 3, 1, False), (4 * width, 3, 1, False)):
        x = layers.Conv2D(filters, kernel, strides=stride, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization(momentum=0.9, epsilon=1e-5)(x)   # PyTorch's momentum 0.1 is Keras's 0.9
        x = layers.ReLU()(x)
        if pool:
            x = layers.MaxPooling2D(2)(x)
    x = layers.Concatenate()([layers.GlobalAveragePooling2D()(x), layers.GlobalMaxPooling2D()(x)])
    x = layers.Dropout(dropout)(x)
    return keras.Model(inputs, layers.Dense(classes)(x))        # raw scores; the loss applies the softmax

model = plate_net()
model.compile(optimizer=keras.optimizers.Adam(3e-3), loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=["accuracy"])
model.fit(x_train, y_train, batch_size=64, epochs=12, validation_data=(x_val, y_val))
"""
show_source(nets.PlateNet, "The classifier of chapter 8, in PyTorch (this is the code that runs)")
say(
    "**The same network in Keras (shown, not run: TensorFlow is not installed in the environment that builds this page)**\n\n```python"
    + KERAS_VERSION
    + "```"
)
torch_net = nets.build(nets.PlateNet, SEED)
conv_shapes = [(5, 1, 16), (3, 16, 32), (3, 32, 64), (3, 64, 64)]
by_formula = {
    "convolutions (kernel x kernel x channels in x channels out, no bias)": sum(k * k * a * b for k, a, b in conv_shapes),
    "batch normalisation (a scale and a shift per channel)": sum(2 * b for _, _, b in conv_shapes),
    "last layer (128 inputs x 4 outputs + 4 biases)": 128 * 4 + 4,
}
running_averages = sum(2 * b for _, _, b in conv_shapes)
display(pd.DataFrame({"weights": by_formula}))


def keras_style(model):
    """Give a PyTorch network the starting weights Keras would: Glorot uniform, biases at zero."""
    for m in model.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight), nn.init.zeros_(m.bias)
    return model


framework_runs = {"PyTorch defaults": [], "Keras defaults, set by hand in PyTorch": []}
for s_ in range(5):
    for name in framework_runs:
        model = deep.mlp([12, 128, 64, 2], seed=SEED + s_)
        if name.startswith("Keras"):
            keras_style(model)
        torch.manual_seed(SEED + s_)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, eps=1e-7 if name.startswith("Keras") else 1e-8)
        gen = torch.Generator().manual_seed(SEED + s_)
        for _ in range(12):
            model.train()
            order = torch.randperm(len(x7), generator=gen)
            for i in range(0, len(x7), 64):
                loss = nn.functional.cross_entropy(model(x7[order[i : i + 64]]), y7[order[i : i + 64]])
                opt.zero_grad(), loss.backward(), opt.step()
        framework_runs[name].append(float((train.predict(model, xv7).argmax(1) == yv7.numpy()).mean()))
framework_gap = float(
    np.mean(framework_runs["Keras defaults, set by hand in PyTorch"]) - np.mean(framework_runs["PyTorch defaults"])
)
framework_noise = float(np.std(framework_runs["PyTorch defaults"]))
differences = pd.DataFrame(
    {
        "PyTorch": [
            "channels first: (batch, 1, 64, 64)",
            "the model returns scores; `cross_entropy` applies softmax",
            "Kaiming uniform for Linear and Conv2d",
            "momentum 0.1 (weight of the new batch)",
            "padding=2 pads two pixels on every side",
            "epsilon 1e-8",
            "you write the loop: forward, loss, backward, step",
            "`model.eval()` / `model.train()` by hand",
        ],
        "Keras": [
            "channels last: (batch, 64, 64, 1)",
            "same, if the loss is told `from_logits=True`; otherwise it expects probabilities",
            "Glorot (Xavier) uniform",
            "momentum 0.99 by default (weight of the OLD average)",
            "padding='same' with stride 2 pads one pixel on the left and two on the right",
            "epsilon 1e-7",
            "`model.fit` runs the loop",
            "handled by `fit` and `predict`",
        ],
        "what goes wrong if ignored": [
            "a tensor of the wrong shape, or weights that cannot be copied across",
            "softmax applied twice: training still runs, slowly and badly",
            "a different start: small differences in results",
            "running averages that adapt 10 times slower",
            "the same weights give feature maps shifted by one pixel",
            "almost nothing",
            "nothing; more control against less typing",
            "predictions made in training mode (chapter 7's slip)",
        ],
    },
    index=[
        "shape of a batch of pictures",
        "softmax and the loss",
        "starting weights",
        "batch-norm running average",
        "padding of a strided convolution",
        "Adam's epsilon",
        "training loop",
        "training / prediction mode",
    ],
)
display(differences)
explain(
    "PyTorch and TensorFlow/Keras",
    why="These are the two libraries almost every network is written in. Both provide the same bricks (layers, automatic differentiation, optimisers); they differ in style, and in defaults that bite when a model is moved from one to the other. PyTorch makes you "
    "write the training loop; Keras hides it behind `fit`.",
    good="The same architecture gives the same number of weights in both, and results that differ by no more than two random starts differ.",
    bad="Porting a model line by line and getting different results without knowing why. The usual culprits are in the table: channel order, softmax applied twice, batch-norm momentum defined the other way round, and padding.",
    here=f"Only the PyTorch version was run. The number of weights does not need a run: from the layer definitions, {' + '.join(f'{v:,}' for v in by_formula.values())} = {sum(by_formula.values()):,}, which is what PyTorch counts ({nets.count(torch_net):,}). "
    f"Keras would report {sum(by_formula.values()) + running_averages:,}, because its summary also counts the {running_averages} running averages of batch normalisation as 'non-trainable'. What can be tested without TensorFlow is whether Keras's "
    f"different defaults matter: a small network trained five times with PyTorch's starting weights and epsilon, and five times with Keras's set by hand, scores {np.mean(framework_runs['PyTorch defaults']):.1%} and "
    f"{np.mean(framework_runs['Keras defaults, set by hand in PyTorch']):.1%} on unseen plates, a difference of {framework_gap:+.1%} against {framework_noise:.1%} from one random start to the next: "
    f"{'the starting weights matter a little here, and a result should not be expected to carry over to the decimal' if abs(framework_gap) > 2 * framework_noise else 'no more than chance'}.",
    plain="PyTorch and Keras are two dialects of the same language. The network is the same; a handful of conventions differ, and those are what trip people up when translating. Here the PyTorch version runs and the Keras version is shown for comparison.",
    topics=["PyTorch", "TensorFlow/Keras"],
)


# %% [markdown]
# ## 8 · A convolutional network that reads plates
#
# The networks of chapters 6 and 7 were fed a dozen measurements somebody had designed. A convolutional network is
# fed the pixels and designs its own measurements. This chapter shows the one idea that makes that possible, trains
# the classifier, and compares it with the baseline and the inspector on the summer audit.

# %%
chapter("8 · Convolutional network")


def slide(img, kernel):
    """Convolution written out: put the small kernel on every position of the picture, multiply cell by cell, add up."""
    windows = np.lib.stride_tricks.sliding_window_view(
        np.pad(img.astype(np.float32), kernel.shape[0] // 2, mode="edge"), kernel.shape
    )
    return (windows * kernel).sum(axis=(2, 3))


across = np.array(
    [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], np.float32
)  # responds where the grey level changes from left to right: anything that crosses the brushing
along = across.T  # responds where it changes from top to bottom: the brushing itself
k = example(is_learn & (label == "scratch") & visible & ~hidden["roller"][plate_of], 1, 33)[0]
fig, axes = plt.subplots(1, 4, figsize=(9.6, 2.6))
for ax, img, title, kw in zip(
    axes,
    (pictures[k], across, np.abs(slide(pictures[k], across)), np.abs(slide(pictures[k], along))),
    (
        "a plate with a scratch",
        "a 3 x 3 filter\n(9 weights)",
        "the filter slid over the plate",
        "the same filter turned 90°:\nit sees the brushing",
    ),
    (
        {"cmap": "gray", "vmin": 0, "vmax": 255},
        {"cmap": "RdBu_r", "vmin": -2, "vmax": 2},
        {"cmap": "magma", "vmin": 0, "vmax": 160},
        {"cmap": "magma", "vmin": 0, "vmax": 160},
    ),
):
    ax.imshow(img, interpolation="nearest", **kw), ax.set_title(title, fontsize=8.5), ax.axis("off")
for (i, j), v in np.ndenumerate(across):
    axes[1].text(j, i, f"{v:+.0f}", ha="center", va="center", fontsize=9, color="white" if abs(v) >= 2 else INK)
fig.tight_layout()
plt.show()
flat = lambda rows: X[rows].flatten(1)  # noqa: E731
pixel_net = deep.mlp([4096, 128, 2], init="He", seed=SEED)
y_learn2, y_learn4 = torch.tensor(is_defect[is_learn]).long(), torch.tensor(class_of[is_learn]).long()
train.fit(pixel_net, flat(is_learn), y_learn2, epochs=4, lr=1e-3, batch=64, seed=SEED)
score_pixels = train.predict(pixel_net, flat(is_choose))[:, 1]
auc_pixels = float(roc_auc_score(is_defect[is_choose], score_pixels))
explain(
    "Convolution: one small filter, used everywhere",
    why="A scratch is a scratch wherever it lies on the plate. A fully connected layer does not know that: it has a separate weight for every pixel, so it must learn 'scratch at the top left' and 'scratch at the bottom right' as two unrelated facts. A convolutional "
    "layer learns one small filter, a 3 x 3 or 5 x 5 grid of weights, and slides it over the whole picture. The output is a map that lights up wherever the pattern occurs. Stack such layers, shrinking the map between them, and the filters of each layer "
    "combine the patterns found by the one before: edges, then strokes, then shapes.",
    good="Few weights, reused at every position; what is learned in one corner works in every other.",
    bad="Feeding raw pixels to fully connected layers: hundreds of thousands of weights, each seeing one pixel position, and a network that memorises the training plates.",
    here=f"The filter in the figure has nine weights chosen by hand. Slid over the plate it lights up along the scratch and stays dark on the brushing; turned by 90 degrees it lights up on the brushing. A convolutional network starts with random filters and "
    f"learns which ones help. For comparison, a network with one fully connected hidden layer on the 4,096 pixels ({sum(p.numel() for p in pixel_net.parameters()):,} weights) reaches an AUC of {auc_pixels:.3f} on the summer audit, where the twelve "
    f"hand-made measurements gave {ladder.iloc[1, 0]:.3f} and guessing gives 0.5. The convolutional network below has {nets.count(nets.PlateNet()):,} weights.",
    plain="Instead of learning what every pixel means, the network learns a few small stencils and slides them over the picture. A stencil that finds a scratch in one place finds it everywhere.",
    topics=["CNN"],
)


# %%
# --- data augmentation, and the lamp: five variants on a third of the library, so that they fit in half a minute
def own_scale(x):
    """Centre and scale every picture with its OWN mean and spread, so that the level of the lamp and the strength of the brushing drop out."""
    return (x - x.mean(dim=(2, 3), keepdim=True)) / x.std(dim=(2, 3), keepdim=True)


Xn = own_scale(X)
sub = np.random.default_rng(SEED).choice(np.flatnonzero(is_learn), 2000, replace=False)
mirror = lambda xb, g: train.augment(xb, g)  # noqa: E731
recipes = {
    "no augmentation": (X, None),
    "mirrored (left-right, up-down)": (X, mirror),
    "mirrored + lamp 20% brighter or dimmer": (X, lambda xb, g: train.augment(xb, g, light=0.2, mean=MEAN, std=STD)),
    "mirrored + each picture on its own scale": (Xn, mirror),
    "the same + quarter turns (wrong on purpose)": (Xn, lambda xb, g: train.augment(xb, g, quarter_turns=True)),
}
dim = (
    lambda x, factor: ((x * STD + MEAN) * factor - MEAN) / STD
)  # noqa: E731  (the same pictures as an older lamp would take them)
truth_choose = is_defect[is_choose]
aug_table = {}
for name, (inputs, recipe) in recipes.items():
    model = nets.build(nets.PlateNet, SEED)
    history = train.fit(
        model, inputs[sub], torch.tensor(class_of[sub]).long(), epochs=8, lr=3e-3, seed=SEED, augmenter=recipe
    )
    dimmed = dim(X[is_choose], 0.84)
    s_plain, s_dim = (
        1 - train.predict(model, inputs[is_choose])[:, 0],
        1 - train.predict(model, own_scale(dimmed) if inputs is Xn else dimmed)[:, 0],
    )
    cut = at_false_reject_rate(s_plain, truth_choose, inspector_false_reject)
    aug_table[name] = {
        "loss on its 2,000 training plates": history["loss"][-1],
        "average precision, summer audit": average_precision_score(truth_choose, s_plain),
        "caught at the inspector's false-reject rate": float((s_plain[truth_choose] >= cut).mean()),
        "lamp 16% dimmer, same alarm level: caught": float((s_dim[truth_choose] >= cut).mean()),
        "lamp dimmer: sound plates rejected": float((s_dim[~truth_choose] >= cut).mean()),
    }
aug_frame = pd.DataFrame(aug_table).T
display(
    aug_frame.style.format(
        {
            "loss on its 2,000 training plates": "{:.3f}",
            "average precision, summer audit": "{:.3f}",
            "caught at the inspector's false-reject rate": "{:.1%}",
            "lamp 16% dimmer, same alarm level: caught": "{:.1%}",
            "lamp dimmer: sound plates rejected": "{:.1%}",
        }
    )
)
k = example(is_learn & (label == "crack"), 1, 5)[0]
gen_aug = torch.Generator().manual_seed(3)
variants = (
    [X[[k]]] + [train.augment(X[[k]], gen_aug, light=0.2, mean=MEAN, std=STD) for _ in range(5)] + [X[[k]].transpose(2, 3)]
)
show_plates(
    [np.clip((v[0, 0].numpy() * STD + MEAN) * 255, 0, 255) for v in variants],
    ["the plate"] + ["mirrored, other light"] * 5 + ["quarter turn:\nnot a real plate"],
    columns=7,
    size=1.4,
)
RECIPE_NAME = "mirrored + each picture on its own scale"
ap = aug_frame["average precision, summer audit"]
gain_mirror, loss_turns = ap.iloc[1] - ap.iloc[0], ap.iloc[4] - ap.iloc[3]
scale_cost = ap.iloc[3] - ap.iloc[1]
lamp_trained = ap.iloc[2] > 0.8 * ap.iloc[1]
explain(
    "Data augmentation, and a nuisance better removed than learned",
    why="A network shown the same 2,000 pictures again and again ends up remembering them. Augmentation changes each picture slightly every time it is shown, in ways that keep its label true: a mirrored scratch is still a scratch. It costs a line of code, and "
    "it is the cheapest way to tell the network which differences do not matter. The lamp is such a difference, and it can be handled in two ways: teach the network to ignore it (vary the brightness during training), or remove it before the network "
    "sees the picture (scale each picture by its own mean and spread).",
    good="Lower scores on the training plates (they are harder to memorise) and higher scores on plates never seen. Every transformation must produce a picture the camera could really take.",
    bad="A transformation that breaks the label or leaves the world of real pictures. A brushed plate turned by a quarter turn has vertical brushing: no camera on this line will ever see one, and half of the network's effort goes to plates that do not exist.",
    here=f"Five variants, each trained on the same 2,000 library plates for 8 passes. Average precision on the summer audit: {', '.join(f'{k_} {v:.3f}' for k_, v in ap.items())}. Mirroring changes it by {gain_mirror:+.3f}. The lamp is the bigger story. With the alarm "
    f"level set on normal pictures, dimming them by 16% (line C in December) makes the unaugmented network reject {aug_frame.iloc[0, 4]:.0%} of sound plates and the mirrored one {aug_frame.iloc[1, 4]:.0%}, where {inspector_false_reject:.1%} was intended: "
    f"both would be unusable by winter. Two repairs were tried. Varying the lamp during training brings that figure back to {aug_frame.iloc[2, 4]:.1%}, with an average precision of {ap.iloc[2]:.3f}: the network has to learn to see through a change of "
    f"brightness that is enormous next to the faint contrast of a defect. Scaling each picture by its own mean and spread removes the lamp before the network sees it: {aug_frame.iloc[3, 4]:.1%} under either lamp, by construction, with an average "
    f"precision of {ap.iloc[3]:.3f} ({scale_cost:+.3f} against plain mirroring at this small budget). The second repair is kept: a nuisance that can be removed should not be learned. "
    f"The quarter turns, wrong on purpose, change average precision by {loss_turns:+.3f}. Kept from here on: '{RECIPE_NAME}'.",
    plain="Mirroring the plates during training helps a little. The old lamp would have broken the network completely; the fix is not more training but a simple step that makes every picture equally bright before the network looks at it.",
    topics=["data augmentation"],
)

# %%
# --- the classifier, trained on the whole library with the recipe kept
watch_rows = np.random.default_rng(SEED).choice(np.flatnonzero(is_choose), 1200, replace=False)
plate_net = nets.build(nets.PlateNet, SEED)
history_main = train.fit(
    plate_net,
    Xn[is_learn],
    y_learn4,
    epochs=12,
    lr=3e-3,
    seed=SEED,
    augmenter=mirror,
    watch=(Xn[watch_rows], torch.tensor(np.where(class_of[watch_rows] < 0, 0, class_of[watch_rows]))),
)
proba = np.full((len(frames), 4), np.nan, np.float32)
brushed_rows = np.flatnonzero(is_learn | is_choose | is_exam | in_set["crack_file"])
proba[brushed_rows] = train.predict(plate_net, Xn[brushed_rows])
score_net = 1 - proba[:, 0]  # probability of a defect = everything that is not 'good'
cut_net = at_false_reject_rate(score_net[is_choose], truth_choose, inspector_false_reject)
net_choose = verdicts(truth_choose, score_net[is_choose] >= cut_net)
defective_choose = (
    is_choose & is_defect
)  # with the false rejects made equal, the comparison is about the defective plates: who catches which
duel_inspector = compare.mcnemar(
    np.ones(int(defective_choose.sum()), bool), score_net[defective_choose] >= cut_net, inspector_said[defective_choose]
)
duel_baseline = compare.mcnemar(
    np.ones(int(defective_choose.sum()), bool),
    score_net[defective_choose] >= cut_net,
    score_baseline[defective_choose] >= cut_baseline,
)
with_cracks = is_choose | cracks_choose
caught_by_kind = pd.DataFrame(
    {
        "plates": {k_: int((label[with_cracks] == k_).sum()) for k_ in KINDS},
        "the inspector": {k_: float(inspector_said[with_cracks & (label == k_)].mean()) for k_ in KINDS},
        "baseline": {k_: float((score_baseline[with_cracks & (label == k_)] >= cut_baseline).mean()) for k_ in KINDS},
        "the network": {k_: float((score_net[with_cracks & (label == k_)] >= cut_net).mean()) for k_ in KINDS},
    }
)
fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.1))
axes[0].plot(range(1, 13), history_main["loss"], color=BLUE, marker="o", ms=3), axes[0].set_xlabel(
    "pass over the library"
), axes[0].set_ylabel("training loss", color=BLUE)
twin = axes[0].twinx()
twin.plot(range(1, 13), history_main["watch"], color=ORANGE, marker="o", ms=3), twin.set_ylabel(
    "right on 1,200 summer plates", color=ORANGE
), twin.yaxis.set_major_formatter(pct_axis), twin.grid(False)
axes[0].set_title("Learning", fontsize=9.5)
for name, score, colour in (("baseline", score_baseline, GREY), ("the network", score_net, BLUE)):
    fpr, tpr, _ = roc_curve(truth_choose, score[is_choose])
    axes[1].plot(fpr, tpr, color=colour, label=f"{name} (AUC {roc_auc_score(truth_choose, score[is_choose]):.3f})")
axes[1].scatter([inspector_false_reject], [bench["recall"]], color=ORANGE, zorder=5, s=45, label="the inspector")
axes[1].set_xlim(0, 0.1), axes[1].set_ylim(0, 1), axes[1].xaxis.set_major_formatter(pct_axis), axes[
    1
].yaxis.set_major_formatter(pct_axis), axes[1].set_xlabel("sound plates rejected"), axes[1].set_ylabel(
    "defective plates caught"
)
axes[1].legend(frameon=False, fontsize=8, loc="lower right"), axes[1].set_title("Summer audit", fontsize=9.5)
caught_by_kind[["the inspector", "baseline", "the network"]].plot.bar(ax=axes[2], color=[ORANGE, GREY, BLUE], width=0.8)
axes[2].yaxis.set_major_formatter(pct_axis), axes[2].set_xticklabels(
    [f"{k_}\n({caught_by_kind.loc[k_, 'plates']})" for k_ in KINDS], rotation=0
), axes[2].set_title("Caught, by kind, at the same false-reject rate", fontsize=9.5), axes[2].set_ylim(0, 1.25), axes[
    2
].set_yticks(
    np.arange(0, 1.01, 0.2)
), axes[
    2
].legend(
    frameon=False, fontsize=7.5, loc="upper center", ncol=3, columnspacing=1.0, handlelength=1.2
)
fig.tight_layout()
plt.show()
display(caught_by_kind.style.format({"the inspector": "{:.1%}", "baseline": "{:.1%}", "the network": "{:.1%}"}))
net_by_kind = ", ".join(
    f"{k_} {caught_by_kind.loc[k_, 'the network']:.0%} (the inspector {caught_by_kind.loc[k_, 'the inspector']:.0%})"
    for k_ in KINDS
)
worse_kinds = [k_ for k_ in KINDS if caught_by_kind.loc[k_, "the network"] < caught_by_kind.loc[k_, "the inspector"]]
explain(
    "The convolutional classifier against the baseline and the inspector",
    why="This is the first real comparison: the same plates, the same share of sound plates rejected, three judges. Because the plates are the same, the right test is McNemar's: it looks only at the plates on which two judges disagree, and asks whether one of "
    "them wins more of those than a coin would. With the false rejects made equal on purpose, the disagreement that matters is among the defective plates: which ones each judge catches.",
    good="More defective plates caught at the same cost in sound plates, a McNemar p-value below 0.05, and no kind of defect on which the network is worse than the person it replaces.",
    bad="A better average that hides a kind of defect to which the network is blind, or a difference that the test cannot tell from chance.",
    here=f"The network has {nets.count(plate_net):,} weights and trains in {history_main['seconds']:.0f} seconds on two processor cores, with no graphics card. On the summer audit, rejecting the same {inspector_false_reject:.1%} of sound plates as the inspector, it catches "
    f"{net_choose['recall']:.1%} of the defective plates; the inspector catches {bench['recall']:.1%} and the baseline {base['recall']:.1%}. Of the {int(defective_choose.sum())} defective plates, the network alone catches {duel_inspector['only_a']} "
    f"and the inspector alone {duel_inspector['only_b']} (McNemar p {stats.fmt_p(duel_inspector['p'])}); against the baseline it is {duel_baseline['only_a']} to {duel_baseline['only_b']} (p {stats.fmt_p(duel_baseline['p'])}). "
    f"By kind, with the crack file added: {net_by_kind}. {'On no kind is the network behind the inspector.' if not worse_kinds else 'It is behind the inspector on: ' + ', '.join(worse_kinds) + '.'} "
    f"The inspector still catches {duel_inspector['only_b']} plates the network misses: the two do not see the same things.",
    plain=f"For the same number of good plates thrown away, the camera catches about {round(10 * net_choose['recall'])} bad plates in 10 where the inspector catches {round(10 * bench['recall'])}.",
    topics=["CNN"],
)


# %%
# --- is it the defect that it sees? draw the same plates again without their defect
def twin_without_defect(rows):
    """The same plates, same brushing, same light, same sensor noise, drawn by the simulator with the defect left out."""
    finish = plates["finish"].to_numpy()
    return np.stack(
        [
            render.plate(
                pid, SEED, finish[pid], hidden["strength"][pid], hidden["light"][pid], hidden["blur"][pid], defects=()
            )[0]
            for pid in plate_of[rows]
        ]
    )


caught_rows = np.flatnonzero(is_choose & true_defect & (score_net >= cut_net))
twins = twin_without_defect(caught_rows)
score_twins = 1 - train.predict(plate_net, own_scale(train.tensor(twins, MEAN, STD)))[:, 0]
look = [
    int(np.flatnonzero(caught_rows == i)[0])
    for i in example(is_choose & true_defect & (score_net >= cut_net) & visible, 6, 41)
]
fig, axes = plt.subplots(2, 6, figsize=(9.6, 3.5))
for j, q in enumerate(look):
    i = caught_rows[q]
    axes[0, j].imshow(pictures[i], cmap="gray", vmin=0, vmax=255), axes[0, j].set_title(
        f"{true_kind[i]}: {score_net[i]:.0%}", fontsize=8.5
    ), axes[0, j].axis("off")
    axes[1, j].imshow(twins[q], cmap="gray", vmin=0, vmax=255), axes[1, j].set_title(
        f"without it: {score_twins[q]:.0%}", fontsize=8.5
    ), axes[1, j].axis("off")
fig.suptitle(
    "Top: a defective plate and the network's probability of a defect.  Bottom: the same plate redrawn without the defect.",
    fontsize=9,
    x=0.01,
    ha="left",
)
fig.tight_layout()
plt.show()
twin_passed = float((score_twins < cut_net).mean())
explain(
    "Is it the defect that it sees?",
    why="A network can be right for the wrong reason: it may have learned which lamp took the picture, or how strongly a lot was brushed, because in the library those things happen to go with defects. A simulator allows a test no real plant can run: draw the same "
    "plate again, same brushing, same light, same sensor noise, without its defect, and ask the network again.",
    good="The probability of a defect collapses when the defect is removed and nothing else is changed.",
    bad="It stays high: the network was reacting to something that came with the defect, and will fail the day that something changes.",
    here=f"The {len(caught_rows)} truly defective plates of the summer audit that the network rejects have a median probability of {np.median(score_net[caught_rows]):.0%}. Redrawn without their defect, the median is {np.median(score_twins):.1%}, and "
    f"{twin_passed:.1%} of them pass. What the network reacts to is the defect.",
    plain="Take a bad plate, remove only the defect, show it again: the network now says it is fine. It is looking at the right thing.",
)


# %% [markdown]
# ## 9 · Two new products with few examples: transfer learning and fine-tuning
#
# On 5 October the plant starts two new finishes on line A. Satin is a finer brushing: shorter streaks, some grain,
# the same direction. Blasted is matt: no brushing at all. By the end of the month the lab has examined 300 plates of
# each. Training a network from 300 pictures is the situation transfer learning was invented for: start from a
# network that already knows something close, and adapt it.
#
# In industry the starting point is usually a network trained on a million everyday photographs (ResNet,
# EfficientNet) and downloaded. Nothing is downloaded here. The starting point is the plant's own network of
# chapter 8, trained on 6,000 brushed plates: the same idea at the plant's scale. Two finishes are tried on purpose,
# one close to what that network knows and one far from it.

# %%
chapter("9 · Transfer learning")
show_plates(
    [
        pictures[i]
        for f_ in NEW_FINISHES
        for i in example(new_learn[f_] & ~is_defect, 2, 1) + example(new_learn[f_] & is_defect & visible, 2, 2)
    ],
    [f"{f_}, {t}" for f_ in NEW_FINISHES for t in ("sound", "sound", "defect", "defect")],
    columns=8,
    size=1.35,
)


def with_new_head(model, seed):
    """A copy of a trained network whose last layer is replaced by a fresh one with two answers: sound or defective."""
    clone = copy.deepcopy(model)
    torch.manual_seed(seed)
    clone.head = nn.Linear(clone.head.in_features, 2)
    return clone


strategies = [
    "from scratch",
    "frozen network + new last layer (feature extraction)",
    "fine-tuning: every layer, small steps",
]
BUDGETS = (60, 300)
transfer_runs, ap_zero = [], {}
for finish in NEW_FINISHES:
    pool_new, truth_new = np.flatnonzero(new_learn[finish]), is_defect[new_exam[finish]]
    x_exam = Xn[new_exam[finish]]
    ap_zero[finish] = float(average_precision_score(truth_new, 1 - train.predict(plate_net, x_exam)[:, 0]))
    for budget in BUDGETS:
        for draw in range(2):
            r = np.random.default_rng([SEED, budget, draw])
            bad, good = pool_new[is_defect[pool_new]], pool_new[~is_defect[pool_new]]
            n_bad = min(len(bad), max(6, round(budget * len(bad) / len(pool_new))))
            rows = np.r_[r.choice(bad, n_bad, replace=False), r.choice(good, budget - n_bad, replace=False)]
            xr, yr = Xn[rows], torch.tensor(is_defect[rows]).long()
            scratch = nets.build(nets.PlateNet, SEED + draw, classes=2)
            train.fit(scratch, xr, yr, epochs=20, lr=3e-3, batch=32, seed=SEED + draw, augmenter=mirror)
            head_only = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000)).fit(
                train.embed(plate_net, xr), is_defect[rows]
            )
            tuned = with_new_head(plate_net, SEED + draw)
            train.fit(tuned, xr, yr, epochs=20, lr=1e-3, batch=32, seed=SEED + draw, augmenter=mirror)
            got = {
                strategies[0]: 1 - train.predict(scratch, x_exam)[:, 0],
                strategies[1]: head_only.predict_proba(train.embed(plate_net, x_exam))[:, 1],
                strategies[2]: 1 - train.predict(tuned, x_exam)[:, 0],
            }
            transfer_runs += [
                {
                    "finish": finish,
                    "labelled plates": budget,
                    "draw": draw,
                    "strategy": name,
                    "average precision": float(average_precision_score(truth_new, s_)),
                }
                for name, s_ in got.items()
            ]
transfer_frame = pd.DataFrame(transfer_runs)
transfer_table = (
    transfer_frame.groupby(["finish", "strategy", "labelled plates"])["average precision"]
    .mean()
    .unstack()
    .reindex(pd.MultiIndex.from_product([NEW_FINISHES, strategies]))
)
shown = pd.concat(
    [
        pd.DataFrame({b_: ap_zero for b_ in BUDGETS})
        .assign(strategy="the brushed-plate network, unchanged")
        .rename_axis("finish")
        .set_index("strategy", append=True),
        transfer_table,
    ]
).sort_index(level=0, sort_remaining=False)
display(shown.loc[list(NEW_FINISHES)].style.format("{:.3f}"))
beats_unchanged = {f_: max(at_ for at_ in transfer_table.loc[f_, BUDGETS[0]]) > ap_zero[f_] for f_ in NEW_FINISHES}
fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.2), sharey=True)
for ax, finish in zip(axes, NEW_FINISHES):
    for name, colour in zip(strategies, (GREY, GREEN, BLUE)):
        part = (
            transfer_frame[(transfer_frame["strategy"] == name) & (transfer_frame["finish"] == finish)]
            .groupby("labelled plates")["average precision"]
            .agg(["mean", "min", "max"])
        )
        ax.errorbar(
            part.index,
            part["mean"],
            yerr=[part["mean"] - part["min"], part["max"] - part["mean"]],
            color=colour,
            marker="o",
            ms=4,
            capsize=3,
            label=name,
        )
    ax.axhline(ap_zero[finish], color=ORANGE, ls="--", lw=1.2, label="the brushed-plate network, used as it is")
    ax.set_xticks(BUDGETS), ax.set_xlabel(f"{finish} plates examined by the lab"), ax.set_ylim(0, 1), ax.set_title(
        f"{finish.capitalize()} finish", fontsize=9.5
    )
axes[0].set_ylabel("average precision, plates of Nov-Dec"), fig.legend(
    *axes[1].get_legend_handles_labels(), frameon=False, fontsize=7.5, loc="lower center", ncol=2
)
fig.tight_layout(rect=(0, 0.14, 1, 1))
plt.show()
at = lambda finish, name, budget: float(transfer_table.loc[(finish, name), budget])  # noqa: E731
paired = transfer_frame.pivot_table(
    index=["finish", "labelled plates", "draw"], columns="strategy", values="average precision"
)
gain = {f_: {b_: at(f_, strategies[2], b_) - at(f_, strategies[0], b_) for b_ in BUDGETS} for f_ in NEW_FINISHES}
tune_wins = {f_: int((paired.loc[f_, strategies[2]] > paired.loc[f_, strategies[0]]).sum()) for f_ in NEW_FINISHES}
verdict = {
    f_: ("pays" if gain[f_][BUDGETS[0]] > 0.03 else "does not pay" if gain[f_][BUDGETS[0]] < -0.03 else "changes little")
    for f_ in NEW_FINISHES
}
explain(
    "Transfer learning and fine-tuning",
    why="A network trained on one task has already learned things that may serve another: its first layers find edges, strokes and blobs. Transfer learning reuses them. Two ways: keep the whole network frozen and train only a new last layer on its outputs "
    "(feature extraction: fast, hard to overfit, limited by what the old features can express), or let every layer move, with small steps so that what was learned is adjusted and not erased (fine-tuning). Whether it helps depends on how much the old "
    "task and the new one have in common, which is an empirical question.",
    good="With few labelled examples the transferred network is clearly ahead of one trained from zero, and the gap narrows as examples accumulate.",
    bad="Assuming transfer always helps. When the new pictures are too different, the old features point the wrong way and starting from them is no better, or worse, than starting from nothing ('negative transfer'). Or fine-tuning with large steps, which "
    "erases the old knowledge in the first minutes.",
    here=f"Scored on 1,500 plates of each finish from November and December. Satin, close to brushed: the old network used unchanged reaches an average precision of {ap_zero['satin']:.3f}; with {BUDGETS[0]} labelled plates, from scratch "
    f"{at('satin', strategies[0], BUDGETS[0]):.3f}, frozen network with a new last layer {at('satin', strategies[1], BUDGETS[0]):.3f}, fine-tuning {at('satin', strategies[2], BUDGETS[0]):.3f}; with {BUDGETS[1]}: {at('satin', strategies[0], BUDGETS[1]):.3f}, "
    f"{at('satin', strategies[1], BUDGETS[1]):.3f} and {at('satin', strategies[2], BUDGETS[1]):.3f}. Blasted, far from brushed: unchanged {ap_zero['blasted']:.3f}; with {BUDGETS[0]} plates {at('blasted', strategies[0], BUDGETS[0]):.3f}, "
    f"{at('blasted', strategies[1], BUDGETS[0]):.3f} and {at('blasted', strategies[2], BUDGETS[0]):.3f}; with {BUDGETS[1]}: {at('blasted', strategies[0], BUDGETS[1]):.3f}, {at('blasted', strategies[1], BUDGETS[1]):.3f} and "
    f"{at('blasted', strategies[2], BUDGETS[1]):.3f}. {'With ' + str(BUDGETS[0]) + ' satin plates none of the three does better than the old network left alone; it takes the ' + str(BUDGETS[1]) + ' to improve on it. ' if not beats_unchanged['satin'] else ''}Fine-tuning against from scratch, at {BUDGETS[0]} plates: {gain['satin'][BUDGETS[0]]:+.3f} on satin (it {verdict['satin']}) and {gain['blasted'][BUDGETS[0]]:+.3f} on blasted (it {verdict['blasted']}); "
    f"fine-tuning is ahead in {tune_wins['satin']} of 4 paired runs on satin and {tune_wins['blasted']} of 4 on blasted. Four runs per finish show a direction, not a proof. The starting network was trained here on the plant's own brushed plates; "
    f"a network pre-trained on a large public collection of photographs would be the usual choice and was not used, because this project downloads nothing.",
    plain="A network that knows brushed plates was adapted to two new finishes with a handful of examples. How much that helps depends on how much the new finish resembles the old one, and the only way to know is to measure it against starting from zero.",
    topics=["transfer learning", "fine-tuning"],
)

# %%
# --- a deeper design with shortcut connections: is it worth it here?
show_source(nets.Residual, "A residual block: the input is added back to the output")
res_net = nets.build(nets.MiniResNet, SEED)
history_res = train.fit(res_net, Xn[is_learn], y_learn4, epochs=12, lr=3e-3, seed=SEED, augmenter=mirror)
score_res = np.full(len(frames), np.nan)
score_res[brushed_rows] = 1 - train.predict(res_net, Xn[brushed_rows])[:, 0]
cut_res = at_false_reject_rate(score_res[is_choose], truth_choose, inspector_false_reject)
res_choose = verdicts(truth_choose, score_res[is_choose] >= cut_res)
duel_res = compare.mcnemar(
    np.ones(int(defective_choose.sum()), bool),
    score_res[defective_choose] >= cut_res,
    score_net[defective_choose] >= cut_net,
)
design_table = pd.DataFrame(
    {
        "weights": [nets.count(plate_net), nets.count(res_net)],
        "layers with weights": [5, 8],
        "seconds to train": [history_main["seconds"], history_res["seconds"]],
        "average precision, summer audit": [
            average_precision_score(truth_choose, score_net[is_choose]),
            average_precision_score(truth_choose, score_res[is_choose]),
        ],
        "caught at the inspector's false-reject rate": [net_choose["recall"], res_choose["recall"]],
    },
    index=["plain network (chapter 8)", "residual network"],
)
display(
    design_table.style.format(
        {
            "weights": "{:,.0f}",
            "layers with weights": "{:.0f}",
            "seconds to train": "{:.0f}",
            "average precision, summer audit": "{:.3f}",
            "caught at the inspector's false-reject rate": "{:.1%}",
        }
    )
)
res_better = duel_res["p"] < 0.05 and duel_res["only_a"] > duel_res["only_b"]
KEPT = "residual network" if res_better else "plain network (chapter 8)"
explain(
    "Occam's razor: the residual network against the plain one",
    why="ResNet's idea is the shortcut: each block adds its input back to its output, so the block only has to learn a correction, and the gradient has a direct road to the early layers. It is the standard cure for the vanishing gradient of chapter 7 and what "
    "made networks of a hundred layers trainable. Occam's razor says: of two models that do the job equally well, keep the simpler one. A more elaborate design has to earn its place with a measured gain, on the same plates, beyond chance.",
    good="The more complex model is kept only if it is better by more than chance and the gain is worth its cost (more weights, slower, harder to explain).",
    bad="Choosing the fashionable architecture by default, or the one with the best score by 0.2 points on a single run.",
    here=f"Same data, same recipe, same 12 passes. The residual network has {nets.count(res_net):,} weights against {nets.count(plate_net):,} and catches {res_choose['recall']:.1%} of the defective plates of the summer audit at the inspector's false-reject "
    f"rate, against {net_choose['recall']:.1%}. On the {int(defective_choose.sum())} defective plates, the residual network alone catches {duel_res['only_a']} and the plain one alone {duel_res['only_b']} (McNemar p {stats.fmt_p(duel_res['p'])}). "
    f"{'The gain is beyond chance: the residual network is kept.' if res_better else 'That difference is within what chance produces, so the simpler network is kept. With four layers there is no vanishing gradient to cure; shortcuts pay off in much deeper networks.'}",
    plain=f"A fancier design was tried. {'It is better, and it is kept.' if res_better else 'It is not better here, so the simpler one stays.'}",
    topics=["Occam's razor"],
)


# %% [markdown]
# ## 10 · Comparing models with the proper tests
#
# Chapter 8 compared two judges at a time. Here there are four on the same plates, and then four methods across
# several folds. Each situation has its own test, and the usual mistake is to run many pairwise tests and report
# the ones that came out significant.

# %%
chapter("10 · Comparing models")
judges = {
    "the inspector": inspector_said[is_choose],
    "baseline": score_baseline[is_choose] >= cut_baseline,
    "plain network": score_net[is_choose] >= cut_net,
    "residual network": score_res[is_choose] >= cut_res,
}
right = np.column_stack([said == truth_choose for said in judges.values()])
q_test = floor.cochran_q(right, list(judges))
pairs = [(a, b) for i, a in enumerate(judges) for b in list(judges)[i + 1 :]]
pair_tests = [compare.mcnemar(truth_choose, judges[a], judges[b]) for a, b in pairs]
pair_table = pd.DataFrame(
    {
        "only the first is right": [t["only_a"] for t in pair_tests],
        "only the second is right": [t["only_b"] for t in pair_tests],
        "p": [t["p"] for t in pair_tests],
    },
    index=[f"{a} vs {b}" for a, b in pairs],
)
pair_table["p after Holm"] = groups.holm(pair_table["p"].to_numpy())
pair_table["differ"] = pair_table["p after Holm"] < 0.05
display(pd.DataFrame({"right on": q_test.extra["right"]}).style.format("{:.2%}"))
display(pair_table.style.format({"p": "{:.4f}", "p after Holm": "{:.4f}"}))
lost_to_holm = int(((pair_table["p"] < 0.05) & ~pair_table["differ"]).sum())
inspector_note = (
    ""
    if pair_table.loc["the inspector vs plain network", "differ"]
    else "The network against the inspector does not survive the correction here, although chapter 8 found a clear difference: there the question was which defective plates each one catches; here every plate counts, and the two throw away "
    "different sound plates, which adds disagreements that favour neither. "
)
q_test.show(
    "Cochran's Q: are four judges right equally often on the same plates?",
    why="With two judges on the same plates the test is McNemar's. With three or more it is Cochran's Q, which asks one question first: is there any difference at all between the judges? Only if the answer is yes are the pairs examined, with McNemar's test "
    "and a correction for the number of pairs (Holm), because six tests at 5% each would find a 'difference' by luck about once in four studies.",
    good="A significant Q, then pairwise differences that survive the correction and point the same way as the business numbers.",
    bad="Skipping Q and reporting the pairs that happened to give p below 0.05. Or reading 'right on 97% of plates' as good: with 95% sound plates, saying 'sound' to everything is right on 95%.",
    here=f"Verdicts on the {int(is_choose.sum()):,} plates of the summer audit, every judge at the inspector's false-reject rate. Share of plates judged right: {', '.join(f'{k_} {v:.2%}' for k_, v in q_test.extra['right'].items())}. "
    f"Pairs that differ after Holm's correction: {', '.join(pair_table.index[pair_table['differ']]) or 'none'}. {lost_to_holm} pair{'s' if lost_to_holm != 1 else ''} looked significant before the correction and not after. "
    f"{inspector_note}The two networks cannot be told apart, which is what chapter 9 concluded.",
    plain="Four judges, same plates. One overall test says whether they differ at all; only then are they compared two by two, with a penalty for making several comparisons.",
    topics=["Cochran's Q"],
)

# %%
# --- several methods across several folds: Friedman, then Nemenyi
fold_rows = np.random.default_rng(SEED).choice(np.flatnonzero(is_learn), 2400, replace=False)
fold_lots = frames["lot"].to_numpy()[fold_rows]
fold_truth = is_defect[fold_rows]
methods = [
    "one measurement",
    "logistic regression, 12 measurements",
    "gradient boosting, 12 measurements",
    "convolutional network",
]
fold_scores = []
for fold, (tr, te) in enumerate(
    GroupKFold(n_splits=6).split(fold_rows, fold_truth, groups=fold_lots)
):  # whole lots are held out together
    a, b = fold_rows[tr], fold_rows[te]
    logit = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(squash(F.iloc[a]), is_defect[a])
    boost = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, random_state=SEED).fit(F.iloc[a], is_defect[a])
    small_net = nets.build(nets.PlateNet, SEED + fold)
    train.fit(small_net, Xn[a], torch.tensor(class_of[a]).long(), epochs=6, lr=3e-3, seed=SEED + fold, augmenter=mirror)
    fold_scores.append(
        [
            average_precision_score(is_defect[b], s_)
            for s_ in (
                F["strongest odd pixel"].to_numpy()[b],
                logit.predict_proba(squash(F.iloc[b]))[:, 1],
                boost.predict_proba(F.iloc[b])[:, 1],
                1 - train.predict(small_net, Xn[b])[:, 0],
            )
        ]
    )
fold_table = pd.DataFrame(fold_scores, columns=methods, index=[f"fold {i + 1}" for i in range(6)])
fried = repeated.friedman(fold_table)
nem = repeated.nemenyi(fold_table, methods)
display(fold_table.style.format("{:.3f}"))
display(
    nem.style.format({"mean rank a": "{:.2f}", "mean rank b": "{:.2f}", "gap": "{:.2f}", "p": "{:.4f}"}).hide(axis="index")
)
mean_rank = pd.Series(nem.attrs["mean ranks"]).sort_values(ascending=False)
critical = nem.attrs["critical difference"]
fig, ax = plt.subplots(figsize=(7.6, 1.9))
ax.hlines(0, 1, 4, color=GREY, lw=1), ax.scatter(mean_rank.to_numpy(), np.zeros(4), color=BLUE, zorder=5, s=40)
for k_, (name, r_) in enumerate(mean_rank.items()):
    ax.annotate(name, (r_, 0), xytext=(0, 12 if k_ % 2 == 0 else -18), textcoords="offset points", ha="center", fontsize=8)
ax.hlines(0.55, mean_rank.max() - critical, mean_rank.max(), color=ORANGE, lw=2.5), ax.text(
    mean_rank.max() - critical / 2, 0.7, f"critical difference {critical:.2f}", ha="center", fontsize=8, color=ORANGE
)
ax.set_ylim(-0.9, 1.0), ax.set_yticks([]), ax.set_xlim(0.7, 4.3), ax.set_xlabel(
    "mean rank over the six folds (4 = best average precision)"
), ax.grid(False)
plt.show()
apart = nem[nem["differs"]]
fried.show(
    "Friedman and Nemenyi: four methods over six folds",
    why="Scores on different folds are not on the same scale: one fold may simply hold easier plates. The Friedman test avoids the problem by ranking the methods inside each fold and asking whether some method tends to rank higher. If it does, Nemenyi's test "
    "says which pairs are far enough apart: two methods differ when their mean ranks are separated by more than the critical difference.",
    good="A significant Friedman test, and the methods that matter separated by more than the critical difference.",
    bad="Comparing means over folds with a t-test for every pair: the folds share most of their training plates, so their scores are not independent, and the errors add up over the pairs.",
    here=f"Six folds of 2,400 library plates, whole lots held out together; the score is average precision. Mean ranks: {', '.join(f'{k_} {v:.2f}' for k_, v in mean_rank.items())}. The critical difference is {critical:.2f} ranks. "
    f"Pairs further apart than that: {'; '.join(apart['a'] + ' vs ' + apart['b']) or 'none'}. With six folds only the largest gaps can be certified: methods next to each other in rank cannot be separated, however consistently one beats the other. "
    f"Kendall's W measures how much the folds agree on the order.",
    plain=f"Rank the four methods in each of six trials and average the ranks. The network {'is first every time' if mean_rank.iloc[0] == len(methods) else 'has the best average rank'}; the test confirms it beats the weakest method, and says six trials are too few to separate close neighbours.",
)

# %%
# --- a leak that is easy to miss: plates of the same lot on both sides of the split
boost_all = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, random_state=SEED)
learn_rows = np.flatnonzero(is_learn)
learn_lots = frames["lot"].to_numpy()[learn_rows]
by_plate = [
    average_precision_score(
        is_defect[learn_rows[te]],
        boost_all.fit(F.iloc[learn_rows[tr]], is_defect[learn_rows[tr]]).predict_proba(F.iloc[learn_rows[te]])[:, 1],
    )
    for tr, te in KFold(6, shuffle=True, random_state=SEED).split(learn_rows)
]
by_lot = [
    average_precision_score(
        is_defect[learn_rows[te]],
        boost_all.fit(F.iloc[learn_rows[tr]], is_defect[learn_rows[tr]]).predict_proba(F.iloc[learn_rows[te]])[:, 1],
    )
    for tr, te in GroupKFold(6).split(learn_rows, groups=learn_lots)
]
lot_stain = pd.Series(label[is_learn] == "stain").groupby(learn_lots).agg(["mean", "size"])
leak_gap = float(np.mean(by_plate) - np.mean(by_lot))
explain(
    "Folds by plate or folds by lot?",
    why="Plates of one lot come from the same coil of metal and were brushed with the same setting; they resemble each other more than plates of different lots. If a lot is split between the training and the test side of a fold, the model is tested on plates "
    "whose siblings it has seen, and the score flatters it. Holding out whole lots tests what will actually happen: a new lot arrives.",
    good="The two ways of cutting folds give about the same score: lots do not carry much that the model could memorise.",
    bad="A clearly higher score with plates shuffled freely: the model has learned lots, and the optimistic number will not survive the next delivery of metal.",
    here=f"Gradient boosting on the twelve measurements, six folds of the whole library. Plates shuffled freely: average precision {np.mean(by_plate):.3f}. Whole lots held out: {np.mean(by_lot):.3f}. The difference is {leak_gap:+.3f}, "
    f"{'no larger than the spread between folds' if abs(leak_gap) <= 1.5 * np.std(by_lot) else 'larger than the spread between folds'} ({np.std(by_lot):.3f}): no leak through the lots shows up with these measurements. The lots do differ: the share of stained plates per lot runs from {lot_stain['mean'].min():.0%} to "
    f"{lot_stain['mean'].max():.0%} in the library. Every fold in this notebook holds out whole lots, and the split between learning, choosing and exam is by date, which keeps lots together as well.",
    plain="Plates from the same batch look alike. Testing a model on batches it has already seen part of makes it look better than it is, so whole batches are kept out.",
)


# %% [markdown]
# ## 11 · Where is the defect? Boxes and pixels
#
# 'Defective' is enough to reject a plate. Two more questions are worth money. How large is the defect? A small
# scratch or stain can be polished out for a quarter of the price of a new plate. And where is it? A scratch that
# is always in the same place points at a machine. A classifier answers neither. A detector draws a box around
# each defect and names it; a segmentation network marks its pixels.

# %%
chapter("11 · Locating the defect")
summer = is_choose | cracks_choose
outlined = frames["outlined"].to_numpy()
lab_box = [
    locate.lab_boxes(b) if o else [] for b, o in zip(true_boxes, outlined)
]  # the boxes the lab drew: a pixel of margin, never thinner than six pixels
det_rows = np.r_[
    np.flatnonzero(is_learn & outlined),
    np.random.default_rng(SEED).choice(np.flatnonzero(is_learn & ~is_defect), 700, replace=False),
]
detector = nets.build(nets.Detector, SEED)
history_det = locate.fit_detector(
    detector, Xn[det_rows], locate.grid_targets([lab_box[i] for i in det_rows], KINDS), epochs=20, seed=SEED
)
summer_rows = np.flatnonzero(summer)
found = locate.detect(detector, Xn[summer_rows], KINDS)


def as_array(items, kind=None):
    return np.array(
        [[b["x0"], b["y0"], b["x1"], b["y1"]] for b in items if kind is None or b["kind"] == kind], float
    ).reshape(-1, 4)


def pruned(candidates, overlap=0.3):
    """Non-maximum suppression: of several boxes on the same defect, keep the most confident."""
    if not candidates:
        return []
    keep = vi.nms(np.array([c["box"] for c in candidates]), np.array([c["score"] for c in candidates]), overlap)
    return [candidates[j] for j in keep]


kept = [pruned(c) for c in found]
truth_boxes = {kind: {j: as_array(lab_box[i], kind) for j, i in enumerate(summer_rows)} for kind in KINDS}
truth_any = {j: as_array(lab_box[i]) for j, i in enumerate(summer_rows)}
det_by_kind = {
    kind: [(j, d["score"], d["box"]) for j, items in enumerate(kept) for d in items if d["kind"] == kind] for kind in KINDS
}
det_any = [(j, d["score"], d["box"]) for j, items in enumerate(kept) for d in items]
map50, map_strict = vi.mean_ap(det_by_kind, truth_boxes, (0.5,)), vi.mean_ap(
    det_by_kind, truth_boxes, tuple(np.arange(0.5, 0.96, 0.05))
)
map30 = vi.mean_ap(det_by_kind, truth_boxes, (0.3,))
ap_any = vi.average_precision(det_any, truth_any, 0.5)
raw_count, kept_count = sum(len(c) for c in found), sum(len(c) for c in kept)
shown = (
    example(summer & (label == "scratch") & visible, 2, 51)
    + example(summer & (label == "stain") & visible, 2, 52)
    + example(cracks_choose, 2, 53)
    + example(is_choose & ~is_defect, 1, 54)
    + example(hidden["roller"][plate_of] & is_choose & is_defect, 1, 55)
)
position = {int(i): j for j, i in enumerate(summer_rows)}
drawn = [
    [(b["x0"], b["y0"], b["x1"], b["y1"], "#00d68f") for b in lab_box[i]]
    + [(*d["box"], "#ff8a3d") for d in kept[position[i]] if d["score"] > 0.3]
    for i in shown
]
show_plates(
    [pictures[i] for i in shown],
    [
        label[i].replace("good", "sound")
        + "".join(f"\n{d['kind']} {d['score']:.0%}" for d in kept[position[i]][:1] if d["score"] > 0.3)
        for i in shown
    ],
    columns=8,
    size=1.45,
    boxes=drawn,
    suptitle="Green: the box the lab drew.  Orange: the detector's box, with the kind it names and its confidence.\n",
)
one = position[shown[2]]
iou_example = (
    float(vi.box_iou(np.array([kept[one][0]["box"]]), truth_any[one]).max())
    if kept[one] and len(truth_any[one])
    else float("nan")
)
explain(
    "Object detection, IoU and mAP",
    why="A detector answers 'what and where' in one pass. This one works in the manner of YOLO: the picture is cut into an 8 x 8 grid, and every cell says whether the centre of a defect falls in it, how wide and tall its box is, and what kind it is. Overlapping "
    "answers for the same defect are then pruned. A box is judged by IoU, intersection over union: the area the predicted and the true box share, divided by the area they cover together; 1 is a perfect match and 0.5 is the usual bar for 'found'. "
    "Average precision (AP) summarises, for one kind, how many boxes are right as the confidence threshold is lowered; mAP is the mean of the APs over the kinds.",
    good="An mAP at IoU 0.5 above 0.7 or so for a model that will be trusted with locations; the stricter average over IoU 0.5 to 0.95 rewards boxes that fit tightly.",
    bad="Low AP on thin objects is common and partly an artefact: for a box six pixels wide, an error of two pixels already drops the IoU below 0.5.",
    here=f"The detector ({nets.count(detector):,} weights) was trained from zero in {history_det['seconds']:.0f} seconds on the {int((is_learn & outlined).sum()):,} library plates the lab had boxed, plus 700 sound ones. On the summer audit and crack file: AP at IoU 0.5 is "
    f"{', '.join(f'{k_} {v:.2f}' for k_, v in map50['per_class'].items())}, so mAP@0.5 = {map50['mAP']:.2f}; at the looser IoU 0.3 it is {map30['mAP']:.2f}, and averaged over IoU 0.5 to 0.95, {map_strict['mAP']:.2f}. Ignoring the kind, AP@0.5 is "
    f"{ap_any['AP']:.2f}. Pruning kept {kept_count:,} of {raw_count:,} candidate boxes. In the third picture the detector's box overlaps the lab's with IoU {iou_example:.2f}. Stains, compact, are located well; scratches and cracks are thin, so their "
    f"boxes are mostly found but seldom tight, as the gap between IoU 0.3 and 0.5 shows. This is a miniature trained on 1,700 pictures; a production detector starts from a network pre-trained on a very large collection, which this project does not download.",
    plain="The detector draws a box around each defect and names it. It finds stains well and thin scratches roughly. Its boxes are good enough to say which part of the plate is affected, not to measure the defect.",
    topics=["object detection (YOLO or Faster R-CNN)", "IoU", "mAP (detection)"],
)

# %%
# --- pixels: a small U-Net
seg_rows = np.r_[
    np.flatnonzero(is_learn & outlined),
    np.random.default_rng(SEED + 1).choice(np.flatnonzero(is_learn & ~is_defect), 300, replace=False),
]
outline = lambda i: locate.lab_outline(true_masks[i]) if outlined[i] else np.zeros((64, 64), np.uint8)  # noqa: E731
seg_target = torch.from_numpy(np.stack([outline(i) for i in seg_rows])).float().unsqueeze(1)
quick = np.random.default_rng(SEED).choice(len(seg_rows), 500, replace=False)
judged = np.flatnonzero(summer & outlined & np.isin(label, KINDS))
skip_dice = {}
for skips in (True, False):  # a short run with and without the shortcuts that give U-Net its name
    trial = nets.build(nets.UNet, SEED, skips=skips)
    locate.fit_unet(trial, Xn[seg_rows[quick]], seg_target[quick], epochs=6, seed=SEED)
    said = locate.segment(trial, Xn[judged]) > 0.5
    skip_dice[skips] = np.array([vi.dice(said[j], outline(i)) for j, i in enumerate(judged)])
skip_test = repeated.wilcoxon_signed(skip_dice[True], skip_dice[False])
unet = nets.build(nets.UNet, SEED)
history_seg = locate.fit_unet(unet, Xn[seg_rows], seg_target, epochs=8, seed=SEED)
prob_summer = locate.segment(unet, Xn[judged])
mask_said = prob_summer > 0.5
seg_scores = pd.DataFrame(
    {
        "kind": label[judged],
        "Dice vs the lab's outline": [vi.dice(mask_said[j], outline(i)) for j, i in enumerate(judged)],
        "IoU vs the lab's outline": [vi.mask_iou(mask_said[j], outline(i)) for j, i in enumerate(judged)],
        "Dice vs the true pixels": [vi.dice(mask_said[j], true_masks[i] > 0) for j, i in enumerate(judged)],
        "classical threshold, Dice vs outline": [vi.dice(feat.rough_mask(pictures[i]), outline(i)) for i in judged],
    }
)
seg_table = pd.concat(
    [
        seg_scores.groupby("kind").mean(numeric_only=True).reindex(list(KINDS)),
        seg_scores.mean(numeric_only=True).to_frame("all").T,
    ]
)
display(seg_table.style.format("{:.3f}"))
picks = [
    int(np.flatnonzero(judged == i)[0])
    for i in example(summer & outlined & (label == "scratch") & visible, 2, 61)
    + example(summer & outlined & (label == "stain") & visible, 2, 62)
    + example(cracks_choose, 2, 63)
]
fig, axes = plt.subplots(3, 6, figsize=(9.6, 5.0))
for col, q in enumerate(picks):
    i = judged[q]
    axes[0, col].imshow(pictures[i], cmap="gray", vmin=0, vmax=255), axes[0, col].set_title(
        label[i].replace("good", "sound"), fontsize=8.5
    )
    axes[1, col].imshow(outline(i), cmap="gray_r"), axes[1, col].set_title(
        "lab's outline" if col == 0 else "", fontsize=8.5
    )
    axes[2, col].imshow(prob_summer[q], cmap="magma", vmin=0, vmax=1), axes[2, col].set_title(
        f"U-Net, Dice {vi.dice(mask_said[q], outline(i)):.2f}", fontsize=8.5
    )
for ax in axes.ravel():
    ax.axis("off")
fig.tight_layout()
plt.show()
same_thing = 2 * seg_table.loc["all", "IoU vs the lab's outline"] / (1 + seg_table.loc["all", "IoU vs the lab's outline"])
explain(
    "Segmentation with a U-Net, and the Dice coefficient",
    why="A segmentation network answers for every pixel: defect or not. U-Net does it in two halves. The first shrinks the picture step by step, so that each position sees a wide area and can tell what is there. The second enlarges it back to full size to say "
    "where. Shrinking loses fine detail, so each enlarging step also receives the map of the same size from the first half (the shortcuts drawn as the horizontal bars of the U). The result is judged by Dice: twice the pixels marked by both the network "
    "and the reference, divided by the pixels marked by one plus the pixels marked by the other. IoU is the same idea with a harsher scale: Dice = 2 IoU / (1 + IoU).",
    good="Dice above 0.8 on compact objects. On thin ones, 0.7 is already good: a line two pixels wide marked one pixel off loses half its overlap.",
    bad="Reporting pixel accuracy. Defects cover 2% of a plate, so a network that marks nothing is 98% accurate. Dice ignores the sound pixels both agree on.",
    here=f"The U-Net has {nets.count(unet):,} weights and trains in {history_seg['seconds']:.0f} seconds on {int((is_learn & outlined).sum()):,} outlined plates plus 300 sound ones. On {len(judged)} defective plates of the summer: Dice "
    f"{seg_table.loc['all'].iloc[0]:.2f} against the lab's outlines ({', '.join(f'{k_} {seg_table.loc[k_].iloc[0]:.2f}' for k_ in KINDS)}), IoU {seg_table.loc['all'].iloc[1]:.2f}. A classical threshold on the picture minus its horizontal average reaches "
    f"{seg_table.loc['all'].iloc[3]:.2f}. Against the pixels that are truly defective, which only the simulator knows, the U-Net's Dice is {seg_table.loc['all'].iloc[2]:.2f}: the technicians outline generously, one pixel wider than the defect, "
    f"and the network has faithfully learned their habit. A measurement taken from its masks must be calibrated (next cell). The shortcuts, tested in a short run of 6 passes on 500 plates: Dice {skip_dice[True].mean():.3f} with them, "
    f"{skip_dice[False].mean():.3f} without (Wilcoxon signed-rank p {stats.fmt_p(skip_test.p)}).",
    plain=f"The U-Net colours in the defect. It follows the technicians' outlines best on {seg_table.iloc[:3, 0].idxmax()}s and least well on {seg_table.iloc[:3, 0].idxmin()}s, and it has picked up their habit of drawing a little too wide.",
    topics=["image segmentation (U-Net)", "Dice coefficient"],
)

# %%
# --- what the pixels are worth: boxes from masks, the size of a defect, and where defects sit on the plate
prob_all_summer = locate.segment(unet, Xn[summer_rows])
mask_boxes = [locate.boxes_from_mask(p) for p in prob_all_summer]
ap_from_masks = vi.average_precision(
    [(j, b["score"], b["box"]) for j, items in enumerate(mask_boxes) for b in items], truth_any, 0.5
)
area_true = (true_masks > 0).reshape(len(true_masks), -1).sum(1)
area_said = (prob_summer > 0.5).reshape(len(judged), -1).sum(1)
kind_said = np.array(CLASSES)[
    proba[judged][:, 1:].argmax(1) + 1
]  # the kind the classifier finds most likely, among the three kinds of defect
size_fit = {
    k_: np.polyfit(area_said[kind_said == k_], area_true[judged][kind_said == k_], 1) for k_ in KINDS
}  # the lab measured the real size of these defects under the microscope: that is the calibration set
calibrated = lambda kinds, areas: np.array([np.polyval(size_fit[k_], a) for k_, a in zip(kinds, areas)])  # noqa: E731
marked_ratio = {
    k_: float(np.median(area_said[label[judged] == k_] / np.maximum(area_true[judged][label[judged] == k_], 1)))
    for k_ in KINDS
}
LIMIT = SPEC["rework_max_area"]
can_rework = lambda kinds, areas: np.array([k_ in LIMIT and a <= LIMIT[k_] for k_, a in zip(kinds, areas)])  # noqa: E731
truly_small = can_rework(true_kind[judged], area_true[judged])
said_small = can_rework(kind_said, calibrated(kind_said, area_said))
said_small_raw = can_rework(kind_said, area_said)
rework_scores, rework_raw = vi.binary_scores(truly_small, said_small), vi.binary_scores(truly_small, said_small_raw)
line_b_before = np.flatnonzero(
    summer & (line_f == "B") & (date_f < EVENTS["roller"]["start"]).to_numpy() & (score_net >= cut_net)
)
line_b_after = np.flatnonzero(
    summer & (line_f == "B") & (date_f >= EVENTS["roller"]["start"]).to_numpy() & (score_net >= cut_net)
)
others_after = np.flatnonzero(
    summer & (line_f != "B") & (date_f >= EVENTS["roller"]["start"]).to_numpy() & (score_net >= cut_net)
)
heat = {
    name: (locate.segment(unet, Xn[rows]) > 0.5).mean(0)
    for name, rows in (
        ("line B, before 17 August", line_b_before),
        ("line B, from 17 August", line_b_after),
        ("lines A and C, from 17 August", others_after),
    )
}
fig, axes = plt.subplots(1, 4, figsize=(11.6, 2.9), gridspec_kw={"width_ratios": [1.15, 1, 1, 1]})
for k_, colour in zip(KINDS, (BLUE, ORANGE, GREEN)):
    axes[0].scatter(area_said[kind_said == k_], area_true[judged][kind_said == k_], s=8, alpha=0.5, color=colour)
    axes[0].plot(
        [0, 330],
        np.polyval(size_fit[k_], [0, 330]),
        color=colour,
        lw=1.2,
        label=f"{k_}: {size_fit[k_][0]:.2f} true per marked",
    )
axes[0].plot([0, 330], [0, 330], color=GREY, ls=":", lw=1), axes[0].set_xlabel("pixels marked by the U-Net"), axes[
    0
].set_ylabel("pixels truly defective"), axes[0].set_ylim(-15, 480), axes[0].legend(
    frameon=False, fontsize=7.5, loc="upper left"
), axes[
    0
].set_title(
    "Size needs calibrating", fontsize=9.5
)
for ax, (name, grid_) in zip(axes[1:], heat.items()):
    ax.imshow(grid_, cmap="magma", vmin=0, vmax=max(0.25, float(max(h_.max() for h_ in heat.values())))), ax.set_title(
        name, fontsize=9
    ), ax.axis("off")
fig.tight_layout()
plt.show()
column_share = heat["line B, from 17 August"].mean(0)
band = int(column_share.argmax())
band_share = float(column_share[max(band - 3, 0) : band + 4].sum() / column_share.sum())
band_before = float(
    heat["line B, before 17 August"].mean(0)[max(band - 3, 0) : band + 4].sum()
    / max(heat["line B, before 17 August"].mean(0).sum(), 1e-9)
)
explain(
    "What locating buys: polish or scrap, and which machine to repair",
    why="Three uses of the masks. First, boxes can be read off a mask (one box per marked patch), which gives a second detector for free. Second, the number of marked pixels is the size of the defect, and size decides whether a plate is polished or scrapped. "
    "Third, adding up the masks of many plates shows where on the plate defects occur: a defect made by a machine has an address.",
    good="A size estimate that sorts 'small enough to polish' from 'too large' correctly, and a map that is flat when defects are random and shows a shape when they are not.",
    bad="Using the raw pixel count of a network trained on generous outlines: every defect looks larger than it is, and plates that could be polished are scrapped.",
    here=f"Boxes read from the U-Net's masks reach an AP@0.5 of {ap_from_masks['AP']:.2f} ignoring the kind, against {ap_any['AP']:.2f} for the detector: for thin defects, marking pixels first is the {'better' if ap_from_masks['AP'] > ap_any['AP'] else 'weaker'} "
    f"way to a box. Size: the masks mark a scratch at {marked_ratio['scratch']:.1f} times its true size and a stain at {marked_ratio['stain']:.1f} times: a margin of one pixel adds far more to a thin line than to a blob. After a straight-line calibration per kind on these {len(judged)} plates, 'small enough to polish' (a scratch up to {LIMIT['scratch']} pixels, a stain up to "
    f"{LIMIT['stain']}) is decided with precision {rework_scores['precision']:.0%} and recall {rework_scores['recall']:.0%}; with the raw count the recall would be {rework_raw['recall']:.0%}. Location: on line B, {band_share:.0%} of the marked pixels since "
    f"17 August fall in a vertical band seven pixels wide around column {band} (before: {band_before:.0%}; seven columns of 64 hold 11% of a plate). The plates of the other lines show no band. Something on line B touches every plate at the same "
    f"place along its direction of travel: that is the signature of a roller, and it is the piece of information the control chart of chapter 4 could not give.",
    plain="Knowing where the defect is, and how big, does two things. Small defects can be polished instead of throwing the plate away. And when all the scratches of one line fall on the same stripe, maintenance knows which roller to change.",
)


# %% [markdown]
# ## 12 · The defect nobody has seen: learning what 'sound' looks like
#
# The classifier knows three kinds of defect because it was shown examples of three kinds. A new alloy, a new
# tool, a new supplier can bring a fourth, and there will be no examples of it on the day it appears. Anomaly
# detection turns the problem round: learn only what a sound plate looks like, and flag whatever does not fit.
# Four methods are compared. None of them is shown a single defective plate.

# %%
chapter("12 · Unknown defects")
sound_rows = np.flatnonzero(is_learn & ~is_defect)
ae_rows = np.random.default_rng(SEED).choice(sound_rows, 2500, replace=False)
autoencoder = nets.build(nets.AutoEncoder, SEED)
history_ae = imagine.fit_autoencoder(autoencoder, Xn[ae_rows], epochs=6, seed=SEED)
error_map, ae_score_part = imagine.redraw_error(autoencoder, Xn[brushed_rows])
score_ae = np.full(len(frames), np.nan)
score_ae[brushed_rows] = ae_score_part
ODD = [name for name in feat.NAMES if name != "mean grey"]  # the lamp must not count as an anomaly
scaler_odd = StandardScaler().fit(squash(F.loc[sound_rows, ODD]))
z_sound, z_all = scaler_odd.transform(squash(F.loc[sound_rows, ODD])), scaler_odd.transform(
    squash(F.loc[brushed_rows, ODD])
)
odd_models = {
    "Isolation Forest": IsolationForest(n_estimators=200, random_state=SEED).fit(z_sound),
    "LOF (local outlier factor)": LocalOutlierFactor(n_neighbors=30, novelty=True).fit(z_sound),
    "One-Class SVM": OneClassSVM(nu=0.02, gamma="scale").fit(z_sound),
}
odd_scores = {"autoencoder (redraw error)": score_ae}
for name, model in odd_models.items():
    odd_scores[name] = np.full(len(frames), np.nan)
    odd_scores[name][brushed_rows] = -model.score_samples(z_all)  # the sign is turned so that higher always means odder
odd_cut = {
    name: at_false_reject_rate(s_[is_choose], truth_choose, inspector_false_reject) for name, s_ in odd_scores.items()
}
odd_table = pd.DataFrame(
    {
        name: {
            "AUC, summer audit": roc_auc_score(truth_choose, s_[is_choose]),
            **{f"{k_} caught": float((s_[summer & (label == k_)] >= odd_cut[name]).mean()) for k_ in KINDS},
        }
        for name, s_ in odd_scores.items()
    }
).T
odd_table.loc["the classifier of chapter 8 (was shown defects)"] = {
    "AUC, summer audit": roc_auc_score(truth_choose, score_net[is_choose]),
    **{f"{k_} caught": float(caught_by_kind.loc[k_, "the network"]) for k_ in KINDS},
}
display(odd_table.style.format({"AUC, summer audit": "{:.3f}", **{f"{k_} caught": "{:.0%}" for k_ in KINDS}}))
position_b = {int(i): j for j, i in enumerate(brushed_rows)}
shown = (
    example(summer & (label == "scratch") & visible, 1, 71)
    + example(summer & (label == "stain") & visible, 2, 72)
    + example(cracks_choose, 1, 73)
    + example(is_choose & ~is_defect, 2, 74)
)
with torch.no_grad():
    redrawn = autoencoder.eval()(Xn[shown])[:, 0].numpy()
fig, axes = plt.subplots(3, 6, figsize=(9.6, 5.0))
for col, i in enumerate(shown):
    axes[0, col].imshow(Xn[i, 0].numpy(), cmap="gray", vmin=-3, vmax=3), axes[0, col].set_title(
        label[i].replace("good", "sound"), fontsize=8.5
    )
    axes[1, col].imshow(redrawn[col], cmap="gray", vmin=-3, vmax=3), axes[1, col].set_title(
        "redrawn" if col == 0 else "", fontsize=8.5
    )
    axes[2, col].imshow(error_map[position_b[i]], cmap="magma", vmin=0, vmax=4), axes[2, col].set_title(
        f"error; score {score_ae[i]:.1f} (alarm at {odd_cut['autoencoder (redraw error)']:.1f})", fontsize=7.5
    )
for ax in axes.ravel():
    ax.axis("off")
fig.tight_layout()
plt.show()
ae_line = odd_table.loc["autoencoder (redraw error)"]
best_classic = odd_table.iloc[1:4]["AUC, summer audit"].idxmax()
lamp_check = {ln: float(np.median(score_ae[is_choose & ~is_defect & (line_f == ln)])) for ln in "ABC"}
explain(
    "Four ways to flag what does not look sound",
    why="An autoencoder is a network trained to copy its input through a narrow middle. Shown only sound plates, it learns to redraw brushing; a crack is not something it has learned to draw, so where the crack is, the copy differs from the original. The size of "
    "that difference is the anomaly score. The three other methods work on the twelve measurements of chapter 5 instead of pixels. Isolation Forest cuts the data with random splits and scores a plate by how few cuts isolate it (odd plates stand "
    "alone quickly). LOF, the local outlier factor, compares how crowded a plate's neighbourhood is with how crowded its neighbours' neighbourhoods are. One-Class SVM draws a frontier around the sound plates and scores a plate by its distance outside.",
    good="Defects score far above sound plates without any defect having been shown. The method must also stay quiet when only the lamp or the brushing strength changes.",
    bad="A detector that flags every unusual-but-fine plate (a different lot, an older lamp), or one that happily redraws the defect: an autoencoder with too wide a middle copies anything, and learns nothing about what is normal.",
    here=f"Trained on sound library plates only (the autoencoder on 2,500 of them in {history_ae['seconds']:.0f} seconds; the three others on all {len(sound_rows):,}), alarm level set to reject {inspector_false_reject:.1%} of sound summer plates. "
    f"The autoencoder catches {ae_line['crack caught']:.0%} of cracks, {ae_line['scratch caught']:.0%} of scratches and {ae_line['stain caught']:.0%} of stains: only what is both thin and strongly contrasted stands out from its copy. A soft stain is "
    f"redrawn without trouble because it is smooth (third row of the figure), and a faint scratch is lost among the brushing streaks, which the network cannot redraw exactly either. Of the three classical detectors the best is {best_classic} (AUC {odd_table.loc[best_classic, 'AUC, summer audit']:.3f}); the classifier, which was shown defects, "
    f"reaches {odd_table.iloc[-1, 0]:.3f}. Nobody should expect a method that has never seen a defect to beat one that has, on the defects it has seen. The lamp: the median score of sound plates is "
    f"{', '.join(f'line {ln} {v:.2f}' for ln, v in lamp_check.items())}, so line C's darker pictures are not flagged. These detectors have not yet been asked the question they exist for. It comes in the exam, with a defect that appeared in October.",
    plain="These four methods learn what a good plate looks like and raise a hand when something does not fit. On defects the classifier already knows, they are worse than the classifier. Their job is the defect nobody has taught the classifier.",
    topics=["autoencoder for anomalies", "Isolation Forest", "LOF (local outlier factor)", "One-Class SVM"],
)


# %% [markdown]
# ## 13 · The rare defect: can a machine draw more cracks?
#
# Cracks are the costliest defect and the rarest: the library holds a few dozen. Three families of generative
# models promise to draw new examples from few: the variational autoencoder (VAE), the generative adversarial
# network (GAN) and the diffusion model. Each is built here in miniature and trained on the cracks of the library.
# The test is not whether the pictures look nice. It is whether a classifier trained with them finds more real
# cracks, compared with the cheapest alternative: cutting out the real cracks and pasting them elsewhere.
#
# One design choice makes the task feasible at this scale: the models draw only the crack (how much darker each
# pixel is than its surroundings, inside the lab's outline), not the whole plate. A generated crack is then pasted
# on a real sound plate. The brushing, which is hard to draw, does not have to be invented.

# %%
chapter("13 · Generating rare defects")
PATCH = 32


def corner(box):
    """Top-left corner of the 32 x 32 patch centred on a box, kept inside the plate."""
    cx, cy = (box["x0"] + box["x1"]) // 2, (box["y0"] + box["y1"]) // 2
    return int(np.clip(cx - PATCH // 2, 0, 64 - PATCH)), int(np.clip(cy - PATCH // 2, 0, 64 - PATCH))


def patch_of(i, kind):
    x0, y0 = corner(next(b for b in true_boxes[i] if b["kind"] == kind))
    return pictures[i][y0 : y0 + PATCH, x0 : x0 + PATCH].astype(np.float32) / 255


def crack_layer(i):
    """The crack alone: grey level minus the level around it, kept only inside the lab's outline. Zero everywhere else."""
    x0, y0 = corner(next(b for b in true_boxes[i] if b["kind"] == "crack"))
    p = pictures[i][y0 : y0 + PATCH, x0 : x0 + PATCH].astype(np.float32) / 255
    inside = cv2.GaussianBlur(
        locate.lab_outline(true_masks[i] == render.KIND_ID["crack"])[y0 : y0 + PATCH, x0 : x0 + PATCH].astype(np.float32),
        (0, 0),
        0.8,
    )
    return (p - cv2.blur(p, (9, 9))) * inside


def sound_patches(rows, n, seed):
    r = np.random.default_rng(seed)
    pick, xs, ys = r.choice(rows, n), r.integers(0, 64 - PATCH + 1, n), r.integers(0, 64 - PATCH + 1, n)
    return np.stack([pictures[i][y : y + PATCH, x : x + PATCH] for i, x, y in zip(pick, xs, ys)]).astype(np.float32) / 255


INK_SCALE = 0.12  # a typical depth of a crack, used to bring the layers to a convenient range for the networks
crack_rows = [i for i in np.flatnonzero(is_learn & (label == "crack")) if any(b["kind"] == "crack" for b in true_boxes[i])]
layers_real = np.stack([crack_layer(i) for i in crack_rows])
layers_t = torch.from_numpy(layers_real / INK_SCALE).unsqueeze(1)
layers_t = torch.cat(
    [layers_t, layers_t.flip(2), layers_t.flip(3), layers_t.flip(2).flip(3)]
)  # a mirrored crack is still a crack: four times the examples for free
N_NEW = 300
vae = nets.build(nets.VAE, SEED)
history_vae = imagine.fit_vae(vae, layers_t, steps=500, beta=0.5, seed=SEED)
forger, detective = nets.build(nets.Generator, SEED), nets.build(nets.Critic, SEED + 1, width=12)
history_gan = imagine.fit_gan(forger, detective, layers_t, steps=550, seed=SEED)
schedule = imagine.noise_schedule(100)
denoiser = nets.build(nets.Denoiser, SEED)
history_dif = imagine.fit_diffusion(denoiser, layers_t, schedule, steps=500, seed=SEED)
t_sample = time.time()
drawn_dif, stages = imagine.sample_diffusion(denoiser, schedule, N_NEW, seed=SEED, keep=(99, 60, 30, 10, 0))
sampling_seconds = time.time() - t_sample
generated = {
    "VAE": imagine.sample_vae(vae, N_NEW, seed=SEED).numpy()[:, 0],
    "GAN": imagine.sample_gan(forger, N_NEW, seed=SEED).numpy()[:, 0],
    "diffusion": drawn_dif.numpy()[:, 0],
}
as_grey = lambda arr: np.clip((0.55 + arr * INK_SCALE) * 255, 0, 255)  # noqa: E731
show_plates(
    [
        as_grey(a)
        for src in (layers_t.numpy()[:, 0], generated["VAE"], generated["GAN"], generated["diffusion"])
        for a in src[:10]
    ],
    columns=10,
    size=0.95,
    suptitle="Rows: real cracks from the library; drawn by the VAE; by the GAN; by the diffusion model",
)
show_plates(
    [as_grey(stages[t][j, 0].numpy()) for j in range(2) for t in (99, 60, 30, 10, 0)],
    [f"step {t}" for _ in range(2) for t in (99, 60, 30, 10, 0)],
    columns=10,
    size=0.95,
    suptitle="Diffusion: from pure noise to a crack, removing a little noise at each of 100 steps",
)

# %%
# --- are the drawings new, and are they any use?
flat_real = layers_t.flatten(1).numpy()


def nearest_real(batch):
    """Distance from each drawing to the closest real crack (mirrored copies included)."""
    d = ((batch.reshape(len(batch), 1, -1) - flat_real[None, :, :]) ** 2).sum(-1)
    return np.sqrt(d.min(1))


real_to_real = np.sqrt(
    np.partition(((flat_real[:, None, :] - flat_real[None, :, :]) ** 2).sum(-1), 4, axis=1)[:, 4]
)  # skip a crack's own four mirror images
novelty = {name: float(np.median(nearest_real(g)) / np.median(real_to_real)) for name, g in generated.items()}
ink = {
    name: float(np.abs(g).sum((1, 2)).mean() / np.abs(layers_t.numpy()[:, 0]).sum((1, 2)).mean())
    for name, g in generated.items()
}
sound_learn, scratch_learn = np.flatnonzero(is_learn & ~is_defect), [
    i for i in np.flatnonzero(is_learn & (label == "scratch"))[:500] if any(b["kind"] == "scratch" for b in true_boxes[i])
]
sound_summer, scratch_summer = np.flatnonzero(is_choose & ~is_defect), [
    i for i in np.flatnonzero(is_choose & (label == "scratch")) if any(b["kind"] == "scratch" for b in true_boxes[i])
]
real_cracks = np.stack([patch_of(i, "crack") for i in crack_rows])
negatives = np.r_[
    sound_patches(sound_learn, 1500, 1), np.stack([patch_of(i, "scratch") for i in scratch_learn])
]  # scratches are the hard case: thin lines that are not cracks
held_cracks = np.stack(
    [patch_of(i, "crack") for i in np.flatnonzero(cracks_choose) if any(b["kind"] == "crack" for b in true_boxes[i])]
)
held_others = np.r_[sound_patches(sound_summer, 2500, 2), np.stack([patch_of(i, "scratch") for i in scratch_summer])]
held_x = (torch.from_numpy(np.r_[held_cracks, held_others]).unsqueeze(1) - MEAN) / STD
held_y = np.r_[np.ones(len(held_cracks)), np.zeros(len(held_others))].astype(bool)
on_plates = lambda layers, seed: np.clip(sound_patches(sound_learn, len(layers), seed) + layers * INK_SCALE, 0, 1).astype(
    np.float32
)  # noqa: E731
fresh = []
for k_ in range(N_NEW):  # what only a simulator can provide: 300 more real cracks, as a ceiling
    d = render.describe(np.random.default_rng([SEED, 99, k_]), "crack")
    img, _, bx = render.plate(10_000_000 + k_, SEED, defects=[d])
    x0, y0 = corner(bx[0])
    fresh.append(img[y0 : y0 + PATCH, x0 : x0 + PATCH].astype(np.float32) / 255)
pick_real = np.random.default_rng(SEED).integers(0, len(layers_t), N_NEW)
extras = {
    "real cracks only": None,
    "+ 300 copies of real cracks pasted on other plates": on_plates(layers_t.numpy()[pick_real, 0], 3),
    "+ 300 drawn by the VAE": on_plates(generated["VAE"], 4),
    "+ 300 drawn by the GAN": on_plates(generated["GAN"], 5),
    "+ 300 drawn by the diffusion model": on_plates(generated["diffusion"], 6),
    "+ 300 more real cracks (simulator only)": np.stack(fresh),
}
gen_scores, gen_table = {}, {}
for name, extra in extras.items():
    pos = real_cracks if extra is None else np.r_[real_cracks, extra]
    px = (torch.from_numpy(np.r_[pos, negatives]).unsqueeze(1) - MEAN) / STD
    py = torch.tensor(np.r_[np.ones(len(pos)), np.zeros(len(negatives))]).long()
    runs = []
    for s_ in range(3):
        reader = nets.build(nets.Critic, SEED + s_, width=12, out=2)
        train.fit(
            reader,
            px,
            py,
            epochs=5,
            lr=2e-3,
            seed=SEED + s_,
            weight=torch.tensor([1.0, len(negatives) / len(pos)]),
            augmenter=mirror,
        )
        runs.append(train.predict(reader, held_x)[:, 1])
    gen_scores[name] = np.mean(runs, axis=0)
    cuts = [np.quantile(r_[~held_y], 0.99) for r_ in runs]
    gen_table[name] = {
        "average precision": float(np.mean([average_precision_score(held_y, r_) for r_ in runs])),
        "spread over 3 starts": float(np.std([average_precision_score(held_y, r_) for r_ in runs])),
        "real cracks caught at 1% false alarms": float(np.mean([(r_[held_y] >= c).mean() for r_, c in zip(runs, cuts)])),
    }
gen_frame = pd.DataFrame(gen_table).T
display(
    gen_frame.style.format(
        {"average precision": "{:.3f}", "spread over 3 starts": "{:.3f}", "real cracks caught at 1% false alarms": "{:.0%}"}
    )
)
PASTE = "+ 300 copies of real cracks pasted on other plates"
best_gen = gen_frame.iloc[2:5]["average precision"].idxmax()
ap_gap = lambda y, a, b: average_precision_score(y, a) - average_precision_score(y, b)  # noqa: E731
gap_point = float(ap_gap(held_y, gen_scores[best_gen], gen_scores[PASTE]))  # on the scores averaged over the three starts
gap_lo, gap_hi, _ = stats.bootstrap_ci(ap_gap, held_y, gen_scores[best_gen], gen_scores[PASTE], n_boot=600, seed=SEED)
fig, ax = plt.subplots(figsize=(8.2, 2.9))
ax.barh(
    range(len(gen_frame)),
    gen_frame["average precision"],
    xerr=gen_frame["spread over 3 starts"],
    color=[GREY, BLUE, GREEN, GREEN, GREEN, AMBER],
    capsize=3,
)
ax.set_yticks(range(len(gen_frame)), gen_frame.index, fontsize=8), ax.invert_yaxis(), ax.set_xlim(0, 1.05), ax.set_xlabel(
    f"average precision on {len(held_cracks)} real summer cracks vs {len(held_others):,} other patches"
)
for row_, (value_, spread_) in enumerate(zip(gen_frame["average precision"], gen_frame["spread over 3 starts"])):
    ax.text(value_ + spread_ + 0.012, row_, f"{value_:.2f}", va="center", fontsize=8)
plt.show()
gen_wins = gap_lo > 0
explain(
    "VAE, GAN and diffusion model, judged by what they are for",
    why="Three ways to make a network draw. A VAE squeezes every example into a small cloud of numbers and learns to redraw it from a point of that cloud; new pictures come from new points, and they are blurry, because the network hedges between possibilities. "
    "A GAN sets two networks against each other, a forger that draws and a detective that tells real from forged; when it works the drawings are sharp, but it is hard to train and tends to repeat a few favourites (mode collapse). A diffusion "
    "model learns one thing: given a picture with noise added, say what the noise was. Starting from pure noise and removing a little at each of many steps produces a picture; it is the slowest of the three to draw and usually the most faithful.",
    good="Drawings that are new (not copies of the examples), varied, and that make a classifier better on real cases than the cheap alternative does.",
    bad="Judging by eye, or counting generated pictures as if they were data. A generator can only recombine what it was shown: from 59 cracks it cannot learn what the sixtieth looks like.",
    here=f"From {len(crack_rows)} cracks (four times as many with their mirror images), trained in {history_vae['seconds']:.0f}, {history_gan['seconds']:.0f} and {history_dif['seconds']:.0f} seconds; drawing 300 with the diffusion model takes another "
    f"{sampling_seconds:.0f}. Distance of a drawing to the nearest real crack, relative to the distance between two real cracks: {', '.join(f'{k_} {v:.2f}' for k_, v in novelty.items())} (well below 1 would mean copies). Ink per drawing, relative to "
    f"a real crack: {', '.join(f'{k_} {v:.2f}' for k_, v in ink.items())}. The test that matters: a small classifier that must tell cracks from sound patches and from scratches, tried on {len(held_cracks)} real cracks of the summer. With the real "
    f"cracks only its average precision is {gen_frame.iloc[0, 0]:.2f}. Adding 300 drawings: VAE {gen_frame.iloc[2, 0]:.2f}, GAN {gen_frame.iloc[3, 0]:.2f}, diffusion {gen_frame.iloc[4, 0]:.2f}. Adding 300 copies of the real cracks pasted on other "
    f"plates, with no generative model at all: {gen_frame.iloc[1, 0]:.2f}. The ceiling, 300 more real cracks, which only a simulator can supply: {gen_frame.iloc[5, 0]:.2f}. The best generator ({best_gen[15:]}) against plain pasting, with the three starts averaged: "
    f"{gap_point:+.3f}, 95% interval {gap_lo:+.3f} to {gap_hi:+.3f} (bootstrap over the test patches). "
    f"{'The generator earns its place.' if gen_wins else 'No generator beats pasting, so none is adopted: what helps the classifier is seeing a crack on many different backgrounds, and scissors do that as well as a neural network.'} "
    f"These are miniatures trained for half a minute on two processor cores; the large pre-trained image generators used in industry were not downloaded.",
    plain="Three kinds of AI were asked to draw new cracks from the few the plant has. Their drawings do help a detector, but no more than simply copying the real cracks onto other plates, which is free. The simple trick is kept.",
    topics=["VAE", "GAN", "diffusion model"],
)


# %% [markdown]
# ## 14 · Reading the lot label
#
# Every lot of 400 plates carries a label printed by an inkjet head: line, date, serial number and a check symbol,
# for example `LB-260817-0427-3`. If the camera station reads it, every picture is tied to its lot, and through the
# lot to the coil of metal it came from, without anyone typing anything. Reading printed characters from a picture
# is optical character recognition (OCR). Industrial print is far from perfect: nozzles clog, ink smears, the plate
# is not square to the head.

# %%
chapter("14 · Reading the lot label")
rng14 = np.random.default_rng([SEED, 14])
practice_text = [
    render.label_text(
        "ABC"[rng14.integers(3)],
        pd.Timestamp("2026-01-01") + pd.Timedelta(days=int(rng14.integers(0, 365))),
        int(rng14.integers(0, 10000)),
    )
    for _ in range(1500)
]
practice = [
    render.label(text, SEED, 1_000_000 + k_, wear=rng14.uniform(0.5, 2.0)) for k_, text in enumerate(practice_text)
]  # labels printed for practice: any text can be printed, so the reader never lacks examples
glyph_x, glyph_y = ocr.crops(practice), torch.tensor([render.SYMBOLS.index(c) for text in practice_text for c in text])
reader_net = nets.build(nets.GlyphNet, SEED, symbols=len(render.SYMBOLS))
history_ocr = train.fit(reader_net, glyph_x, glyph_y, epochs=4, lr=3e-3, batch=128, seed=SEED)
real_lots = lots[lots["first_date"] > sim.LEARN_END].reset_index(drop=True)
strips = world.label_pictures(lots[lots["first_date"] > sim.LEARN_END])
real_x = ocr.crops(strips)
real_y = np.array([render.SYMBOLS.index(c) for text in real_lots["label"] for c in text])
char_proba = train.predict(reader_net, real_x)
read_net, read_match = char_proba.argmax(1), ocr.match(real_x)
text_net, text_match = ocr.text_of(read_net), ocr.text_of(read_match)
label_ok = lambda texts: np.array([a == b for a, b in zip(texts, real_lots["label"])])  # noqa: E731
ok_net, ok_match = label_ok(text_net), label_ok(text_match)
passes = np.array([ocr.passes_check(t) for t in text_net])
confidence = char_proba.max(1).reshape(-1, 16).min(1)  # a label is only as sure as its least sure character
ocr_duel = compare.mcnemar(np.ones(len(real_lots), bool), ok_net, ok_match)
silent = ~ok_net & passes  # wrong, and the check symbol does not notice
trial_text = [
    render.label_text(
        "ABC"[rng14.integers(3)],
        pd.Timestamp("2026-01-01") + pd.Timedelta(days=int(rng14.integers(0, 365))),
        int(rng14.integers(0, 10000)),
    )
    for _ in range(600)
]
trial_proba = train.predict(
    reader_net,
    ocr.crops(
        [render.label(text, SEED, 2_000_000 + k_, wear=rng14.uniform(0.5, 2.0)) for k_, text in enumerate(trial_text)]
    ),
)  # 600 more practice labels, not used for training: to set the confidence level
trial_read, trial_conf = ocr.text_of(trial_proba.argmax(1)), trial_proba.max(1).reshape(-1, 16).min(1)
trial_silent = np.array([r_ != t_ and ocr.passes_check(r_) for r_, t_ in zip(trial_read, trial_text)])
CONFIDENCE = float(
    next(
        (level for level in (0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9) if (trial_silent & (trial_conf >= level)).mean() <= 0.01),
        0.95,
    )
)  # the lowest level at which at most 1% of practice labels are wrong without notice
needs_person = ~passes | (confidence < CONFIDENCE)
ocr_table = pd.DataFrame(
    {
        "characters read right": [float((read_match == real_y).mean()), float((read_net == real_y).mean())],
        "labels read right (all 16 characters)": [float(ok_match.mean()), float(ok_net.mean())],
    },
    index=["template matching (baseline)", "small convolutional network"],
)
by_printer = pd.Series(ok_net).groupby(real_lots["line"].to_numpy()).mean()
display(ocr_table.style.format("{:.2%}"))
worst = np.argsort(confidence)[:3]
fig, axes = plt.subplots(4, 1, figsize=(8.6, 3.6))
for ax, j in zip(axes, [int(np.argmax(confidence))] + list(worst)):
    ax.imshow(strips[j], cmap="gray", vmin=0, vmax=255, aspect="auto"), ax.axis("off")
    ax.set_title(
        f"printed: {real_lots['label'][j]}    read: {text_net[j]}    {'right' if ok_net[j] else 'WRONG'}, check symbol {'passes' if passes[j] else 'fails'}, confidence {confidence[j]:.0%}",
        fontsize=8,
        loc="left",
    )
fig.tight_layout()
plt.show()
explain(
    "OCR: reading the lot label",
    why="The printer advances a fixed distance per character, so the label can be cut into characters without searching for them; what remains is to name each small picture. The classical way is template matching: compare it with a clean drawing of each "
    "symbol and take the best fit. The learned way is a small convolutional network trained on printed examples. Training examples are free here: the same printer model can print any text, with as many faults as wanted. One wrong character makes the "
    "whole label wrong, so 99% of characters right means only about 85% of 16-character labels right; the label accuracy is the number that matters.",
    good="Nearly all labels right, and above all no label that is wrong without anyone noticing. The check symbol (computed from the digits) and the network's own confidence are the two alarms.",
    bad="Trusting character accuracy, or accepting every reading. A label read wrong but accepted attaches 400 plates to the wrong coil.",
    here=f"Trained on 1,500 practice labels in {history_ocr['seconds']:.0f} seconds, tried on the {len(real_lots)} real lot labels of July to December. Template matching reads {ocr_table.iloc[0, 0]:.1%} of characters and {ocr_table.iloc[0, 1]:.1%} of labels; "
    f"the network {ocr_table.iloc[1, 0]:.2%} and {ocr_table.iloc[1, 1]:.1%} (McNemar on the labels: the network alone is right on {ocr_duel['only_a']}, the templates alone on {ocr_duel['only_b']}, p {stats.fmt_p(ocr_duel['p'])}). By printer: "
    f"{', '.join(f'line {ln} {v:.0%}' for ln, v in by_printer.items())}; line C's head is the most worn. Of the {int((~ok_net).sum())} labels the network misreads, the check symbol catches {int((~ok_net & ~passes).sum())}; {int(silent.sum())} "
    f"{'passes' if silent.sum() == 1 else 'pass'} unnoticed. The check symbol catches any single wrong digit, but not a wrong letter, a misread check symbol that happens to fit, or two errors that cancel, so a confidence level is added. It is set on 600 further practice labels, printed with more wear than the real heads have, as the lowest at which at most 1% of "
    f"labels are wrong without notice ({trial_silent.mean():.1%} without it): {CONFIDENCE:.0%} for the least sure character. Sending to a person every label "
    f"that fails the check or falls below that level means {needs_person.mean():.1%} of the real labels typed by hand, and leaves {int((silent & ~needs_person).sum())} wrong label{'s' if (silent & ~needs_person).sum() != 1 else ''} undetected.",
    plain=f"The camera reads {ok_net.mean():.0%} of batch labels correctly, and it knows when it is unsure: a built-in check symbol and its own confidence send the doubtful ones to a person ({int((silent & ~needs_person).sum())} wrong label{'s' if (silent & ~needs_person).sum() != 1 else ''} slipped through in six months).",
    topics=["OCR"],
)

# %%
# --- what the lot is for: finding the bad coils
second = plates[(plates["date"] > sim.LEARN_END) & (plates["finish"] == "brushed")]
lot_counts = second.groupby("lot").agg(made=("plate_id", "size"), rejected=("rejected", "sum"))
usual = float(np.median(lot_counts["rejected"] / lot_counts["made"]))
lot_counts["p"] = [
    float(st.binomtest(int(r), int(n), usual, alternative="greater").pvalue)
    for r, n in zip(lot_counts["rejected"], lot_counts["made"])
]
lot_counts["p after Holm"] = groups.holm(lot_counts["p"].to_numpy())
lot_counts["flagged"] = lot_counts["p after Holm"] < 0.05
lot_counts["bad coil (simulator)"] = hidden["bad_coil"].reindex(lot_counts.index).to_numpy()
lot_counts["line"] = lot_counts.index.str[0]
roller_lots = lot_counts.index.isin(
    second.loc[(second["line"] == "B") & (second["date"] >= EVENTS["roller"]["start"]), "lot"]
)
coil_found = vi.binary_scores(
    lot_counts["bad coil (simulator)"].to_numpy()[~roller_lots], lot_counts["flagged"].to_numpy()[~roller_lots]
)
naive_flags = int((lot_counts["p"] < 0.05).sum())
explain(
    "From lot to coil",
    why="A lot label is only useful if something is done with it. One use: every coil of metal makes one lot, and a bad coil shows as a lot with far more rejects than usual. Testing each lot against the usual reject rate is the exact binomial test of chapter 4, "
    "run a few hundred times, so the p-values are corrected for the number of lots (Holm): otherwise one lot in twenty would be accused by chance alone.",
    good="The lots flagged are the lots of bad coils, and few sound coils are accused.",
    bad="Flagging every lot with p below 0.05, or looking at the reject rate of the week and never at the lot.",
    here=f"{len(lot_counts)} lots since July, usual reject rate {usual:.1%}. Without correction {naive_flags} lots would be flagged; with Holm's correction, {int(lot_counts['flagged'].sum())}. Leaving aside line B after its roller wore ({lot_counts['flagged'].to_numpy()[roller_lots].mean():.0%} of its lots are flagged, "
    f"for a reason already known), {coil_found['TP']} of the {coil_found['TP'] + coil_found['FN']} bad coils the simulator planted are found, with {coil_found['FP']} sound coil{'s' if coil_found['FP'] != 1 else ''} accused. A complaint to the metal "
    f"supplier can now name the coils.",
    plain="Because each batch has a label the camera can read, a bad delivery of metal shows up as a batch with too many rejects, and the supplier can be told exactly which coil it was.",
)


# %% [markdown]
# ## 15 · The exam, opened once, and the money
#
# Everything so far was chosen on the library and on the summer audit. The autumn audit (6,000 plates drawn at
# random from October to December, each examined by the lab) and the autumn crack file have not been touched. They
# are opened here, once. Autumn is not a repeat of summer: line B's roller is worn, the lamp over line C is at its
# dimmest, and from 12 October a new alloy brings pitting, a defect no model was shown.

# %%
chapter("15 · Exam and money")
# --- first, on the summer audit: at which alarm level does the camera cost least?
ESCAPE = lambda kinds: np.where(kinds == "crack", COST["escape_crack"], COST["escape"])  # noqa: E731


def bill_per_plate(rejected, defective, kinds):
    """What a set of verdicts costs, per plate: every rejected plate is scrapped, every defective plate passed is an escape."""
    return float((rejected * COST["scrap"] + (~rejected & defective) * ESCAPE(kinds)).mean())


levels = np.quantile(score_net[is_choose], np.linspace(0.5, 0.999, 250))
summer_bill = np.array([bill_per_plate(score_net[is_choose] >= t, is_defect[is_choose], label[is_choose]) for t in levels])
CUT = float(levels[summer_bill.argmin()])
summer_at_cut = verdicts(truth_choose, score_net[is_choose] >= CUT)
fig, ax = plt.subplots(figsize=(7.6, 2.9))
reject_share = np.array([(score_net[is_choose] >= t).mean() for t in levels])
ax.plot(reject_share, 1000 * summer_bill, color=BLUE)
ax.scatter(
    [(score_net[is_choose] >= CUT).mean()],
    [1000 * summer_bill.min()],
    color=BLUE,
    zorder=5,
    label=f"cheapest: reject {(score_net[is_choose] >= CUT).mean():.1%} of plates",
)
ax.scatter(
    [inspector_said[is_choose].mean()],
    [1000 * bill_per_plate(inspector_said[is_choose], is_defect[is_choose], label[is_choose])],
    color=ORANGE,
    zorder=5,
    label="the inspector",
)
ax.set_xlim(0, 0.25), ax.xaxis.set_major_formatter(pct_axis), ax.set_xlabel(
    "share of plates the camera rejects (summer audit)"
), ax.set_ylabel("scrap + escapes, $ per 1,000 plates"), ax.legend(frameon=False, fontsize=8)
plt.show()
explain(
    "Choosing the alarm level by what errors cost",
    why="The network gives a probability; the plant needs a verdict. Where to cut is a business decision, not a statistical one: every plate rejected costs a plate, every defective plate passed costs a claim. Lowering the alarm level trades the second for "
    "the first. The level is chosen where the sum is smallest, on the summer audit, because an audit has the proportions of real production (the library does not).",
    good="A level chosen on data the exam does not contain, with the costs written down, and a curve flat enough around the minimum that the choice is not fragile.",
    bad="Cutting at 50% because that is the default, or tuning the level on the exam itself.",
    here=f"With an escape at {usd(COST['escape'])} and a scrapped plate at {usd(COST['scrap'])}, the cheapest level on the summer audit rejects {(score_net[is_choose] >= CUT).mean():.1%} of plates (a probability of defect of {CUT:.0%} or more): "
    f"it catches {summer_at_cut['recall']:.1%} of the defective plates and rejects {1 - summer_at_cut['specificity']:.1%} of the sound ones, where the comparison level of chapter 8 caught {net_choose['recall']:.1%} for {inspector_false_reject:.1%}. "
    f"The camera is asked to be more suspicious than a person, because a wrongly scrapped plate is cheap next to a claim. Scrap plus escapes: {usd(1000 * summer_bill.min())} per thousand plates, against "
    f"{usd(1000 * bill_per_plate(inspector_said[is_choose], is_defect[is_choose], label[is_choose]))} for the inspector.",
    plain="How suspicious should the camera be? As suspicious as is cheapest. Since a bad plate at the customer costs thirteen plates, it pays to throw away a few more good ones.",
)

# %%
# --- the exam
exam = np.flatnonzero(is_exam)
truth_lab, kind_lab = is_defect[exam], label[exam]
truth_sim, kind_sim = true_defect[exam], true_kind[exam]
exam_said = {
    "the inspector": inspector_said[exam],
    "baseline": score_baseline[exam] >= cut_baseline,
    "the network, at the inspector's false-reject rate": score_net[exam] >= cut_net,
    "the network, at its cheapest level": score_net[exam] >= CUT,
}
exam_table = pd.DataFrame({name: verdicts(truth_lab, said) for name, said in exam_said.items()}).T[
    ["recall", "specificity", "precision", "F1", "TP", "FP", "FN", "TN"]
]
for name, said in exam_said.items():
    lo, hi = st.binomtest(int((said & truth_lab).sum()), int(truth_lab.sum())).proportion_ci(0.95, method="exact")
    exam_table.loc[name, "recall, 95% low"], exam_table.loc[name, "recall, 95% high"] = lo, hi
display(
    exam_table.style.format(
        {
            "recall": "{:.1%}",
            "specificity": "{:.1%}",
            "precision": "{:.1%}",
            "F1": "{:.3f}",
            "TP": "{:.0f}",
            "FP": "{:.0f}",
            "FN": "{:.0f}",
            "TN": "{:.0f}",
            "recall, 95% low": "{:.1%}",
            "recall, 95% high": "{:.1%}",
        }
    )
)
NET, MAN = "the network, at its cheapest level", "the inspector"
with_file = is_exam | cracks_exam
exam_kinds = ["scratch", "stain", "crack", "pit"]
kind_table = pd.DataFrame(
    {
        "plates": {k_: int((label[with_file] == k_).sum()) for k_ in exam_kinds},
        "the inspector": {k_: float(inspector_said[with_file & (label == k_)].mean()) for k_ in exam_kinds},
        "the network": {k_: float((score_net[with_file & (label == k_)] >= CUT).mean()) for k_ in exam_kinds},
    }
)
exam_duel = compare.mcnemar(np.ones(int(truth_lab.sum()), bool), exam_said[NET][truth_lab], exam_said[MAN][truth_lab])
fair_duel = compare.mcnemar(
    np.ones(int(truth_lab.sum()), bool),
    exam_said["the network, at the inspector's false-reject rate"][truth_lab],
    exam_said[MAN][truth_lab],
)
exam_line = pd.DataFrame(
    {
        "sound plates rejected": {ln: float(exam_said[NET][~truth_lab & (line_f[exam] == ln)].mean()) for ln in "ABC"},
        "defective plates caught": {ln: float(exam_said[NET][truth_lab & (line_f[exam] == ln)].mean()) for ln in "ABC"},
        "defective plates caught, the inspector": {
            ln: float(exam_said[MAN][truth_lab & (line_f[exam] == ln)].mean()) for ln in "ABC"
        },
    }
)
blur_exam = flag_blur[exam]
caught_blurred, caught_sharp = float(exam_said[NET][truth_lab & blur_exam].mean()), float(
    exam_said[NET][truth_lab & ~blur_exam].mean()
)
net_exam, man_exam = exam_table.loc[NET], exam_table.loc[MAN]
lab_missed = truth_sim & ~truth_lab  # defective plates the lab filed as sound: counted against a model that rejects them
false_rejects_that_were_right = int((exam_said[NET] & lab_missed).sum())
recall_sim = float(exam_said[NET][truth_sim].mean())
fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.0))
axes[0].bar(
    range(4),
    exam_table["recall"],
    yerr=[exam_table["recall"] - exam_table["recall, 95% low"], exam_table["recall, 95% high"] - exam_table["recall"]],
    color=[ORANGE, GREY, BLUE, BLUE],
    capsize=3,
)
axes[0].set_xticks(
    range(4), ["inspector", "baseline", "network,\nsame false\nrejects", "network,\ncheapest\nlevel"], fontsize=8
), axes[0].yaxis.set_major_formatter(pct_axis), axes[0].set_ylim(0, 1), axes[0].set_title(
    "Defective plates caught (autumn audit)", fontsize=9.5
)
kind_table[["the inspector", "the network"]].plot.bar(ax=axes[1], color=[ORANGE, BLUE], width=0.75)
axes[1].set_xticklabels([f"{k_}\n({kind_table.loc[k_, 'plates']})" for k_ in exam_kinds], rotation=0), axes[
    1
].yaxis.set_major_formatter(pct_axis), axes[1].set_ylim(0, 1.25), axes[1].set_yticks(np.arange(0, 1.01, 0.2)), axes[
    1
].legend(
    frameon=False, fontsize=8, loc="upper center", ncol=2
), axes[
    1
].set_title(
    "By kind of defect", fontsize=9.5
)
exam_line[["sound plates rejected"]].plot.bar(ax=axes[2], color=[GREY], width=0.5, legend=False)
axes[2].set_xticklabels([f"line {ln}" for ln in "ABC"], rotation=0), axes[2].yaxis.set_major_formatter(
    lambda v, _: f"{v:.1%}"
), axes[2].set_title("Sound plates rejected by the network, by line", fontsize=9.5)
fig.tight_layout()
plt.show()
display(kind_table.style.format({"the inspector": "{:.1%}", "the network": "{:.1%}"}))
explain(
    "The exam",
    why="A model is worth what it does on data it has never influenced. The autumn plates were made after everything the network learned from and after the period on which its alarm level was set; conditions changed in between, as they do in a plant.",
    good="Results close to those of the summer audit, the same order between the judges, and no line or kind of defect on which the model collapses.",
    bad="A sharp drop from summer to autumn: the model had learned its period, not the defect. Or a good average hiding a line on which most sound plates are rejected.",
    here=f"On {len(exam):,} plates ({int(truth_lab.sum())} defective by the lab's verdict, pitting included): the inspector catches {man_exam['recall']:.1%} and rejects {1 - man_exam['specificity']:.1%} of sound plates. The network at the same "
    f"false-reject rate catches {exam_table.iloc[2]['recall']:.1%} (on the defective plates it alone catches {fair_duel['only_a']}, the inspector alone {fair_duel['only_b']}, McNemar p {stats.fmt_p(fair_duel['p'])}). At its cheapest level it catches "
    f"{net_exam['recall']:.1%} (95% interval {net_exam['recall, 95% low']:.1%} to {net_exam['recall, 95% high']:.1%}) and rejects {1 - net_exam['specificity']:.1%} of sound plates; in summer that level gave {summer_at_cut['recall']:.1%} and "
    f"{1 - summer_at_cut['specificity']:.1%}. By kind, crack file included: {', '.join(f'{k_} {kind_table.loc[k_].iloc[2]:.0%} (inspector {kind_table.loc[k_].iloc[1]:.0%})' for k_ in exam_kinds)}. By line, sound plates rejected: "
    f"{', '.join(f'{ln} {v:.1%}' for ln, v in exam_line.iloc[:, 0].items())}; the dim lamp of line C does not disturb it. Blurred frames: {caught_blurred:.0%} of their defects caught against {caught_sharp:.0%} on sharp ones. The labels: "
    f"{false_rejects_that_were_right} of the network's {int(net_exam['FP'])} 'false' rejects are plates that really are defective and that the lab had filed as sound; against the simulator's truth, which includes defects too faint for the lab, "
    f"the network catches {recall_sim:.1%}.",
    plain=f"On three months of plates it had never seen, the camera catches {net_exam['recall']:.0%} of the bad plates; the inspector caught {man_exam['recall']:.0%}. It works on all three lines, including the one with the old lamp.",
)

# %%
# --- the defect nobody had shown it
pit_rows = is_exam & (label == "pit")
pit_table = pd.DataFrame(
    {
        "pitted plates caught": {
            **{name: float((s_[pit_rows] >= odd_cut[name]).mean()) for name, s_ in odd_scores.items()},
            "the classifier, at its cheapest level": float((score_net[pit_rows] >= CUT).mean()),
            "the inspector": float(inspector_said[pit_rows].mean()),
        },
        "sound autumn plates rejected": {
            **{name: float((s_[is_exam & ~is_defect] >= odd_cut[name]).mean()) for name, s_ in odd_scores.items()},
            "the classifier, at its cheapest level": 1 - net_exam["specificity"],
            "the inspector": 1 - man_exam["specificity"],
        },
    }
)
best_odd = pit_table.iloc[:4]["pitted plates caught"].idxmax()
second_opinion = (score_net >= CUT) | (odd_scores[best_odd] >= odd_cut[best_odd])
both = verdicts(truth_lab, second_opinion[exam])
pit_both = float(second_opinion[pit_rows].mean())
said_as = pd.Series(np.array(CLASSES)[proba[pit_rows].argmax(1)]).value_counts(normalize=True)
named = np.array(CLASSES)[np.nan_to_num(proba[:, 1:], nan=0).argmax(1) + 1]
weekly_audit = pd.DataFrame(
    {
        "week": frames["date"].dt.to_period("W-SUN").dt.start_time,
        "crack_named": (score_net >= CUT) & (named == "crack"),
        "audit": is_choose | is_exam,
    }
)
weekly_audit = weekly_audit[weekly_audit["audit"]].groupby("week")["crack_named"].agg(["sum", "size"])
odd_chart = floor.p_chart(weekly_audit["sum"], weekly_audit["size"], (weekly_audit.index < sim.EXAM_START))
after_alloy = weekly_audit.index >= EVENTS["alloy"]["start"] - pd.Timedelta(days=6)
odd_rings = weekly_audit.index[odd_chart["out"].to_numpy() & after_alloy]
ring_pits = odd_rings.min() + pd.Timedelta(days=6) if len(odd_rings) else None
false_rings_before = int((odd_chart["out"].to_numpy() & ~after_alloy).sum())
classifier_lucky = pit_table.iloc[4, 0] >= 0.9
display(pit_table.style.format("{:.1%}"))
show_plates(
    [pictures[i] for i in example(pit_rows, 8, 3)],
    [f"classifier {score_net[i]:.0%}" for i in example(pit_rows, 8, 3)],
    columns=8,
    size=1.35,
    suptitle="Pitted plates of the autumn audit, with the classifier's probability of a defect",
)
fig, ax = plt.subplots(figsize=(8.6, 2.6))
ax.plot(
    weekly_audit.index,
    odd_chart["rate"],
    color=BLUE,
    marker="o",
    ms=3,
    label="audited plates the classifier rejects as 'crack'",
), ax.plot(weekly_audit.index, odd_chart["upper"], color=GREY, ls="--", lw=1, label="upper limit, set on the summer")
ax.axvline(EVENTS["alloy"]["start"], color=INK, ls=":", lw=1), ax.annotate(
    "new alloy",
    (EVENTS["alloy"]["start"], ax.get_ylim()[1] * 0.95),
    xytext=(5, 0),
    textcoords="offset points",
    fontsize=8,
    va="top",
), ax.yaxis.set_major_formatter(lambda v, _: f"{v:.1%}"), ax.set_ylabel("audited plates"), ax.legend(
    frameon=False, fontsize=8, loc="upper left"
)
plt.show()
explain(
    "The surprise of the exam: a defect no model was shown",
    why="From 12 October a new alloy pits: clusters of small dark dots. No picture of it existed when the models were trained. This is the question chapter 12 prepared: what happens the day a new defect appears? Three things can save the plant: the classifier "
    "may flag it anyway, as something it knows; a detector of 'not sound' may flag it without knowing what it is; and a chart of what that detector flags may ring.",
    good="Most of the new defect is rejected by one route or another, and somebody is told within a week or two that something new is happening.",
    bad="The classifier passes the new defect with confidence, because it resembles nothing it was shown, and nobody notices until the customer does.",
    here=f"{int(pit_rows.sum())} pitted plates in the audit. The inspectors, who had not been briefed either, reject {pit_table.loc['the inspector'].iloc[0]:.0%}. The classifier rejects {pit_table.iloc[4, 0]:.0%}"
    f"{' (it calls them ' + ' or '.join(f'{k_} ({v:.0%})' for k_, v in said_as.items() if v > 0.15) + ')'}. The detectors that only know sound plates: {', '.join(f'{k_} {v:.0%}' for k_, v in pit_table.iloc[:4, 0].items())}. "
    f"Used as a second opinion (reject when the classifier or '{best_odd}' says so), {pit_both:.0%} of pitted plates are rejected and {both['recall']:.1%} of all defective ones, for {1 - both['specificity']:.1%} of sound plates rejected "
    f"instead of {1 - net_exam['specificity']:.1%}; the money is counted in the next cell. How would the plant have known? The share of plates the classifier calls 'crack', charted week by week with limits set on the summer, "
    f"{'is out of its limits for the week ending ' + day_text(ring_pits) + ', ' + str((ring_pits - EVENTS['alloy']['start']).days) + ' days after the alloy changed' if ring_pits is not None else 'never leaves its limits'}"
    f"{' (and ' + str(false_rings_before) + ' time(s) before it)' if false_rings_before else ''}: ten times more 'cracks' than usual is a reason to go and look, and whoever looks sees that they are not cracks. A new kind of defect then needs "
    f"what every kind needed: a few hundred examples examined and named, and a retraining.",
    plain=(
        "A brand-new kind of defect appeared in October. Nobody had shown it to the camera, yet the camera rejected every pitted plate, calling it a crack or a scratch. That was luck: pitting happens to look like something it knew. A detector whose "
        "only job is to say 'this does not look normal' is the insurance for the day a new defect looks like nothing known."
        if classifier_lucky
        else "A brand-new kind of defect appeared in October. Nobody had shown it to the camera, and the camera let part of it through. A second detector whose only job is to say 'this does not look normal' stops what the first one does not know."
    ),
)

# %%
# --- the money: three ways of running the end of the line, on the autumn audit, with what really happened to each plate
exam_area = area_true[exam]
truly_reworkable = can_rework(kind_sim, exam_area) & truth_sim
rejected_cam = exam_said[NET]
kind_guess = np.array(CLASSES)[proba[exam][:, 1:].argmax(1) + 1]
any_reject = rejected_cam | second_opinion[exam]
marked = (locate.segment(unet, Xn[exam[any_reject]]) > 0.5).reshape(int(any_reject.sum()), -1).sum(1)
looks_small = np.zeros(len(exam), bool)
looks_small[any_reject] = can_rework(kind_guess[any_reject], calibrated(kind_guess[any_reject], marked))
send_to_polish = rejected_cam & looks_small


def bill(rejected, polish=None, escape_scale=1.0):
    """Cost of each plate of the audit under a policy. A polished plate is saved if it was sound or truly small enough; otherwise the polish is wasted and it is scrapped."""
    polish = np.zeros(len(exam), bool) if polish is None else polish
    scrap = rejected & ~polish
    wasted = polish & truth_sim & ~truly_reworkable
    return {
        "scrap": (scrap | wasted) * COST["scrap"],
        "polish": polish * COST["rework"],
        "escapes": (~rejected & truth_sim) * ESCAPE(kind_sim) * escape_scale,
    }


camera_cost = COST["camera_per_year"] / year_plates
policies = {
    "today: the inspector, every reject scrapped": (exam_said[MAN], None, COST["inspector_per_plate"]),
    "camera, every reject scrapped": (rejected_cam, None, camera_cost),
    "camera, small defects polished": (rejected_cam, send_to_polish, camera_cost),
    "camera + second opinion, small defects polished": (
        second_opinion[exam],
        second_opinion[exam] & looks_small,
        camera_cost,
    ),
}
money = {}
for name, (rejected, polish, looking) in policies.items():
    parts = bill(rejected, polish)
    money[name] = {
        **{k_: float(v.mean()) * year_plates for k_, v in parts.items()},
        "inspection": looking * year_plates,
        "plates scrapped per 1,000": 1000 * float((parts["scrap"] > 0).mean()),
        "defective plates sent per 1,000": 1000 * float((~rejected & truth_sim).mean()),
        "defective among plates sent": float((~rejected & truth_sim).sum() / (~rejected).sum()),
    }
money_frame = pd.DataFrame(money).T
money_frame.insert(4, "total per year", money_frame[["scrap", "polish", "escapes", "inspection"]].sum(axis=1))
display(
    money_frame.style.format(
        {
            **{c: "${:,.0f}" for c in ("scrap", "polish", "escapes", "inspection", "total per year")},
            "plates scrapped per 1,000": "{:.1f}",
            "defective plates sent per 1,000": "{:.1f}",
            "defective among plates sent": "{:.2%}",
        }
    )
)
TODAY, PLAN = "today: the inspector, every reject scrapped", "camera, small defects polished"
saving = float(money_frame.loc[TODAY, "total per year"] - money_frame.loc[PLAN, "total per year"])
payback_months = 12 * COST["camera_once"] / saving
polish_saving = float(
    money_frame.loc["camera, every reject scrapped", "total per year"] - money_frame.loc[PLAN, "total per year"]
)
polished_ok = float((send_to_polish & (truly_reworkable | ~truth_sim)).sum() / max(send_to_polish.sum(), 1))
sent = {name: (int((~rej & truth_sim).sum()), int((~rej).sum())) for name, (rej, _, _) in policies.items()}
spec_today = floor.exact_binomial(*sent[TODAY], SPEC["outgoing_defect_rate"], alternative="greater")
spec_plan = floor.exact_binomial(*sent[PLAN], SPEC["outgoing_defect_rate"], alternative="less")
SECOND = "camera + second opinion, small defects polished"
second_extra = float(money_frame.loc[SECOND, "total per year"] - money_frame.loc[PLAN, "total per year"])
second_adopted = (
    second_extra < -0.02 * money_frame.loc[PLAN, "total per year"]
)  # a second system to maintain has to save more than loose change
prevalence = float(truth_sim.mean())
scenario = {}
for rate in (0.03, 0.046, prevalence):  # the same plates, reweighted so that defective ones make up a given share
    w = np.where(truth_sim, rate / prevalence, (1 - rate) / (1 - prevalence))
    for scale in (0.5, 1.0, 2.0):
        totals = {
            name: float(sum((v * w).sum() for v in bill(rej, pol, scale).values()) / w.sum() + looking) * year_plates
            for name, (rej, pol, looking) in policies.items()
        }
        scenario[(f"{rate:.1%} defective", f"escape at {usd(COST['escape'] * scale)}")] = totals[TODAY] - totals[PLAN]
ceiling_recall = float((score_net[exam][truth_sim] >= np.quantile(score_net[exam][~truth_sim], 0.90)).mean())
spring_rate = float(hidden["defective"][(plates["date"] <= sim.LEARN_END).to_numpy()].mean())
w_spring = np.where(truth_sim, spring_rate / prevalence, (1 - spring_rate) / (1 - prevalence))
sent_spring = float(
    (w_spring * (~rejected_cam & truth_sim)).sum() / (w_spring * ~rejected_cam).sum()
)  # the same camera, if defects were as rare as before the roller wore and the alloy changed
scenario_frame = pd.Series(scenario).unstack()
scenario_frame = scenario_frame[sorted(scenario_frame.columns, key=lambda c: float(c.split("$")[1].replace(",", "")))]
display(scenario_frame.style.format("${:,.0f}"))
quality_today, quality_plan = 1 - float(exam_said[MAN].mean()), 1 - float(
    (bill(rejected_cam, send_to_polish)["scrap"] > 0).mean()
)
fig, ax = plt.subplots(figsize=(8.8, 2.9))
bottom = np.zeros(len(money_frame))
for part, colour in zip(("escapes", "scrap", "polish", "inspection"), (ORANGE, GREY, GREEN, BLUE)):
    ax.barh(range(len(money_frame)), money_frame[part] / 1000, left=bottom, color=colour, label=part)
    bottom += money_frame[part].to_numpy() / 1000
ax.set_yticks(range(len(money_frame)), money_frame.index, fontsize=8), ax.invert_yaxis(), ax.set_xlabel(
    "cost of quality, $ thousand a year, in autumn conditions"
), ax.legend(frameon=False, fontsize=8, ncol=2, loc="lower right")
plt.show()
explain(
    "From caught defects to dollars: the cost of waste, before and after",
    why="Recall and precision are the model's numbers. The plant's numbers are what it scraps, what it polishes, what the customer finds and what it pays to look. The same audit is costed under each way of running the end of the line, plate by plate, with "
    "the simulator's knowledge of what each plate really was. Then the two assumptions the result leans on most are varied: how common defects are, and what an escape costs.",
    good="A saving that survives the less favourable assumptions, a payback measured in months, and the customer's 1% limit respected with a test, not with a hope.",
    bad="A business case that exists only for one value of a cost nobody has measured. Or savings from scrapping less while more defects reach the customer.",
    here=f"In autumn conditions, scaled to a year of {year_plates:,} plates: today the cost of quality is {usd(money_frame.loc[TODAY, 'total per year'])}, of which {usd(money_frame.loc[TODAY, 'escapes'])} are escapes. With the camera and every reject scrapped: "
    f"{usd(money_frame.loc['camera, every reject scrapped', 'total per year'])}. Polishing the rejects the U-Net measures as small saves a further {usd(polish_saving)} ({polished_ok:.0%} of the plates sent to polishing come back good; the rest are "
    f"scrapped after a wasted polish): {usd(money_frame.loc[PLAN, 'total per year'])}. The saving against today is {usd(saving)} a year, and the station ({usd(COST['camera_once'])}) pays for itself in {payback_months:.1f} months. The customer: today "
    f"{money_frame.loc[TODAY].iloc[-1]:.2%} of the plates sent are defective (above the 1% limit, exact binomial p {stats.fmt_p(spec_today.p)}); with the camera at its cheapest level {money_frame.loc[PLAN].iloc[-1]:.2%}, "
    f"{'which is below the limit beyond sampling error (p ' + stats.fmt_p(spec_plan.p) + ')' if spec_plan.p < 0.05 else 'under the limit in this sample but not provably so (p ' + stats.fmt_p(spec_plan.p) + '): with ' + f'{prevalence:.1%}' + ' of plates defective at the end of the line, catching ' + f'{recall_sim:.0%}' + ' of them is not enough to promise 1%'}. "
    f"Making the camera more suspicious does not solve this: even at a level that rejects one sound plate in ten it catches {ceiling_recall:.0%} of the defective ones, because some defects are too faint for it. What does is the process: with defects as rare as in the spring ({spring_rate:.1%}, before the roller wore and the alloy "
    f"changed), the same camera would send {sent_spring:.2%} defective. The camera finds the roller (chapter 11); somebody still has to change it. The second opinion of chapter 12 changes the bill by {usd(second_extra)} a year: "
    f"{'it is adopted' if second_adopted else 'that is not worth a second system at the gate, and it is kept as a watch only'}. The table of scenarios gives the saving for defect rates from 3% to autumn's {prevalence:.1%} and an escape "
    f"at half or twice its assumed price: it runs from {usd(scenario_frame.min().min())} to {usd(scenario_frame.max().max())} and is positive in {int((scenario_frame > 0).sum().sum())} of 9 cases. On OEE, the quality factor of the audited plates "
    f"goes from {quality_today:.1%} to {quality_plan:.1%}: the camera scraps less than the inspector once small defects are polished, but as chapter 4 warned, this is not where the plant's capacity is lost.",
    plain=f"The camera with polishing would cut the yearly cost of bad quality from about {usd(round(money_frame.loc[TODAY, 'total per year'], -3))} to about {usd(round(money_frame.loc[PLAN, 'total per year'], -3))}, mostly because far fewer bad "
    f"plates reach customers. It pays for itself in about {max(1, round(payback_months))} month{'s' if round(payback_months) != 1 else ''}.",
    topics=["cost of waste", "defect rate", "exact binomial test"],
)


# %% [markdown]
# ## 16 · Putting it on the line: what is watched, and the model card

# %%
chapter("16 · Rollout and monitoring")


def psi(reference, current, bins=10):
    """Population stability index: how far a distribution has moved from a reference. Below 0.1 stable, above 0.25 a real shift."""
    edges = np.quantile(reference, np.linspace(0, 1, bins + 1))[1:-1]
    a = np.bincount(np.searchsorted(edges, reference), minlength=bins) / len(reference) + 1e-6
    b = np.bincount(np.searchsorted(edges, current), minlength=bins) / len(current) + 1e-6
    return float(((b - a) * np.log(b / a)).sum())


sound_summer_scores, sound_autumn_scores = score_net[is_choose & ~is_defect], score_net[is_exam & ~is_defect]
watch = pd.DataFrame(
    {
        "what is watched": [
            "reject rate by line, on a control chart",
            "share of rejects the classifier calls 'crack'",
            "the classifier's scores on plates it passes (PSI, summer to autumn)",
            "mean grey level by line (the lamp)",
            "share of blurred frames",
            "plates the 'not sound' detector flags and the classifier passes",
            "lot labels sent to a person, by printer",
        ],
        "why": [
            "a line that changes (the roller) shows here within a week",
            "a new defect is likely to be filed under the closest known kind",
            "the pictures are drifting away from what the network learned on",
            "the network is immune to it by construction; the lamp still has to be changed",
            "a loose camera mount",
            "the insurance against a defect that resembles nothing known",
            "a worn print head",
        ],
        "autumn 2026": [
            f"line B out of limits from the week of {day_text(EVENTS['roller']['start'])}",
            f"out of limits in the week ending {day_text(ring_pits)}" if ring_pits is not None else "no alarm",
            f"{psi(sound_summer_scores, sound_autumn_scores):.3f}",
            f"line C {grey_by['C'].iloc[-1]:.3f} against {grey_by['A'].iloc[-1]:.3f} on line A",
            f"{flag_blur[is_exam].mean():.1%}",
            f"{((odd_scores[best_odd] >= odd_cut[best_odd]) & (score_net < CUT))[is_exam].mean():.1%} of audited plates",
            ", ".join(f"line {ln} {needs_person[(real_lots['line'] == ln).to_numpy()].mean():.0%}" for ln in "ABC"),
        ],
    }
)
display(watch.style.hide(axis="index"))
score_psi = psi(sound_summer_scores, sound_autumn_scores)
card = pd.DataFrame(
    {
        "Model card: plate inspection": {
            "Purpose": "Reject defective cover plates at the end of the line; measure the defect to choose between polishing and scrap; show where on the plate defects occur.",
            "Not for": "Deciding alone on a new product or finish (it needs examples first), or certifying a lot to the customer: it lowers the defect rate, it does not replace the contract's sampling.",
            "Data": f"Simulated plant. {int(is_learn.sum()):,} pictures examined by the lab (January to June) to learn; {int(is_choose.sum()):,} audited in summer to choose settings; {len(exam):,} audited in autumn for the exam, opened once.",
            "Models": f"Classifier: convolutional network, {nets.count(plate_net):,} weights. Size and location: U-Net, {nets.count(unet):,} weights, calibrated per kind of defect. Lot label: character network, {nets.count(reader_net):,} weights. All trained here from zero.",
            "Performance (exam)": f"Catches {net_exam['recall']:.1%} of defective plates (the inspector: {man_exam['recall']:.1%}) and rejects {1 - net_exam['specificity']:.1%} of sound ones; defective among plates sent {money_frame.loc[PLAN].iloc[-1]:.2%} (today {money_frame.loc[TODAY].iloc[-1]:.2%}).",
            "Known limits": f"Faint defects: even rejecting one sound plate in ten it catches {ceiling_recall:.0%}. Labels: the lab misses faint defects, so the network was taught that some of them are fine. Stains are its weakest kind. "
            f"It named a defect it had never seen 'crack': right verdict, wrong name.",
            "Robustness": "Every picture is scaled by its own mean and spread, so the level of the lamp does not matter. Blurred frames are handled no worse than sharp ones. Tested on all three lines separately.",
            "What was tried and not kept": "A residual network (no gain), three generative models for rare cracks (pasting real cracks does as well), a second-opinion detector at the gate (no saving), the grid detector for measuring (masks are better on thin defects).",
            "Human oversight": "Four weeks in parallel with the inspectors before any plate is rejected by the camera alone. After that, inspectors re-check rejects and a weekly random sample of passes; any alarm in the table above goes to the quality engineer.",
            "Retraining": "When a chart above leaves its limits, when a finish is added, and at least twice a year, with the lab's newest examined plates and a fresh audit as exam.",
        }
    }
)
display(card.style.set_properties(**{"text-align": "left", "white-space": "pre-wrap"}))
explain(
    "What is watched once the camera is on the line",
    why="A model is trained on the past and used on the future, and a plant never stays the same: tools wear, suppliers change, lamps age. Nothing in the model says 'I no longer recognise these plates'. A short list of numbers, charted every week, does. "
    "The model card states in one page what the model is for, how good it was when last examined, and where it is known to be weak.",
    good="Every way the autumn differed from the spring shows up in at least one watched number, and somebody is named to react.",
    bad="A model installed and left alone, judged a year later by the customer's complaints.",
    here=f"The three things that changed in 2026 each leave a trace: the roller on the reject chart of line B, the new alloy on the share of 'cracks', the lamp on the grey level of line C (and nowhere else, which is the point of scaling each picture). "
    f"The classifier's scores on sound plates moved little between summer and autumn (PSI {score_psi:.3f}; below 0.1 is the usual mark for 'stable').",
    plain="Once installed, the camera is watched like any other machine: a handful of weekly numbers that would have flagged each of this year's three surprises.",
)

# %% [markdown]
# ## 17 · Glossary
#
# Every term of this project, defined by what it did here. The last column is the chapter that demonstrates it.

# %%
chapter("17 · Glossary")
cover("applied glossary")
done = covered()
glossary = pd.DataFrame(
    [
        {"term": en, "what it means in this project": meaning, "chapter": done.get(en, "NOT COVERED").split(" · ")[0]}
        for _, en, meaning in TOPICS
    ]
)
guide(glossary.sort_values("term", key=lambda s: s.str.lower()), topics=["applied glossary"])
missing_topics = [en for _, en, _ in TOPICS if en not in covered()]
say(
    f"**{len(TOPICS) - len(missing_topics)} of {len(TOPICS)} topics demonstrated.**"
    + (f" Missing: {', '.join(missing_topics)}." if missing_topics else "")
)

# %% [markdown]
# ## 18 · Decisions: what the plant does on Monday

# %%
chapter("18 · Decisions")
decisions = [
    f"**Install the camera at the end of the three lines, after four weeks beside the inspectors.** On the autumn audit it catches {net_exam['recall']:.0%} of defective plates where the inspectors catch {man_exam['recall']:.0%}, and the cost of quality "
    f"falls from {usd(money_frame.loc[TODAY, 'total per year'])} to {usd(money_frame.loc[PLAN, 'total per year'])} a year in autumn conditions; the {usd(COST['camera_once'])} station pays for itself in {payback_months:.1f} months.",
    f"**Set the alarm level by cost, not at 50%.** Reject from a probability of {CUT:.0%}. The camera then rejects {1 - net_exam['specificity']:.1%} of sound plates, more than a person does, because one escape costs as much as {COST['escape'] / COST['scrap']:.0f} plates.",
    f"**Polish what the U-Net measures as small.** {polished_ok:.0%} of the plates sent to the polishing cell come back good, which is worth {usd(polish_saving)} a year against scrapping every reject.",
    f"**Change the roller of line B, and re-centre its press.** {band_share:.0%} of that line's defect pixels since 17 August lie in one stripe around column {band} of the picture. Its press runs "
    f"{1000 * (cap_rows['B']['mean'] - SPEC['thickness_target']):.0f} thousandths of a millimetre thick (Cpk {cap_rows['B']['Cpk']:.2f}).",
    f"**Do not promise the customer 1% on the camera alone.** At autumn's defect rate it sends {money_frame.loc[PLAN].iloc[-1]:.2%} defective, which a sample cannot tell from 1%. With the process back to its spring level it would send {sent_spring:.2%}.",
    f"**Reduce the thickness spread of line C.** Its Cp is {cap_rows['C']['Cp']:.2f}; a plate thinner than {THIN} mm is {risk_ratio:.1f} times as likely to crack, and a cracked plate that escapes costs {usd(COST['escape_crack'])}.",
    "**Have the lab examine and name pitted plates now, and retrain.** The classifier rejects them today only because it mistakes them for cracks and scratches.",
    f"**Read the lot label with the camera.** It reads {ok_net.mean():.0%} of labels right and hands {needs_person.mean():.0%} to a person. With the lot, bad coils can be named to the supplier: {coil_found['TP']} of {coil_found['TP'] + coil_found['FN']} found, "
    f"{coil_found['FP']} wrongly accused.",
    f"**For a new finish, measure before choosing where to start.** Fine-tuning the brushed-plate network paid on satin ({gain['satin'][BUDGETS[0]]:+.2f} average precision with {BUDGETS[0]} plates) and not on blasted ({gain['blasted'][BUDGETS[0]]:+.2f}). "
    f"Ask the lab for {BUDGETS[1]} examined plates of each before the camera decides alone.",
    f"**Not adopted, each for a measured reason.** The residual network ({res_choose['recall']:.1%} against {net_choose['recall']:.1%}), three generative models for rare cracks (the best {gen_frame.iloc[2:5, 0].max():.2f} against "
    f"{gen_frame.iloc[1, 0]:.2f} for pasting real cracks), the second-opinion detector as a gate ({usd(second_extra)} a year), and the grid detector for measuring defects (AP {ap_any['AP']:.2f} against {ap_from_masks['AP']:.2f} for boxes read from masks).",
]
for line_ in decisions:
    say("- " + line_)


# %% [markdown]
# ## Tests
#
# The checks below run every time the notebook is built. If one fails, the page is not published.


# %%
def test_the_simulator_gives_the_same_plant_every_time():
    assert same_plant
    redrawn_ = world.pictures(frames.iloc[[5, 500, 5000]])
    assert (redrawn_[0] == pictures[[5, 500, 5000]]).all() and (redrawn_[1] == true_masks[[5, 500, 5000]]).all()


def test_the_split_is_by_time_and_no_plate_sits_on_two_sides():
    assert frames.loc[is_learn, "date"].max() <= sim.LEARN_END < frames.loc[is_choose, "date"].min()
    assert (
        frames.loc[is_choose | cracks_choose, "date"].max()
        < sim.EXAM_START
        <= frames.loc[is_exam | cracks_exam, "date"].min()
    )
    sides = [set(plate_of[m]) for m in (is_learn, is_choose | cracks_choose, is_exam | cracks_exam)]
    assert not (sides[0] & sides[1]) and not (sides[0] & sides[2]) and not (sides[1] & sides[2])
    assert len(sides[0]) == int(is_learn.sum())  # no plate twice in the library after removing the double shots


def test_backpropagation_matches_nudging_and_pytorch():
    assert gap_nudging < 1e-7 and gap_torch < 1e-10


def test_hand_written_optimisers_follow_pytorch():
    recipes_ = (
        (deep.SGD(0.004, momentum=0.9), lambda p: torch.optim.SGD(p, lr=0.004, momentum=0.9)),
        (deep.RMSProp(0.1), lambda p: torch.optim.RMSprop(p, lr=0.1, alpha=0.9)),
        (deep.Adam(0.3), lambda p: torch.optim.Adam(p, lr=0.3)),
    )
    for ours, theirs in recipes_:
        w = torch.tensor([-4.0, 1.5], dtype=torch.float64, requires_grad=True)
        opt, path = theirs([w]), [w.detach().numpy().copy()]
        for _ in range(40):
            opt.zero_grad()
            (0.5 * (w[0] ** 2 + deep.STEEP * w[1] ** 2)).backward()
            opt.step()
            path.append(w.detach().numpy().copy())
        assert np.abs(deep.descend(ours, steps=40) - np.array(path)).max() < 1e-9


def test_softmax_gives_probabilities():
    s_ = deep.softmax(np.array([[2.0, -1.0, 0.5, 9.0], [0.0, 0.0, 0.0, 0.0]]))
    assert np.allclose(s_.sum(1), 1) and (s_ > 0).all() and np.allclose(s_[1], 0.25)
    assert (
        deep.softmax(np.array([1.0, 2.0, 3.0]), 0.5).max()
        > deep.softmax(np.array([1.0, 2.0, 3.0])).max()
        > deep.softmax(np.array([1.0, 2.0, 3.0]), 3.0).max()
    )


def test_shop_floor_formulas_on_cases_with_a_known_answer():
    o = floor.oee(480, 432, 100, 95, 4.0)
    assert (
        abs(o["availability"] - 0.9) < 1e-12
        and abs(o["quality"] - 0.95) < 1e-12
        and abs(o["OEE"] - 0.9 * (400 / 432) * 0.95) < 1e-12
    )
    centred, shifted = floor.capability(np.random.default_rng(0).normal(10, 1, 20000), 6, 14), floor.capability(
        np.random.default_rng(0).normal(11, 1, 20000), 6, 14
    )
    assert (
        abs(centred["Cp"] - centred["Cpk"]) < 0.02
        and abs(centred["Cp"] - 4 / 3) < 0.03
        and shifted["Cpk"] < shifted["Cp"] - 0.25
    )
    assert abs(floor.exact_binomial(41, 1500, 0.01).p - st.binom.sf(40, 1500, 0.01)) < 1e-12
    from statsmodels.stats.contingency_tables import cochrans_q

    assert abs(q_test.statistic - cochrans_q(right.astype(int)).statistic) < 1e-8


def test_overlap_scores_on_cases_with_a_known_answer():
    a, b = np.array([[0, 0, 10, 10]]), np.array([[5, 0, 15, 10]])
    assert (
        vi.box_iou(a, a)[0, 0] == 1
        and abs(vi.box_iou(a, b)[0, 0] - 1 / 3) < 1e-12
        and vi.box_iou(a, np.array([[20, 20, 30, 30]]))[0, 0] == 0
    )
    m1, m2 = np.zeros((8, 8), bool), np.zeros((8, 8), bool)
    m1[:4], m2[2:6] = True, True
    iou = vi.mask_iou(m1, m2)
    assert abs(iou - 1 / 3) < 1e-12 and abs(vi.dice(m1, m2) - 2 * iou / (1 + iou)) < 1e-12
    truths_ = {"p": np.array([[0, 0, 10, 10]]), "q": np.array([[5, 5, 15, 15]])}
    dets_ = [("p", 0.9, [0, 0, 10, 10]), ("q", 0.8, [30, 30, 40, 40]), ("q", 0.7, [5, 5, 15, 14])]
    assert (
        abs(vi.average_precision(dets_, truths_)["AP"] - 5 / 6) < 1e-12
    )  # right, wrong, right: half the recall at precision 1, the other half at 2/3
    assert vi.nms(np.array([[0, 0, 10, 10], [1, 0, 11, 10], [30, 30, 40, 40]]), np.array([0.9, 0.8, 0.7]), 0.3) == [0, 2]


def test_the_detector_reads_back_the_boxes_it_is_taught():
    boxes_ = [[{"kind": "stain", "x0": 10.0, "y0": 20.0, "x1": 26.0, "y1": 30.0}]]
    target = locate.grid_targets(boxes_, KINDS)
    gy, gx = np.argwhere(target[0, 0].numpy() > 0.5)[0]
    cx, cy, w, h = (
        (gx + float(target[0, 1, gy, gx])) * locate.CELL,
        (gy + float(target[0, 2, gy, gx])) * locate.CELL,
        float(target[0, 3, gy, gx]) * 64,
        float(target[0, 4, gy, gx]) * 64,
    )
    assert (
        np.allclose([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], [10, 20, 26, 30], atol=1e-4)
        and KINDS[int(target[0, 5, gy, gx])] == "stain"
    )


def test_predictions_are_made_in_evaluation_mode_and_do_not_depend_on_the_batch():
    alone, together = train.predict(plate_net, Xn[exam[:1]]), train.predict(plate_net, Xn[exam[:64]])
    assert not plate_net.training and np.abs(alone[0] - together[0]).max() < 1e-5


def test_scaling_each_picture_by_itself_removes_the_lamp():
    some = X[exam[:50]]
    assert float((own_scale(dim(some, 0.84)) - own_scale(some)).abs().max()) < 1e-3


def test_alarm_levels_were_set_on_the_summer_only():
    assert (
        CUT == float(levels[summer_bill.argmin()])
        and abs((score_net[is_choose][~truth_choose] >= cut_net).mean() - inspector_false_reject) < 2e-3
    )
    assert not (is_choose & is_exam).any() and frames.loc[is_choose, "date"].max() < frames.loc[is_exam, "date"].min()


def test_the_check_symbol_catches_a_wrong_digit():
    text = real_lots["label"][0]
    assert ocr.passes_check(text) and len(text) == 16 and ocr.cells(strips[0], 16).shape == (16, ocr.CROP_H, ocr.CROP_W)
    digit = next(i for i, c in enumerate(text[:-2]) if c.isdigit())
    wrong = [text[:digit] + d + text[digit + 1 :] for d in "0123456789" if d != text[digit]]
    assert all(
        not ocr.passes_check(t) for t in wrong
    )  # modulo 11 with weights 2 to 10: any single wrong digit changes the symbol


def test_the_money_adds_up():
    assert np.allclose(money_frame["total per year"], money_frame[["scrap", "polish", "escapes", "inspection"]].sum(axis=1))
    assert (
        not (send_to_polish & ~rejected_cam).any()
        and abs(saving - (money_frame.loc[TODAY, "total per year"] - money_frame.loc[PLAN, "total per year"])) < 1e-6
    )
    assert abs(sent[PLAN][0] / sent[PLAN][1] - money_frame.loc[PLAN].iloc[-1]) < 1e-12


def test_every_topic_was_demonstrated():
    assert missing_topics == [] and len(TOPICS) == 57
    assert set(covered()) >= {en for _, en, _ in TOPICS}


def test_the_summary_quotes_what_the_code_produced():
    assert figures() == PINS


# %%
def figures():
    """The figures quoted in the summary at the top, as the code above produced them."""
    return {
        "data": (f"{len(plates):,}", f"{int(is_learn.sum()):,}", f"{int(is_choose.sum()):,}", f"{len(exam):,}"),
        "plant": (
            f"{oee_table.loc['plant', 'OEE']:.1%}",
            f"{cap_rows['B']['Cpk']:.2f}",
            f"{cap_rows['C']['Cp']:.2f}",
            f"{claim_tests[last_q].extra['rate']:.1%}",
            usd(waste_table.loc["total", "per year"]),
        ),
        "summer": (
            f"{bench['recall']:.1%}",
            f"{base['recall']:.1%}",
            f"{net_choose['recall']:.1%}",
            f"{inspector_false_reject:.1%}",
        ),
        "exam": (
            f"{man_exam['recall']:.1%}",
            f"{net_exam['recall']:.1%}",
            f"{1 - net_exam['specificity']:.1%}",
            f"{exam_table.iloc[2]['recall']:.1%}",
            f"{kind_table.loc['pit', 'the network']:.0%}",
        ),
        "where": (
            f"{map50['mAP']:.2f}",
            f"{ap_from_masks['AP']:.2f}",
            f"{seg_table.loc['all'].iloc[0]:.2f}",
            f"{band_share:.0%}",
            f"{band}",
        ),
        "money": (
            usd(money_frame.loc[TODAY, "total per year"]),
            usd(money_frame.loc[PLAN, "total per year"]),
            usd(saving),
            f"{payback_months:.1f}",
            f"{money_frame.loc[TODAY].iloc[-1]:.2%}",
            f"{money_frame.loc[PLAN].iloc[-1]:.2%}",
            f"{sent_spring:.2%}",
        ),
        "not kept": (
            f"{res_choose['recall']:.1%}",
            f"{gen_frame.iloc[2:5, 0].max():.2f}",
            f"{gen_frame.iloc[1, 0]:.2f}",
            f"{pit_table.iloc[0, 0]:.0%}",
            f"{pit_table.iloc[1:4, 0].max():.0%}",
            f"{ocr_table.iloc[1, 1]:.1%}",
        ),
    }


PINS = {
    "data": ("233,423", "6,000", "4,000", "6,000"),
    "plant": ("80.9%", "0.87", "0.91", "2.0%", "$587,774"),
    "summer": ("64.6%", "54.4%", "78.5%", "1.4%"),
    "exam": ("60.7%", "85.0%", "2.9%", "82.0%", "100%"),
    "where": ("0.47", "0.70", "0.77", "72%", "44"),
    "money": ("$918,169", "$366,935", "$551,235", "1.1", "2.67%", "0.87%", "0.47%"),
    "not kept": ("79.0%", "0.75", "0.83", "59%", "100%", "91.9%"),
}  # the figures quoted in the summary at the top; the last test fails if the code no longer produces them
exit_code = ipytest.run("-q", "-rA", "--no-header", "-p", "no:cacheprovider", "--color=no")
assert exit_code == 0, "a test failed: the page must not be built"


# %% tags=["export"]
# Everything the project page shows is written here by the code above; nothing on the page is typed by hand.
series_of = lambda values, nd=4: [
    None if pd.isna(v) else round(float(v), nd) for v in np.asarray(values, dtype=float).ravel()
]  # noqa: E731
records = lambda frame: json.loads(frame.to_json(orient="records", date_format="iso"))  # noqa: E731
day = lambda d: None if d is None or pd.isna(d) else f"{pd.Timestamp(d):%Y-%m-%d}"  # noqa: E731
sweep_levels = np.unique(
    np.append(levels[:: max(1, len(levels) // 50)], CUT)
)  # the level chosen in chapter 15 is one of the stops
sweep = []
for t in sweep_levels:  # the exam, replayed at every alarm level: what the slider of the page moves through
    rej = score_net[exam] >= t
    sweep.append(
        {
            "level": float(t),
            "rejected": float(rej.mean()),
            "caught": float(rej[truth_lab].mean()),
            "sound_rejected": float(rej[~truth_lab].mean()),
            "sent_defective": float((~rej & truth_sim).sum() / max((~rej).sum(), 1)),
            "cost_per_1000": 1000 * float((rej * COST["scrap"] + (~rej & truth_sim) * ESCAPE(kind_sim)).mean()),
        }
    )
man_rej = exam_said[MAN]
results = {
    "seed": SEED,
    "data": {
        "plates": int(len(plates)),
        "frames": int(len(frames)),
        "learn": int(is_learn.sum()),
        "choose": int(is_choose.sum()),
        "exam": int(len(exam)),
        "cracks_choose": int(cracks_choose.sum()),
        "cracks_exam": int(cracks_exam.sum()),
        "duplicates": int(duplicate.sum()),
        "library_defect_share": library_rate,
        "line_defect_share": line_rate,
        "missed_by_lab": float(missed_by_lab[is_learn].sum() / true_defect[is_learn].sum()),
        "lamp_drop": lamp_drop,
        "exam_defective": int(truth_lab.sum()),
        "pits": int(pit_rows.sum()),
        "new_learn": int(new_learn["satin"].sum()),
        "new_exam": int(new_exam["satin"].sum()),
    },
    "plant": {
        "oee": {k_: {c: float(v) for c, v in row.items()} for k_, row in oee_table.iterrows()},
        "capability": {ln: {k_: float(v) for k_, v in cap_rows[ln].items()} for ln in "ABC"},
        "spec": [LOW, HIGH],
        "claims": [
            {
                "quarter": q,
                "rate": float(r.extra["rate"]),
                "low": float(r.ci[0]),
                "high": float(r.ci[1]),
                "p": float(r.p),
                "defective": int(r.statistic),
            }
            for q, r in claim_tests.items()
        ],
        "true_sent": {q: float(v) for q, v in true_outgoing.items()},
        "weekly": {
            "weeks": [day(w) for w in b_weeks["week"]],
            **{
                ln: series_of(
                    weekly.loc[weekly["line"] == ln, "rejected"].to_numpy()
                    / weekly.loc[weekly["line"] == ln, "made"].to_numpy()
                )
                for ln in "ABC"
            },
            "upper_b": series_of(chart_b["upper"]),
        },
        "roller_start": day(EVENTS["roller"]["start"]),
        "ring_roller": day(ring_roller),
        "early_rings": int(len(early_rings)),
        "waste_today": {k_: float(v) for k_, v in waste_today.items()},
        "risk_ratio": float(risk_ratio),
        "thin": THIN,
        "first_alarm": first_alarm,
        "alloy_start": day(EVENTS["alloy"]["start"]),
    },
    "summer": {
        "inspector": {k_: float(v) for k_, v in bench.items()},
        "baseline": {k_: float(v) for k_, v in base.items()},
        "network": {k_: float(v) for k_, v in net_choose.items()},
        "false_reject": inspector_false_reject,
        "auc": {
            "baseline": float(ladder.iloc[1, 0]),
            "network": float(roc_auc_score(truth_choose, score_net[is_choose])),
            "pixels": auc_pixels,
        },
        "duel": {k_: float(v) for k_, v in duel_inspector.items()},
        "augmentation": records(aug_frame.reset_index(names="recipe")),
        "by_kind": records(caught_by_kind.reset_index(names="kind")),
        "twin_passed": twin_passed,
        "weights": int(nets.count(plate_net)),
        "seconds": float(history_main["seconds"]),
        "residual": {"caught": float(res_choose["recall"]), "weights": int(nets.count(res_net)), "p": float(duel_res["p"])},
    },
    "transfer": {
        "table": records(
            transfer_frame.groupby(["finish", "strategy", "labelled plates"])["average precision"].mean().reset_index()
        ),
        "unchanged": ap_zero,
        "budgets": list(BUDGETS),
        "strategies": strategies,
    },
    "compare": {
        "right": {k_: float(v) for k_, v in q_test.extra["right"].items()},
        "q": float(q_test.statistic),
        "p": float(q_test.p),
        "pairs": records(pair_table.reset_index(names="pair")),
        "folds": records(fold_table.reset_index(names="fold")),
        "friedman_p": float(fried.p),
        "critical": float(critical),
        "mean_rank": {k_: float(v) for k_, v in mean_rank.items()},
    },
    "where": {
        "ap": {k_: float(v) for k_, v in map50["per_class"].items()},
        "map50": float(map50["mAP"]),
        "map30": float(map30["mAP"]),
        "map_strict": float(map_strict["mAP"]),
        "ap_any": float(ap_any["AP"]),
        "ap_masks": float(ap_from_masks["AP"]),
        "dice": records(seg_table.reset_index(names="kind")),
        "skips": [float(skip_dice[True].mean()), float(skip_dice[False].mean())],
        "rework": {k_: float(v) for k_, v in rework_scores.items()},
        "band": band,
        "band_share": band_share,
        "band_before": band_before,
        "columns": {name: series_of(grid_.mean(0)) for name, grid_ in heat.items()},
        "marked_ratio": marked_ratio,
    },
    "odd": {
        "summer": records(odd_table.reset_index(names="method")),
        "pits": records(pit_table.reset_index(names="method")),
        "best": best_odd,
        "named": {k_: float(v) for k_, v in said_as.items()},
        "ring": day(ring_pits),
        "weeks": [day(w) for w in weekly_audit.index],
        "crack_share": series_of(odd_chart["rate"]),
        "crack_limit": series_of(odd_chart["upper"]),
    },
    "rare": {
        "table": records(gen_frame.reset_index(names="training set")),
        "cracks": int(len(crack_rows)),
        "held_cracks": int(len(held_cracks)),
        "gap": [gap_point, float(gap_lo), float(gap_hi)],
        "novelty": novelty,
        "best": best_gen,
    },
    "ocr": {
        "table": records(ocr_table.reset_index(names="reader")),
        "labels": int(len(real_lots)),
        "by_printer": {ln: float(v) for ln, v in by_printer.items()},
        "misread": int((~ok_net).sum()),
        "caught_by_check": int((~ok_net & ~passes).sum()),
        "by_hand": float(needs_person.mean()),
        "undetected": int((silent & ~needs_person).sum()),
        "coils": {k_: int(coil_found[k_]) for k_ in ("TP", "FP", "FN")},
    },
    "exam": {
        "table": records(exam_table.reset_index(names="judge")),
        "by_kind": records(kind_table.reset_index(names="kind")),
        "by_line": records(exam_line.reset_index(names="line")),
        "duel": {k_: float(v) for k_, v in fair_duel.items()},
        "cut": CUT,
        "summer_at_cut": {k_: float(v) for k_, v in summer_at_cut.items()},
        "recall_truth": recall_sim,
        "ceiling": ceiling_recall,
        "sweep": sweep,
        "inspector": {
            "rejected": float(man_rej.mean()),
            "caught": float(man_rej[truth_lab].mean()),
            "sound_rejected": float(man_rej[~truth_lab].mean()),
            "sent_defective": float((~man_rej & truth_sim).sum() / (~man_rej).sum()),
            "cost_per_1000": 1000 * float((man_rej * COST["scrap"] + (~man_rej & truth_sim) * ESCAPE(kind_sim)).mean()),
        },
    },
    "money": {
        "table": records(money_frame.reset_index(names="policy")),
        "saving": saving,
        "payback_months": payback_months,
        "polish_saving": polish_saving,
        "polished_ok": polished_ok,
        "second_extra": second_extra,
        "sent_spring": sent_spring,
        "spring_rate": spring_rate,
        "prevalence": prevalence,
        "scenarios": records(scenario_frame.reset_index(names="defect rate")),
        "p_today": float(spec_today.p),
        "p_plan": float(spec_plan.p),
        "cost": {k_: (v if not isinstance(v, dict) else None) for k_, v in COST.items()},
        "year_plates": int(year_plates),
    },
    "watch": records(watch),
    "card": records(card.reset_index().rename(columns={"index": "item", "Model card: plate inspection": "text"})),
    "decisions": decisions,
    "pins": figures(),
    "tests_run": 15,
    "covered": covered(),
    "where_topics": story.where(),
    "seconds": round(time.time() - T0),
    "python": platform.python_version(),
    "versions": {
        p: version(p)
        for p in (
            "numpy",
            "pandas",
            "scikit-learn",
            "scipy",
            "torch",
            "opencv-python-headless",
            "statsmodels",
            "matplotlib",
        )
    },
}
Path("_out").mkdir(exist_ok=True)
Path("_out/ml08_visual_inspection.results.json").write_text(json.dumps(results, indent=1, default=float), encoding="utf-8")
print(f"{len(TOPICS)} topics · {results['tests_run']} tests · {results['seconds']} seconds")
