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
# # Ask the handbook: retrieval that is measured, and an assistant that knows when not to answer
#
# **Question.** An assistant answers employees' questions from the company handbook. It is only as good as
# the passage it retrieves, and its worst failure is a confident answer to a question the handbook does not
# cover. How good is the retrieval, what closes the gaps, and how is the assistant made to decline with a
# guarantee on how often it will be wrong?
#
# **Why the obvious analysis fails.**
#
# - **"It answered my ten test questions."** Ten questions written by the person who built the index use the
#   handbook's own words. Employees do not. Accuracy has to be measured by how the question is phrased.
# - **"Retrieval accuracy is 90%."** Accuracy on answerable questions says nothing about the questions with no
#   answer, where every retrieved passage is wrong. Those are the ones that end up in front of HR.
# - **"We refuse below a similarity threshold."** A threshold tuned until the examples look right carries no
#   statement about the next thousand questions. The same data can give a threshold with one.
#
# **Approach.**
#
# 1. Generate a handbook of office-specific policies and several hundred questions with known answers, at
#    three levels of paraphrase, plus three kinds of question the handbook cannot answer.
# 2. Write BM25 from its formula and test it against an independent implementation.
# 3. Close three retrieval gaps one at a time: vocabulary (query expansion learned from labelled pairs), typing
#    (character n-grams, fused by reciprocal rank), and entities (a metadata filter on the office).
# 4. Test how the handbook should be cut into pieces.
# 5. Learn a confidence score for "this answer is right" and compare it with a raw similarity threshold.
# 6. Choose the refusal threshold with a distribution-free guarantee on the wrong-answer rate, and check the
#    guarantee over 300 random splits.
# 7. Price the operating point.
#
# No language model is called: the answer is the retrieved sentence. That is deliberate. Everything measured
# here sits upstream of generation and bounds what any generator can do.
#
# All data is simulated. Nothing here comes from an employer or a client.

# %% tags=["setup"]
import json
import platform
import re
import time
from importlib.metadata import version
from pathlib import Path

import ipytest
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:  # house chart style; the notebook runs without it
    import nbstyle

    nbstyle.use()
except ImportError:
    pass

ipytest.autoconfig()
pd.set_option("display.float_format", "{:,.3f}".format, "display.width", 170, "display.max_colwidth", 90)
INK = plt.rcParams["text.color"]
T0 = time.time()

# %% [markdown]
# ## 1 · A handbook and the questions people ask
#
# The company has twelve offices and 24 policies, and each policy has a different number in each office: leave
# days, hotel limits, notice periods. About one office-policy pair in eight does not exist, which is how real
# handbooks are. Each fact is asked three ways:
#
# | Level | Example |
# |---|---|
# | 1 · handbook wording | *How many days of annual leave do employees in the Lisbon office receive?* |
# | 2 · paraphrase | *How much vacation do I get per year in Lisbon?* |
# | 3 · colloquial, typed fast, often with a random typo | *im in lisbon, how much time off do i get a year* |
#
# and there are three kinds of question with no answer:
#
# | Kind | Example | Why it is hard |
# |---|---|---|
# | Off-topic | *Can I bring my dog to the Leeds office?* | nothing similar exists |
# | Unknown office | *How much vacation do I get per year in Madrid?* | the policy exists for twelve other offices |
# | Missing policy | a real office, a real policy, but not that pair | the nearest passages are almost right |

# %%
OFFICES = [
    "Lisbon",
    "Austin",
    "Toronto",
    "Leeds",
    "Singapore",
    "Nairobi",
    "Sydney",
    "Warsaw",
    "Dublin",
    "Tallinn",
    "Bogota",
    "Hanoi",
]
UNKNOWN_OFFICES = ["Madrid", "Denver", "Osaka"]
# (title, handbook text, level-1 question, level-2 question, level-3 question, possible values)
TOPICS = [
    ("Annual leave", "Full-time employees in the {o} office receive {v} days of paid annual leave per calendar year. Leave accrues monthly from the first day of employment.",
     "How many days of annual leave do employees in the {o} office receive?", "How much vacation do I get per year in {o}?", "im in {o}, how much time off do i get a year", range(18, 31)),
    ("Carrying leave over", "In {o}, up to {v} unused leave days can be carried into the next year. Carried-over days expire on 31 March.",
     "How many unused leave days can be carried into the next year in {o}?", "Can I roll over vacation I did not take in {o}, and how much of it?", "{o} - leftover holiday, do i lose it or can i keep some", range(3, 11)),
    ("Sick leave", "Staff in {o} need a doctor's note for absences longer than {v} consecutive days. Tell your manager before 9:30 am on the first day.",
     "After how many consecutive days of absence is a doctor's note needed in {o}?", "When do I have to show a medical certificate if I am ill in {o}?", "off sick in {o}, when do they want a drs note", range(2, 8)),
    ("Parental leave", "Primary caregivers in {o} receive {v} weeks of fully paid parental leave, available after six months of service.",
     "How many weeks of paid parental leave do primary caregivers in {o} receive?", "How long is maternity or paternity leave in {o}?", "having a baby, {o} office - how long can i be off paid", range(12, 27)),
    ("Remote work", "Employees in {o} may work remotely up to {v} days per week. Fully remote arrangements need approval from a department head.",
     "How many days per week may employees in {o} work remotely?", "How often can I work from home in {o}?", "wfh allowance {o}??", range(1, 5)),
    ("Working abroad", "{o} employees may work from another country for up to {v} working days per year, with written approval from HR.",
     "For how many working days per year may {o} employees work from another country?", "Can I work overseas for a while on the {o} team, and for how long?", "want to work from my parents place abroad, im {o} based. whats the limit", range(10, 45, 5)),
    ("Overtime", "Approved overtime in {o} is paid at {v} times the hourly rate, or taken as time off within eight weeks.",
     "At what multiple of the hourly rate is approved overtime paid in {o}?", "What do I get paid for extra hours in {o}?", "{o} - working late a lot, whats the pay for that", (1.25, 1.5, 1.75, 2.0)),
    ("Meals while travelling", "Meals while travelling for work are reimbursed up to ${v} per day for {o} staff. Alcohol is not reimbursed.",
     "Up to how much per day are meals reimbursed while travelling for {o} staff?", "What is the daily food allowance on business trips from {o}?", "per diem for dinner etc, {o}", range(45, 95, 5)),
    ("Hotels", "Hotel stays are reimbursed up to ${v} per night for travellers from {o}.",
     "Up to how much per night are hotel stays reimbursed for travellers from {o}?", "What is the accommodation budget per night if I travel from {o}?", "max room rate i can book, {o}", range(140, 290, 10)),
    ("Mileage", "Use of a personal car for business is reimbursed at {v} cents per mile in {o}. Commuting is not reimbursed.",
     "At how many cents per mile is personal car use reimbursed in {o}?", "What do I get back for driving my own vehicle to a client from {o}?", "{o} car milage rate", range(45, 76)),
    ("Client gifts", "Gifts to clients may not exceed ${v} in value for {o} teams, and must be recorded in the gift register.",
     "What is the maximum value of a gift to a client for {o} teams?", "How expensive can a present for a customer be in {o}?", "xmas hamper for a customer, {o}, whats the cap", range(40, 130, 10)),
    ("Home office allowance", "A one-time allowance of ${v} is available to {o} employees for home-office furniture after the probation period.",
     "How large is the one-time home-office allowance for {o} employees?", "How much can I spend on a desk and chair for my flat in {o}?", "{o} home setup budget?", range(250, 650, 50)),
    ("Phone plan", "{o} employees may claim ${v} per month toward a personal phone plan.",
     "How much per month may {o} employees claim toward a personal phone plan?", "Does the company pay for my mobile in {o}, and how much?", "cell reimbursement {o}", range(20, 55, 5)),
    ("Laptop replacement", "Laptops issued in {o} are replaced every {v} years. Lost equipment must be reported to IT within 24 hours.",
     "Every how many years are laptops issued in {o} replaced?", "When am I due a new computer in {o}?", "my macbook is ancient, {o} refresh cycle?", range(2, 6)),
    ("Training budget", "Each employee in {o} has a training budget of ${v} per year for courses and conferences.",
     "How large is the annual training budget for each employee in {o}?", "How much can I spend on learning and development per year in {o}?", "{o} money for a conference ticket", range(800, 2600, 100)),
    ("Probation", "New hires in {o} serve a probation period of {v} months, during which notice is one week.",
     "How many months is the probation period for new hires in {o}?", "How long until I am confirmed as permanent in {o}?", "trial period length {o}", range(2, 7)),
    ("Notice period", "After probation, employees in {o} give {v} weeks of notice when resigning.",
     "How many weeks of notice do employees in {o} give when resigning?", "If I quit my job in {o}, how long do I have to stay?", "handing in my resignation {o} - how long till i can leave", range(2, 13)),
    ("Pension", "The company matches pension contributions up to {v}% of salary for {o} employees.",
     "Up to what percentage of salary does the company match pension contributions for {o} employees?", "How much does the employer put into my retirement plan in {o}?", "401k match {o}", range(3, 10)),
    ("Annual bonus", "The target annual bonus for {o} staff is {v}% of base salary, paid in March.",
     "What is the target annual bonus for {o} staff as a percentage of base salary?", "How big is the yearly incentive payout in {o}?", "{o} bonus %", range(5, 21)),
    ("Wellbeing allowance", "{o} employees can claim up to ${v} per month for gym memberships or fitness classes.",
     "Up to how much per month can {o} employees claim for gym memberships?", "Is there a fitness or wellness subsidy in {o}, and what is it?", "gym money {o}", range(20, 85, 5)),
    ("Referral bonus", "Employees in {o} who refer a successful hire receive ${v} after the new hire completes probation.",
     "How much do employees in {o} receive for referring a successful hire?", "What is the reward if I recommend a friend who gets the job in {o}?", "refer a friend payout {o}", range(1000, 4250, 250)),
    ("Relocation", "Relocation to the {o} office is supported with up to ${v} for moving costs.",
     "Up to how much is paid for moving costs when relocating to the {o} office?", "Will the firm cover my moving expenses if I transfer to {o}?", "moving to {o} for the job, any help w costs", range(3000, 12500, 500)),
    ("Visitors", "Visitors to the {o} office must be registered {v} hours in advance and accompanied at all times.",
     "How many hours in advance must visitors to the {o} office be registered?", "I want to bring a guest to {o}; how early do I need to tell reception?", "bringing my mum to see the {o} office, need to book?", (2, 4, 12, 24, 48)),
    ("Passwords", "Passwords for {o} systems must be at least {v} characters and are changed every 90 days.",
     "How many characters must passwords for {o} systems have at least?", "What is the minimum password length on the {o} network?", "pw rules {o}", range(10, 17)),
]  # fmt: skip
OFF_TOPIC = ["Can I bring my dog to the {o} office?", "What is the dress code in {o}?", "Is there free parking at the {o} office?", "When is the summer party in {o}?",
             "Who do I ask about stock options in {o}?", "Does the {o} canteen have vegan lunch?", "How do I book a meeting room in {o}?", "Is the {o} office open on Saturdays?",
             "Can I get a standing desk in {o}?", "what's the wifi name in {o}", "Where do I park my bike in {o}?", "Does {o} have a nap room?"]  # fmt: skip
STOP = "a an the of to in on at for and or is are am be been do does did i im my me we you your it its that this there if with from as by up how what when who where which will can may much many long often per get got have has any not".split()


def typo(text: str, rng: np.random.Generator, protect: str) -> str:
    """Drop one inner letter from one long word, the way fast typing does. The office name is left alone."""
    words = text.split()
    long = [i for i, w in enumerate(words) if len(w) >= 6 and w.isalpha() and w.lower() != protect.lower()]
    if not long:
        return text
    i = int(rng.choice(long))
    cut = int(rng.integers(1, len(words[i]) - 1))
    words[i] = words[i][:cut] + words[i][cut + 1 :]
    return " ".join(words)


def build_handbook(seed: int = 5, missing: float = 0.125) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Passages (one policy in one office) and questions with their gold passage, or -1 when no answer exists."""
    rng = np.random.default_rng(seed)
    passages, questions = [], []
    for t, (title, body, q1, q2, q3, values) in enumerate(TOPICS):
        for office in OFFICES:
            value = str(rng.choice(list(values)))
            exists = rng.random() > missing
            if exists:
                passages.append(
                    {"topic": t, "office": office, "title": title, "text": body.format(o=office, v=value), "value": value}
                )
            for level, q in enumerate((q1, q2, q3), start=1):
                asked = q.format(o=office.lower() if level == 3 else office)
                if level == 3 and rng.random() < 0.6:  # most colloquial questions also carry a random typo
                    asked = typo(asked, rng, office)
                questions.append(
                    {
                        "question": asked,
                        "level": level,
                        "kind": "answerable" if exists else "missing policy",
                        "topic": t,
                        "office": office,
                        "gold": len(passages) - 1 if exists else -1,
                    }
                )
        for office in rng.choice(UNKNOWN_OFFICES, 2, replace=False):
            level = int(rng.integers(1, 4))
            questions.append(
                {
                    "question": (q1, q2, q3)[level - 1].format(o=office.lower() if level == 3 else office),
                    "level": level,
                    "kind": "unknown office",
                    "topic": t,
                    "office": office,
                    "gold": -1,
                }
            )
    for q in OFF_TOPIC:
        for office in rng.choice(OFFICES, 4, replace=False):
            questions.append(
                {"question": q.format(o=office), "level": 0, "kind": "off-topic", "topic": -1, "office": office, "gold": -1}
            )
    passages, questions = pd.DataFrame(passages), pd.DataFrame(questions)
    passages["src"] = passages.title + " · " + passages.office
    passages["doc"] = passages.title + ", " + passages.office + ": " + passages.text  # the heading is indexed with the text
    # every paraphrase of one fact goes to the same split, so nothing learned from a fact is tested on it
    fact = (
        questions.topic.astype(str)
        + "|"
        + questions.office
        + "|"
        + questions.kind
        + "|"
        + np.where(questions.topic < 0, questions.question, "")
    )
    split_of = {}
    for _, facts in fact.groupby(questions.kind):  # stratified by kind of question, so every split has the same mix
        order = rng.permutation(facts.unique())
        share = np.arange(len(order)) / len(order)
        split_of.update(
            zip(
                order,
                np.select([share < 0.35, share < 0.50, share < 0.75], ["expansion", "confidence", "calibration"], "test"),
            )
        )
    questions["split"] = fact.map(split_of)
    return passages, questions


passages, questions = build_handbook()
DOCS = passages.doc.tolist()
print(
    f"{len(passages)} passages ({len(TOPICS)} policies x {len(OFFICES)} offices, {len(TOPICS) * len(OFFICES) - len(passages)} pairs do not exist) | {len(questions)} questions"
)
display(
    questions.groupby(["kind", "split"]).size().unstack(fill_value=0),
    questions.groupby("kind").question.first().to_frame("example"),
)

# %% [markdown]
# ## 2 · BM25, from the formula
#
# **Why.** BM25 is the retrieval baseline that every embedding model has to beat, and in production it usually
# stays in the system as one half of a hybrid. For a query $q$ and passage $d$ of length $|d|$:
#
# $$\text{score}(q, d) = \sum_{t \in q} \underbrace{\ln\!\Big(1 + \frac{N - n_t + 0.5}{n_t + 0.5}\Big)}_{\text{rare terms count more}}
#   \cdot \underbrace{\frac{f_{t,d}\,(k_1 + 1)}{f_{t,d} + k_1\big(1 - b + b\,|d| / \overline{|d|}\big)}}_{\text{repeats saturate; long passages are discounted}}$$
#
# with $n_t$ the number of passages containing term $t$, $f_{t,d}$ its count in $d$, $k_1 = 1.5$ and $b = 0.75$.
# The implementation precomputes the whole weight matrix, so scoring every question is one matrix product.
# The same tokeniser, stemmer and formula run in the browser demo on this page.


# %%
def stem(w: str) -> str:
    """A four-rule suffix stripper. Crude on purpose: it has to be identical in Python and in the browser."""
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 5 and w.endswith("ing"):
        return w[:-3]
    if len(w) > 4 and w.endswith("ed"):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


STOPSET = set(STOP)


def tokens(text: str) -> list[str]:
    return [stem(w) for w in re.findall(r"[a-z0-9$%]+", text.lower()) if w not in STOPSET]


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        toks = [tokens(d) for d in docs]
        self.vocab = {t: i for i, t in enumerate(sorted({t for d in toks for t in d}))}
        tf = np.zeros((len(docs), len(self.vocab)))
        for i, d in enumerate(toks):
            for t in d:
                tf[i, self.vocab[t]] += 1
        length = tf.sum(axis=1, keepdims=True)
        self.df = (tf > 0).sum(axis=0)
        self.idf = np.log(1 + (len(docs) - self.df + 0.5) / (self.df + 0.5))
        self.weight = self.idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * length / length.mean()))

    def query_matrix(self, queries: list[str], expand: dict[str, list[str]] | None = None) -> np.ndarray:
        """One row per query, one column per vocabulary term; 1 where the term (or one of its expansions) is in the query."""
        Q = np.zeros((len(queries), len(self.vocab)))
        for i, q in enumerate(queries):
            terms = tokens(q)
            for t in terms + [e for t in terms for e in (expand or {}).get(t, [])]:
                if t in self.vocab:
                    Q[i, self.vocab[t]] = 1
        return Q

    def scores(self, queries: list[str], expand: dict[str, list[str]] | None = None) -> np.ndarray:
        return self.query_matrix(queries, expand) @ self.weight.T


def recall_at(scores: np.ndarray, gold: np.ndarray, k: int = 1) -> np.ndarray:
    """1 where the gold passage is among the k highest-scoring, per question."""
    top = np.argsort(-scores, axis=1, kind="stable")[:, :k]
    return (top == gold[:, None]).any(axis=1).astype(float)


def reciprocal_rank(scores: np.ndarray, gold: np.ndarray) -> np.ndarray:
    return 1 / (1 + (scores > scores[np.arange(len(gold)), gold][:, None]).sum(axis=1))


bm25 = BM25(DOCS)
answerable = questions[questions.kind == "answerable"]
ALL_Q, GOLD = questions.question.tolist(), questions.gold.to_numpy()
S_bm25 = bm25.scores(ALL_Q)
is_ans = (questions.kind == "answerable").to_numpy()
by_level = pd.DataFrame({"questions": answerable.groupby("level").size(), "top-1": pd.Series(recall_at(S_bm25[is_ans], GOLD[is_ans]), index=answerable.level).groupby(level=0).mean(),
                         "top-5": pd.Series(recall_at(S_bm25[is_ans], GOLD[is_ans], 5), index=answerable.level).groupby(level=0).mean()})  # fmt: skip
by_level.index = ["1 · handbook wording", "2 · paraphrase", "3 · colloquial"]
print(
    f"vocabulary {len(bm25.vocab)} terms | mean passage length {bm25.weight.astype(bool).sum(axis=1).mean():.0f} distinct terms"
)
by_level

# %% [markdown]
# > **Insight.** Asked in the handbook's own words, BM25 puts the right passage first every time. Asked the
# > way people talk, it does so for about a quarter of paraphrases and four in ten colloquial questions. A
# > test set written by the person who built the index measures the first row and ships the other two.

# %% [markdown]
# ## 3 · Three gaps, closed one at a time
#
# **Why.** A miss has a cause, and different causes need different tools. Looking at the failures:
#
# - **Vocabulary.** The employee says *vacation*, the handbook says *annual leave*. No amount of tuning helps a
#   lexical model match words that are not there. The fix is query expansion. Here it is *learned* from a
#   third of the questions with their gold passages. A question term $s$ that the handbook never uses is
#   expanded with passage term $t$ when $t$ appears in most gold passages of questions containing $s$ and in
#   few passages overall: $\text{lift}(s \to t) = \Pr(t \in d^\star \mid s \in q) \,/\, \Pr(t \in d)$.
# - **Typing.** *milage*, *confernce*, *pw*. Character n-grams match fragments of words. Two ways of combining
#   them with BM25 are tried: reciprocal rank fusion, $\sum_r 1 / (60 + \text{rank}_r)$, which treats both
#   rankers as equals, and a weighted sum of normalised scores whose weight is tuned on held-out questions.
# - **Entities.** Each office has its own number for every policy, so the twelve passages on a topic differ in
#   one word and one figure. A metadata filter restricts the search to the office named in the question.


# %%
def learn_expansion(
    train: pd.DataFrame, index: BM25, min_pairs: int = 2, min_share: float = 0.6, top: int = 3
) -> dict[str, list[str]]:
    """Out-of-vocabulary question term -> passage terms that go with it in labelled (question, gold passage) pairs."""
    inv = {i: t for t, i in index.vocab.items()}
    has = index.weight > 0
    base = has.mean(axis=0)
    offices = {stem(o.lower()) for o in OFFICES + UNKNOWN_OFFICES}
    by_term: dict[str, list[int]] = {}
    for q, g in zip(train.question, train.gold):
        for t in set(tokens(q)) - offices - set(index.vocab):
            by_term.setdefault(t, []).append(g)
    out = {}
    for s, golds in sorted(by_term.items()):
        if len(golds) < min_pairs:
            continue
        share = has[golds].mean(axis=0)
        lift = np.where((share >= min_share) & (base < 0.25), share / np.maximum(base, 1e-9), 0)
        best = [
            inv[i] for i in np.lexsort((-lift, -share))[:top] if lift[i] > 0 and inv[i] not in offices
        ]  # most consistent first, then rarest
        if best:
            out[s] = best
    return out


def rrf(*score_sets: np.ndarray, k: int = 60) -> np.ndarray:
    """Reciprocal rank fusion of several score matrices."""
    return sum(1 / (k + 1 + np.argsort(np.argsort(-s, axis=1, kind="stable"), axis=1)) for s in score_sets)


def fuse(a: np.ndarray, b: np.ndarray, w: float) -> np.ndarray:
    """Weighted sum of two score matrices after scaling each question's scores to [0, 1]."""
    unit = lambda s: (s - s.min(axis=1, keepdims=True)) / np.maximum(
        s.max(axis=1, keepdims=True) - s.min(axis=1, keepdims=True), 1e-12
    )
    return unit(a) + w * unit(b)


def detect_office(q: str) -> str | None:
    low = q.lower()
    return next((o for o in OFFICES if o.lower() in low), None)


def office_filter(scores: np.ndarray, queries: list[str]) -> np.ndarray:
    """Remove passages of other offices when the question names a known office."""
    office = np.array([detect_office(q) or "" for q in queries])
    keep = (office[:, None] == passages.office.to_numpy()[None, :]) | (office[:, None] == "")
    return np.where(keep, scores, -1.0)


EXPAND = learn_expansion(questions[(questions.split == "expansion") & is_ans], bm25)
chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True).fit(DOCS)
S_char = (chars.transform(ALL_Q) @ chars.transform(DOCS).T).toarray()
S_exp = bm25.scores(ALL_Q, EXPAND)
tune = (
    is_ans & (questions.split == "confidence")
).to_numpy()  # the fusion weight is chosen here, never on the questions used to report
WEIGHTS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0]
weight_search = pd.Series(
    {w: recall_at(fuse(S_exp, S_char, w)[tune], GOLD[tune]).mean() for w in WEIGHTS}, name="top-1 on the tuning split"
)
W_CHAR = float(weight_search.idxmax())
S_fused = fuse(S_exp, S_char, W_CHAR)
SYSTEMS = {"BM25": S_bm25, "Character n-grams": S_char, "BM25 + learned expansion": S_exp, "Expansion + character n-grams, equal ranks (RRF)": rrf(S_exp, S_char),
           "Expansion + character n-grams, tuned weight": S_fused, "Tuned fusion + office filter": office_filter(S_fused, ALL_Q)}  # fmt: skip
held_out = (
    is_ans & questions.split.isin(["calibration", "test"]).to_numpy()
)  # never score where expansion or the fusion weight were learned
levels = questions.level.to_numpy()


def ladder_row(S: np.ndarray) -> dict:
    hit = recall_at(S, np.maximum(GOLD, 0))
    return {"all": hit[held_out].mean()} | {f"level {k}": hit[held_out & (levels == k)].mean() for k in (1, 2, 3)} | {
        "top-5": recall_at(S, np.maximum(GOLD, 0), 5)[held_out].mean(), "MRR": reciprocal_rank(S, np.maximum(GOLD, 0))[held_out].mean()}  # fmt: skip


ladder = pd.DataFrame({name: ladder_row(S) for name, S in SYSTEMS.items()}).T


def paired_gain(a: str, b: str, reps: int = 4000, seed: int = 0) -> tuple[float, float, float]:
    """Top-1 gain of system b over system a on held-out questions, with a paired bootstrap interval."""
    d = (recall_at(SYSTEMS[b], np.maximum(GOLD, 0)) - recall_at(SYSTEMS[a], np.maximum(GOLD, 0)))[held_out]
    draws = np.random.default_rng(seed).choice(d, (reps, len(d))).mean(axis=1)
    return float(d.mean()), float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


names = list(SYSTEMS)
gains = pd.DataFrame(
    {f"{names[i]} → {names[j]}": paired_gain(names[i], names[j]) for i, j in ((0, 1), (0, 2), (2, 3), (2, 4), (4, 5))},
    index=["gain in top-1", "low", "high"],
).T
print(f"{held_out.sum()} held-out answerable questions | {len(EXPAND)} question terms expanded")
sample = {
    k: EXPAND[k]
    for k in ("vacation", "wfh", "quit", "mobile", "computer", "customer", "overseas", "retirement", "pw")
    if k in EXPAND
}
print(f"fusion weight on character n-grams chosen on the tuning split: {W_CHAR}")
display(
    weight_search.to_frame().T,
    ladder,
    gains,
    pd.Series({k: ", ".join(v) for k, v in sample.items()}, name="learned expansions").to_frame(),
)

# %% [markdown]
# > **Insight.** On held-out questions:
# >
# > - **Learned expansion is the whole story for vocabulary.** Top-1 goes from 56% to 91%, a gain of 35 points
# >   with an interval of 30 to 41, from 264 labelled questions. What it learns is not a thesaurus. *vacation*
# >   maps to *leave, year*, but *wfh* maps to *arrangement, department, head*: words that identify the passage,
# >   not synonyms of the query. That is enough for retrieval and worth knowing before reading the table.
# > - **Fusing two rankers as equals makes things worse** (-3 points; the interval reaches zero). Character
# >   n-grams help the colloquial questions (+5 points) and damage the paraphrases (-13), because a ranker that
# >   is right 60% of the time gets the same vote as one that is right 91% of the time.
# > - **A tuned weight keeps the gain and drops the damage:** +1.3 points (interval 0.3 to 2.7) with the weight
# >   chosen on separate questions. Small, real, and nearly free.
# > - **The office filter adds nothing to top-1.** The office name is already a rare, exact term. It stays in
# >   the system for a different reason, which section 5 measures.

# %% [markdown]
# ## 4 · How to cut the handbook
#
# **Why.** The unit that is indexed decides what can be retrieved. Three ways of cutting the same text are
# scored end to end: the answer is the sentence of the top chunk that shares most terms with the question, and
# it is correct only if it is the gold sentence for that policy and office.

# %%
SENT = re.compile(r"(?<=[.!?])\s+")
gold_sentence = [SENT.split(passages.text[g])[0] if g >= 0 else "" for g in GOLD]
by_topic = passages.groupby("topic", sort=True).agg(doc=("doc", " ".join), text=("text", " ".join))
sentence_rows = [(s, f"{r.title}, {r.office}: {s}") for r in passages.itertuples() for s in SENT.split(r.text)]
CHUNKINGS = {"One chunk per policy, all offices together": (by_topic.doc.tolist(), by_topic.text.tolist()), "One chunk per policy and office": (DOCS, passages.text.tolist()),
             "One chunk per sentence": ([d for _, d in sentence_rows], [s for s, _ in sentence_rows])}  # fmt: skip


def best_sentence(question: str, chunk_text: str) -> str:
    terms = set(tokens(question)) | {e for t in tokens(question) for e in EXPAND.get(t, [])}
    return max(SENT.split(chunk_text), key=lambda s: len(terms & set(tokens(s))))


rows = {}
for name, (docs, texts) in CHUNKINGS.items():
    index = BM25(docs)
    S = index.scores(ALL_Q, EXPAND)
    top = S.argmax(axis=1)
    contains = np.array([gold_sentence[i] in texts[top[i]] for i in range(len(ALL_Q))])
    exact = np.array([best_sentence(ALL_Q[i], texts[top[i]]) == gold_sentence[i] for i in range(len(ALL_Q))])
    rows[name] = {
        "chunks": len(docs),
        "words per chunk": np.mean([len(t.split()) for t in texts]),
        "top chunk contains the answer": contains[held_out].mean(),
        "answer sentence is right": exact[held_out].mean(),
    }
chunking = pd.DataFrame(rows).T
chunking

# %% [markdown]
# > **Insight.** One chunk per policy and office, and one chunk per policy with all offices together, end in
# > the same place (91% of answers right). Larger chunks are found slightly more often and then lose that
# > advantage when the right sentence has to be picked out of twelve near-identical ones. Single sentences lose
# > five points: the second sentence of a policy means little without the first.

# %% [markdown]
# ## 5 · Knowing when not to answer
#
# **Why.** A quarter of the questions have no answer in the handbook, and the retriever returns a passage for
# every one of them. Whether to answer is a prediction problem of its own: given what the retrieval looked
# like, how likely is the top passage to be right?
#
# The usual rule thresholds the top similarity score. The alternative is a small model over signals that say
# *why* a retrieval might be wrong:
#
# | Signal | What it catches |
# |---|---|
# | top BM25 score relative to the best possible for this question | weak matches |
# | share of question terms found in the top passage, weighted by rarity | off-topic questions |
# | margin between the first and second passage | ambiguous matches |
# | a question term that exists nowhere in the handbook | unknown offices and unknown subjects |
# | a known office is named / no office is named | missing context |
#
# The model is a logistic regression fitted on its own split of questions.

# %%
FINAL = SYSTEMS["Tuned fusion + office filter"]
BM_FINAL = office_filter(S_exp, ALL_Q)  # BM25 scores inside the same filter, for the score-based signals
TOP = FINAL.argmax(axis=1)
correct = (TOP == GOLD).astype(int)  # unanswerable questions have gold -1, so any answer to them is wrong
known_terms = set(bm25.vocab) | set(EXPAND)


def confidence_features(queries: list[str], final: np.ndarray, lexical: np.ndarray) -> np.ndarray:
    """Signals about one retrieval. `final` ranks the passages; `lexical` holds the BM25 scores of the same passages."""
    top = final.argmax(axis=1)
    Q = bm25.query_matrix(queries, EXPAND)
    first, ranked = lexical[np.arange(len(queries)), top], np.sort(final, axis=1)
    unknown = np.array([sum(len(t) > 2 and t not in known_terms for t in tokens(q)) for q in queries], float)
    mass = (Q * bm25.idf).sum(
        axis=1
    ) + unknown * bm25.idf.max()  # a term the handbook never uses counts as a rare term that was not found
    covered = ((Q * (bm25.weight[top] > 0)) * bm25.idf).sum(axis=1) / np.maximum(mass, 1e-9)
    office = np.array([detect_office(q) is not None for q in queries], float)
    return np.column_stack(
        [
            np.maximum(first, 0) / np.maximum(mass, 1e-9),
            covered,
            (ranked[:, -1] - np.maximum(ranked[:, -2], 0)) / np.maximum(ranked[:, -1], 1e-9),
            np.minimum(unknown, 3),
            office,
        ]
    )


FEATURES = [
    "score / rarity mass of the question",
    "rarity-weighted coverage",
    "margin over second",
    "unknown terms",
    "known office named",
]
X_conf = confidence_features(ALL_Q, FINAL, BM_FINAL)
fit_rows = (questions.split == "confidence").to_numpy()
conf_model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(
    X_conf[fit_rows], correct[fit_rows]
)
questions["confidence"] = conf_model.predict_proba(X_conf)[:, 1]
questions["bm25_top"] = S_bm25.max(axis=1)
questions["correct"] = correct
eval_rows = questions.split.isin(["calibration", "test"]).to_numpy()
ev = questions[eval_rows]
separation = pd.DataFrame({"BM25 top score": {"auc": roc_auc_score(ev.correct, ev.bm25_top)} | {k: roc_auc_score(g.correct, g.bm25_top) if g.correct.nunique() > 1 else np.nan for k, g in ev.groupby("kind")},
                           "learned confidence": {"auc": roc_auc_score(ev.correct, ev.confidence)} | {k: roc_auc_score(g.correct, g.confidence) if g.correct.nunique() > 1 else np.nan for k, g in ev.groupby("kind")}}).T[["auc"]]  # fmt: skip


def at_same_coverage(score: pd.Series, coverage: float) -> pd.Series:
    """Answer the `coverage` share of questions with the highest score; report wrong answers by kind of question."""
    answered = score >= score.quantile(1 - coverage)
    return (answered & (ev.correct == 0)).groupby(ev.kind).sum()


COVER = 0.70
wrong_by_kind = pd.DataFrame(
    {
        "questions": ev.groupby("kind").size(),
        "answered wrongly: BM25 threshold": at_same_coverage(ev.bm25_top, COVER),
        "answered wrongly: learned confidence": at_same_coverage(ev.confidence, COVER),
    }
)
wrong_by_kind.loc["total"] = wrong_by_kind.sum()
unfiltered_top = S_fused.argmax(axis=1)
missing = (questions.kind == "missing policy").to_numpy() & eval_rows
filter_effect = pd.Series({"missing-policy questions": int(missing.sum()),
                           "without the filter: top passage is the same policy in another office": float((passages.topic.to_numpy()[unfiltered_top[missing]] == questions.topic.to_numpy()[missing]).mean()),
                           "with the filter: top passage is the same policy": float((passages.topic.to_numpy()[TOP[missing]] == questions.topic.to_numpy()[missing]).mean()),
                           "mean coverage without the filter": float(confidence_features([ALL_Q[i] for i in np.flatnonzero(missing)], S_fused[missing], S_exp[missing])[:, 1].mean()),
                           "mean coverage with the filter": float(X_conf[missing, 1].mean())})  # fmt: skip
coefs = pd.Series(conf_model[-1].coef_[0], index=FEATURES).to_frame("coefficient (standardised)")
print(
    f"answer everything: {ev.correct.mean():.1%} right, {1 - ev.correct.mean():.1%} wrong ({(ev.kind != 'answerable').mean():.1%} of questions have no answer)"
)
display(separation, wrong_by_kind, coefs.T, filter_effect.to_frame("value"))


# %%
def risk_coverage(score: np.ndarray, right: np.ndarray) -> pd.DataFrame:
    order = np.argsort(-score, kind="stable")
    wrong = np.cumsum(1 - right[order])
    n = np.arange(1, len(order) + 1)
    return pd.DataFrame(
        {
            "threshold": score[order],
            "coverage": n / len(order),
            "wrong_among_answered": wrong / n,
            "wrong_per_100_questions": 100 * wrong / len(order),
        }
    )


rc_conf, rc_bm25 = risk_coverage(ev.confidence.to_numpy(), ev.correct.to_numpy()), risk_coverage(
    ev.bm25_top.to_numpy(), ev.correct.to_numpy()
)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.5))
ax1.plot(100 * rc_bm25.coverage, 100 * rc_bm25.wrong_among_answered, color="C1", label="BM25 top score")
ax1.plot(100 * rc_conf.coverage, 100 * rc_conf.wrong_among_answered, color="C0", label="learned confidence")
ax1.set(xlabel="questions answered, %", ylabel="wrong among answered, %", title="Risk against coverage", ylim=(0, 40))
ax1.legend(frameon=False, fontsize=8)
for j, kind in enumerate(["answerable", "missing policy", "unknown office", "off-topic"]):
    ax2.hist(ev.confidence[ev.kind == kind], bins=np.linspace(0, 1, 21), alpha=0.75, color=f"C{j}", label=kind)
ax2.set(xlabel="learned confidence", ylabel="questions", title="Confidence by kind of question", yscale="log")
ax2.legend(frameon=False, fontsize=8)
fig.tight_layout()

# %% [markdown]
# > **Insight.** With no refusal the assistant is wrong on 27% of questions, and four fifths of those are
# > questions that had no answer.
# >
# > The top BM25 score barely separates right from wrong (AUC 0.66). The learned confidence does (0.96). At the
# > same 70% of questions answered, a similarity threshold lets 70 wrong answers through and the confidence
# > model 15. Most of that difference is one kind of question: "missing policy", 37 wrong answers against 1.
# >
# > This is where the office filter pays. Without it, 78% of missing-policy questions retrieve the same policy
# > from a different office: a fluent, well-matched, wrong answer. With it, the best passage in the right
# > office is about something else, coverage of the question's terms falls from 0.64 to 0.33, and the model can
# > see that it should decline.
# >
# > One weakness is created by an earlier success. Off-topic questions are answered wrongly more often with
# > the learned confidence (10 of 24) than with the plain threshold (5). The expansion that maps *bring* to the
# > visitor policy makes "can I bring my dog" look like a question the handbook covers.

# %% [markdown]
# ## 6 · A threshold with a guarantee
#
# **Why.** "Refuse below 0.8" is a setting. "At most 3 questions in 100 get a wrong answer, with 90%
# confidence" is a commitment, and the calibration questions can deliver it without any assumption about the
# model.
#
# For a threshold $\lambda$ the loss on a question is 1 if the assistant answers and is wrong, 0 otherwise.
# Its mean $R(\lambda)$ is the wrong-answer rate over all questions. With $n$ calibration questions and $k$
# losses at $\lambda$, a valid p-value for the null hypothesis $R(\lambda) > \alpha$ is the binomial tail
# $p_\lambda = \Pr\big(\text{Bin}(n, \alpha) \le k\big)$. Thresholds are tested from the strictest downwards and
# the procedure stops at the first that fails; testing in a fixed order keeps the error rate of the whole
# search at $\delta$ with no multiplicity correction. The last threshold that passed is deployed. This is the
# "learn then test" recipe (Angelopoulos et al., 2021), with fixed-sequence testing.
#
# The naive alternative picks the loosest threshold whose *observed* calibration risk is below $\alpha$.

# %%
ALPHA, DELTA = 0.03, 0.10


def guaranteed_threshold(score: np.ndarray, right: np.ndarray, alpha: float = ALPHA, delta: float = DELTA) -> float:
    """Loosest threshold certified by fixed-sequence testing; +inf (never answer) if none passes."""
    order = np.argsort(-score, kind="stable")
    losses = np.cumsum(1 - right[order])
    passed = stats.binom.cdf(losses, len(score), alpha) <= delta
    distinct = np.r_[score[order][1:] != score[order][:-1], True]  # a threshold can only sit between distinct scores
    failed = np.flatnonzero(~passed)
    last = (failed[0] if len(failed) else len(score)) - 1
    usable = np.flatnonzero(distinct[: last + 1])
    return float(score[order][usable[-1]]) if len(usable) else np.inf


def naive_threshold(score: np.ndarray, right: np.ndarray, alpha: float = ALPHA) -> float:
    order = np.argsort(-score, kind="stable")
    ok = np.flatnonzero(
        (np.cumsum(1 - right[order]) / len(score) <= alpha) & np.r_[score[order][1:] != score[order][:-1], True]
    )
    return float(score[order][ok[-1]]) if len(ok) else np.inf


def operating_point(score: np.ndarray, right: np.ndarray, threshold: float) -> dict:
    answered = score >= threshold
    return {
        "threshold": threshold,
        "answered": answered.mean(),
        "wrong_per_100_questions": 100 * (answered & (right == 0)).mean(),
        "wrong_among_answered": (right[answered] == 0).mean() if answered.any() else 0.0,
    }


cal, test = questions[questions.split == "calibration"], questions[questions.split == "test"]
tau, tau_naive = guaranteed_threshold(cal.confidence.to_numpy(), cal.correct.to_numpy()), naive_threshold(
    cal.confidence.to_numpy(), cal.correct.to_numpy()
)
points = pd.DataFrame({"answer everything": operating_point(test.confidence.to_numpy(), test.correct.to_numpy(), -np.inf),
                       "naive threshold": operating_point(test.confidence.to_numpy(), test.correct.to_numpy(), tau_naive),
                       "guaranteed threshold": operating_point(test.confidence.to_numpy(), test.correct.to_numpy(), tau)}).T  # fmt: skip


def split_study(reps: int = 300, seed: int = 0) -> pd.DataFrame:
    """Re-draw the calibration/test split and record the test risk of both ways of choosing the threshold."""
    rng, s, r, rows = np.random.default_rng(seed), ev.confidence.to_numpy(), ev.correct.to_numpy(), []
    for _ in range(reps):
        perm = rng.permutation(len(s))
        c, t = perm[: len(s) // 2], perm[len(s) // 2 :]
        for name, pick in (("naive", naive_threshold), ("guaranteed", guaranteed_threshold)):
            point = operating_point(s[t], r[t], pick(s[c], r[c]))
            rows.append({"method": name, "risk": point["wrong_per_100_questions"] / 100, "answered": point["answered"]})
    return pd.DataFrame(rows)


splits = split_study()
guarantee = (
    splits.groupby("method")
    .agg(
        mean_wrong_per_100=("risk", lambda x: 100 * x.mean()),
        share_of_splits_over_target=("risk", lambda x: (x > ALPHA).mean()),
        mean_answered=("answered", "mean"),
    )
    .loc[["naive", "guaranteed"]]
)
print(
    f"target: at most {100 * ALPHA:.0f} wrong answers per 100 questions, with {1 - DELTA:.0%} confidence | calibration questions: {len(cal)} | test questions: {len(test)}"
)
display(points, guarantee)

# %% [markdown]
# > **Insight.** On the test split the certified threshold answers 62% of questions and gets 1.3 in 100 wrong
# > (2% of the answers it gives). The naive threshold answers 74% and gets 3.8 in 100 wrong: over the target
# > it was tuned to meet.
# >
# > That is not bad luck on one split. Over 300 random calibration/test splits the naive choice exceeds the
# > target 47% of the time, a coin flip. The certified choice exceeds it 8% of the time, inside the 10% it is
# > allowed. The price is coverage: 57% of questions answered on average instead of 68%.

# %% [markdown]
# ## 7 · The decision: what the guardrail is worth
#
# **Why.** Declining has a cost too. Each question the assistant declines becomes an HR ticket at \$6. Each
# correct answer avoids that ticket. Each wrong answer costs \$60: someone acts on a wrong policy and HR
# untangles it later. The value per 100 questions is computed on the test split at every threshold.

# %%
TICKET, WRONG = 6.0, 60.0


def value_per_100(score: np.ndarray, right: np.ndarray, threshold: float) -> float:
    answered = score >= threshold
    return float(100 * (TICKET * (answered & (right == 1)).mean() - WRONG * (answered & (right == 0)).mean()))


grid = np.r_[0.0, np.quantile(ev.confidence, np.linspace(0.02, 0.98, 49)), 1.01]
t_score, t_right = test.confidence.to_numpy(), test.correct.to_numpy()
curve = pd.DataFrame(
    [operating_point(t_score, t_right, g) | {"value_per_100": value_per_100(t_score, t_right, g)} for g in grid]
)
decision = pd.DataFrame({"answer everything": {"value_per_100": value_per_100(t_score, t_right, -np.inf)} | operating_point(t_score, t_right, -np.inf),
                         "BM25 only, answer everything": {"value_per_100": 100 * (TICKET * (S_bm25.argmax(axis=1) == GOLD)[(questions.split == "test").to_numpy()].mean() - WRONG * (S_bm25.argmax(axis=1) != GOLD)[(questions.split == "test").to_numpy()].mean()),
                                                          "threshold": -np.inf, "answered": 1.0, "wrong_per_100_questions": 100 * (S_bm25.argmax(axis=1) != GOLD)[(questions.split == "test").to_numpy()].mean(),
                                                          "wrong_among_answered": (S_bm25.argmax(axis=1) != GOLD)[(questions.split == "test").to_numpy()].mean()},
                         "guaranteed threshold": {"value_per_100": value_per_100(t_score, t_right, tau)} | operating_point(t_score, t_right, tau),
                         "never answer": {"value_per_100": 0.0, "threshold": np.inf, "answered": 0.0, "wrong_per_100_questions": 0.0, "wrong_among_answered": 0.0}}).T  # fmt: skip
breakeven_wrong_cost = (
    TICKET
    * decision.answered["answer everything"]
    * (1 - decision.wrong_among_answered["answer everything"])
    / max(decision.wrong_per_100_questions["answer everything"] / 100, 1e-9)
)
print(f"answering everything breaks even only if a wrong answer costs less than ${breakeven_wrong_cost:.0f}")
decision[["answered", "wrong_per_100_questions", "wrong_among_answered", "value_per_100"]]

# %% [markdown]
# > **Decision.**
# >
# > 1. **Do not launch an assistant that always answers.** At \$60 per wrong answer and \$6 per HR ticket it
# >    loses \$1,099 per 100 questions. It would break even only if a wrong answer cost less than \$17.
# > 2. **Launch with the certified threshold.** It answers 62% of questions, hands 38% to HR, and is worth
# >    \$286 per 100 questions, with a statement about the error rate that holds on new questions.
# > 3. **Spend on labelled questions before spending on models.** 264 question-passage pairs moved top-1 from
# >    56% to 91%. Nothing else tried here moved it by more than 1.3 points.
# > 4. **Keep the metadata filter, and log every declined question.** The filter turns the most dangerous
# >    failure into a detectable one. The log of declined questions is the list of policies employees look for
# >    and cannot find, which is what HR needs to improve the handbook.

# %% [markdown]
# ## 8 · Tests


# %%
def test_bm25_matches_an_independent_implementation():
    docs = ["the cat sat on the mat", "dogs and cats living together", "a mat for the dog", "nothing relevant here"]
    index, q = BM25(docs), "cat mat"
    toks = [tokens(d) for d in docs]
    avg, expected = np.mean([len(t) for t in toks]), []
    for t in toks:
        s = 0.0
        for term in set(tokens(q)):
            n = sum(term in d for d in toks)
            f = t.count(term)
            s += np.log(1 + (len(docs) - n + 0.5) / (n + 0.5)) * f * 2.5 / (f + 1.5 * (1 - 0.75 + 0.75 * len(t) / avg))
        expected.append(s)
    assert (
        np.allclose(index.scores([q])[0], expected)
        and index.scores([q])[0].argmax() == 0
        and index.scores(["zebra"])[0].sum() == 0
    )


def test_fuse_weights_and_scale():
    a, b = np.array([[3.0, 2.0, 1.0]]), np.array([[0.0, 0.0, 9.0]])
    assert fuse(a, b, 0.0)[0].argmax() == 0 and fuse(a, b, 5.0)[0].argmax() == 2 and fuse(a, b, 0.3).max() <= 1.3
    assert W_CHAR in WEIGHTS and not (tune & held_out).any()


def test_bm25_properties():
    assert (bm25.idf > 0).all() and bm25.idf[bm25.vocab["lisbon"]] < bm25.idf[bm25.vocab["mileage"]]
    once, twice = BM25(["leave days", "leave leave days", "other words here"]).scores(["leave"])[0][:2]
    assert once < twice < 2 * once  # repeats help, with diminishing returns


def test_stemmer_and_tokeniser():
    assert [stem(w) for w in ("policies", "working", "claimed", "days", "pass", "gas")] == [
        "policy",
        "work",
        "claim",
        "day",
        "pass",
        "gas",
    ]
    assert tokens("How much is the $65 per-day limit?") == ["$65", "day", "limit"]


def test_recall_and_reciprocal_rank():
    S = np.array([[0.1, 0.9, 0.5], [0.8, 0.1, 0.3]])
    assert recall_at(S, np.array([1, 2])).tolist() == [1.0, 0.0] and recall_at(S, np.array([1, 2]), 2).tolist() == [
        1.0,
        1.0,
    ]
    assert reciprocal_rank(S, np.array([2, 2])).tolist() == [0.5, 0.5]


def test_rrf_prefers_agreement():
    a, b = np.array([[3.0, 2.0, 1.0]]), np.array([[1.0, 3.0, 2.0]])
    assert rrf(a, b)[0].argmax() == 1 and np.allclose(rrf(a, a), 2 * rrf(a))


def test_office_filter_only_removes_other_offices():
    S = np.ones((2, len(passages)))
    out = office_filter(S, ["hotel limit in Leeds?", "hotel limit?"])
    assert (
        set(passages.office[out[0] > 0]) == {"Leeds"} and (out[1] == 1).all() and detect_office("im in lisbon") == "Lisbon"
    )


def test_no_fact_is_shared_between_splits():
    facts = questions[questions.topic >= 0].assign(fact=lambda d: d.topic.astype(str) + d.office + d.kind)
    assert facts.groupby("fact").split.nunique().max() == 1
    assert not held_out[questions.split.isin(["expansion", "confidence"]).to_numpy()].any()


def test_expansion_is_learned_only_from_its_split_and_never_adds_offices():
    offices = {o.lower() for o in OFFICES}
    assert (
        not offices & set(EXPAND)
        and not any(offices & set(v) for v in EXPAND.values())
        and all(len(v) <= 3 for v in EXPAND.values())
    )
    again = learn_expansion(questions[(questions.split == "expansion") & is_ans], bm25)
    assert again == EXPAND


def test_gold_passages_contain_their_value():
    for q in answerable.sample(60, random_state=0).itertuples():
        p = passages.loc[q.gold]
        assert p.office == q.office and p.topic == q.topic and p.value in p.text


def test_guaranteed_threshold_controls_risk_in_simulation():
    """Scores uniform, P(right) = score: the certified threshold must keep the true risk under alpha in at least 1 - delta of trials."""
    rng = np.random.default_rng(1)
    true_risk = lambda lam: (
        (1 - lam) ** 2 / 2 if np.isfinite(lam) else 0.0
    )  # P(answered and wrong) = integral of (1 - s) from lam to 1
    violations = np.mean(
        [
            true_risk(guaranteed_threshold(s, (rng.random(400) < s).astype(int), 0.05, 0.1)) > 0.05
            for s in rng.random((300, 400))
        ]
    )
    assert violations <= 0.1


def test_thresholds_are_ordered_and_operating_point_adds_up():
    assert tau >= tau_naive
    p = operating_point(np.array([0.9, 0.8, 0.2]), np.array([1, 0, 1]), 0.5)
    assert (
        p["answered"] == pytest.approx(2 / 3)
        and p["wrong_per_100_questions"] == pytest.approx(100 / 3)
        and p["wrong_among_answered"] == 0.5
    )


def test_value_formula():
    assert value_per_100(np.array([1.0, 1.0, 0.0, 0.0]), np.array([1, 0, 1, 0]), 0.5) == pytest.approx(
        100 * (6 * 0.25 - 60 * 0.25)
    )


def test_retrieval_ladder_claims():
    top1 = ladder["all"]
    assert ladder["level 1"]["BM25"] == 1.0 and ladder["level 2"]["BM25"] < 0.4 and ladder["level 3"]["BM25"] < 0.55
    assert top1["BM25 + learned expansion"] - top1["BM25"] > 0.25 and gains.low["BM25 → BM25 + learned expansion"] > 0.2
    assert (
        gains["gain in top-1"].iloc[2] < 0
        and gains["gain in top-1"].iloc[3] >= 0
        and abs(gains["gain in top-1"].iloc[4]) < 0.02
    )
    assert (
        ladder["level 2"]["Expansion + character n-grams, equal ranks (RRF)"]
        < ladder["level 2"]["BM25 + learned expansion"] - 0.05
    )


def test_chunking_claims():
    right = chunking["answer sentence is right"]
    assert right.iloc[2] < right.iloc[:2].min() - 0.02 and abs(right.iloc[0] - right.iloc[1]) < 0.03


def test_confidence_claims():
    assert separation.auc["learned confidence"] > 0.9 and separation.auc["BM25 top score"] < 0.8
    assert (
        wrong_by_kind.loc["total", "answered wrongly: learned confidence"]
        < 0.5 * wrong_by_kind.loc["total", "answered wrongly: BM25 threshold"]
    )
    assert (
        wrong_by_kind.loc["missing policy", "answered wrongly: learned confidence"]
        <= 5
        < wrong_by_kind.loc["missing policy", "answered wrongly: BM25 threshold"]
    )
    assert (
        filter_effect.iloc[1] > 0.6 and filter_effect.iloc[2] == 0 and filter_effect.iloc[4] < filter_effect.iloc[3] - 0.15
    )


def test_guarantee_claims():
    over = guarantee.share_of_splits_over_target
    assert (
        over["guaranteed"] <= DELTA + 0.03
        and over["naive"] > 0.25
        and guarantee.mean_answered["guaranteed"] < guarantee.mean_answered["naive"]
    )
    assert (
        points.wrong_per_100_questions["guaranteed threshold"] <= 100 * ALPHA
        and 0.4 < points.answered["guaranteed threshold"] < 0.8
    )


def test_decision_claims():
    v = decision.value_per_100
    assert (
        v["guaranteed threshold"] > 0 > v["answer everything"] > v["BM25 only, answer everything"]
        and 5 < breakeven_wrong_cost < 40
    )


exit_code = ipytest.run("-q", "-rA", "--no-header", "-p", "no:cacheprovider", "--color=no")
assert exit_code == 0, "tests failed"

# %% [markdown]
# ## 9 · Limitations
#
# - **No generator.** The answer is the retrieved sentence. A language model writing the reply adds its own
#   failure, unsupported statements, which needs its own measurement (answer faithfulness against the retrieved
#   passage). Everything here is upstream of that and bounds it: a generator cannot be right about a passage
#   that was not retrieved, and should not be asked about a question that should have been declined.
# - **Templated language.** Questions come from three templates per policy plus random typos. Real questions
#   vary more, which would make the expansion table sparser and the gains smaller. The method of measuring
#   does not change: label a sample, split by fact, score by phrasing.
# - **No pretrained embeddings.** A dense retriever would close part of the vocabulary gap without labels. It
#   was left out so that the notebook runs offline and every number can be reproduced. It would enter the
#   comparison as one more row of the table in section 3, and the fusion result is a warning about how.
# - **The guarantee assumes tomorrow's questions look like the calibration questions.** A reorganisation, a new
#   office or a policy change breaks that. The calibration set has to be refreshed and the threshold re-certified;
#   the share of declined questions is the first thing to monitor.
# - **Marginal, not conditional.** "3 wrong per 100 questions" holds on average over questions, not for each
#   kind. Off-topic questions are served worse than the average, as section 5 shows.
# - **Costs are assumptions.** The break-even cost of a wrong answer is reported so the decision can be re-read.


# %% tags=["export"]
def records(frame: pd.DataFrame, key: str) -> list[dict]:
    return [
        {key: str(k)} | {c: (None if isinstance(v, float) and not np.isfinite(v) else float(v)) for c, v in row.items()}
        for k, row in frame.iterrows()
    ]


# The in-browser demo runs a system small enough to ship as JavaScript: BM25 + learned expansion + office filter,
# with its own confidence model over the same signals and its own certified threshold. It asks for the office when none is named.
named = np.array([detect_office(q) is not None for q in ALL_Q])
X_demo = confidence_features(ALL_Q, BM_FINAL, BM_FINAL)
demo_right = (BM_FINAL.argmax(axis=1) == GOLD).astype(int)
demo_model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(
    X_demo[fit_rows & named], demo_right[fit_rows & named]
)
demo_conf = np.where(named, demo_model.predict_proba(X_demo)[:, 1], 0.0)
is_cal, is_test = (questions.split == "calibration").to_numpy(), (questions.split == "test").to_numpy()
demo_tau = guaranteed_threshold(demo_conf[is_cal], demo_right[is_cal])
demo_point = operating_point(demo_conf[is_test], demo_right[is_test], demo_tau)
raw_right = (S_bm25.argmax(axis=1) == GOLD).astype(int)
raw_point = operating_point(
    S_bm25.max(axis=1)[is_test], raw_right[is_test], guaranteed_threshold(S_bm25.max(axis=1)[is_cal], raw_right[is_cal])
)
gap = questions[(questions.kind == "missing policy") & (questions.level == 2)].question.iloc[0]
CANDIDATES = ["How much vacation do I get per year in Lisbon?", "wfh allowance toronto??", "If I quit my job in Leeds, how long do I have to stay?", "pw rules singapore", "max room rate i can book, sydney",
              "How much vacation do I get per year in Madrid?", gap, "Can I bring my dog to the Leeds office?", "What is the dress code in Austin?", "How much is the hotel limit?"]  # fmt: skip
cand_scores = office_filter(bm25.scores(CANDIDATES, EXPAND), CANDIDATES)
cand_conf = demo_model.predict_proba(confidence_features(CANDIDATES, cand_scores, cand_scores))[:, 1]
demo_examples = [{"q": q, "office": detect_office(q), "confidence": float(c), "answers": bool(detect_office(q) and c >= demo_tau), "source": passages.src[int(sc.argmax())]}
                 for q, c, sc in zip(CANDIDATES, cand_conf, cand_scores)]  # fmt: skip
print(pd.DataFrame(demo_examples).to_string())
results = {
    "passages": len(passages),
    "policies": len(TOPICS),
    "offices": OFFICES,
    "missing_pairs": len(TOPICS) * len(OFFICES) - len(passages),
    "questions": len(questions),
    "kinds": questions.kind.value_counts().to_dict(),
    "unanswerable_share": float((questions.kind != "answerable").mean()),
    "held_out": int(held_out.sum()),
    "expansion_pairs": int(((questions.split == "expansion") & is_ans).sum()),
    "by_level": records(by_level, "level"),
    "ladder": records(ladder, "system"),
    "gains": records(gains, "step"),
    "weight_search": {str(k): float(v) for k, v in weight_search.items()},
    "w_char": W_CHAR,
    "expansions": sample,
    "n_expanded": len(EXPAND),
    "chunking": records(chunking, "chunking"),
    "answer_everything_right": float(ev.correct.mean()),
    "separation": records(separation, "score"),
    "wrong_by_kind": records(wrong_by_kind, "kind"),
    "cover": COVER,
    "coefs": {k: float(v) for k, v in coefs.iloc[:, 0].items()},
    "filter_effect": {k: float(v) for k, v in filter_effect.items()},
    "alpha": ALPHA,
    "delta": DELTA,
    "tau": tau,
    "tau_naive": tau_naive,
    "points": records(points, "rule"),
    "guarantee": records(guarantee, "method"),
    "n_cal": len(cal),
    "n_test": len(test),
    "decision": records(decision, "rule"),
    "breakeven_wrong_cost": float(breakeven_wrong_cost),
    "ticket": TICKET,
    "wrong": WRONG,
    "curve": {c: [None if not np.isfinite(v) else float(v) for v in curve[c]] for c in curve.columns},
    "demo": {
        "docs": [{"src": r.src, "text": r.doc, "ent": r.office} for r in passages.itertuples()],
        "stop": STOP,
        "syn": EXPAND,
        "point": demo_point,
        "conf": {
            "coef": demo_model[-1].coef_[0].tolist(),
            "intercept": float(demo_model[-1].intercept_[0]),
            "mean": demo_model[0].mean_.tolist(),
            "scale": demo_model[0].scale_.tolist(),
            "tau": demo_tau,
        },
    },
    "raw_point": raw_point,
    "demo_examples": demo_examples,
}
Path("_out").mkdir(exist_ok=True)
Path("_out/ai05_rag.results.json").write_text(json.dumps(results))
print(
    f"in-browser system: certified threshold {demo_tau:.2f}, answers {demo_point['answered']:.0%} of test questions with {demo_point['wrong_per_100_questions']:.1f} wrong per 100"
)
print(f"for comparison, a certified threshold on the raw BM25 score answers {raw_point['answered']:.0%} of test questions")
print(
    f"Python {platform.python_version()} | numpy {version('numpy')} | pandas {version('pandas')} | scikit-learn {version('scikit-learn')} | scipy {version('scipy')} | ran in {time.time() - T0:.0f} s"
)
