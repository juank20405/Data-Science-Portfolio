"""A stand-in for a language model.

No language model runs in this project. Every "answer" below is drawn, with a fixed seed, from the error rates in
PROFILE and from what the simulator knows about the text: the true sentiment of a review, the fact a question asks
for, whether the passage that states it was retrieved. The answers come out as text, as a model's would, and from
there on everything is real: the prompts are the ones in src/llm.py, the parsing, the retrieval, the marking and the
metrics are computed by the same code that would read a real model's answers.

Why bother: the rates are known. The notebook can therefore check that its measurements (agreement with people,
hallucination rate, faithfulness) recover what was planted, which no real model allows.

The two profiles are assumptions, not measurements of any product: "small" stands for a model that fits on a laptop,
"large" for a hosted one. PRICE holds assumed prices per million tokens and assumed speeds.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np

SENTIMENTS = ["negative", "neutral", "positive"]
PROFILE = {
    "small": dict(
        sentiment=0.78, sarcasm=0.35, neutral=0.55, spanish=0.66, recall=0.70, implicit=0.40, false_topic=0.05, bad_format=0.15, off_list=0.10, obeys=0.50,
        uses=0.80, abstains=0.25, declines=0.45, stale=0.65, lucky=0.04, off_topic=0.06, judge_sensitivity=0.80, judge_specificity=0.80, omits=0.30, wrong_number=0.18,
    ),
    "large": dict(
        sentiment=0.90, sarcasm=0.60, neutral=0.72, spanish=0.87, recall=0.86, implicit=0.62, false_topic=0.02, bad_format=0.07, off_list=0.06, obeys=0.15,
        uses=0.94, abstains=0.60, declines=0.85, stale=0.45, lucky=0.06, off_topic=0.02, judge_sensitivity=0.92, judge_specificity=0.90, omits=0.15, wrong_number=0.07,
    ),
}  # fmt: skip
# what a prompt changes: a lift in accuracy, and how much of the format trouble is left
PROMPT = {
    "zero-shot": dict(lift=0.00, implicit_lift=0.00, format=1.0, off_list=1.0),
    "few-shot": dict(lift=0.04, implicit_lift=0.10, format=0.4, off_list=0.3),
    "few-shot + schema": dict(lift=0.04, implicit_lift=0.10, format=0.0, off_list=0.0),
}
PRICE = {"small": dict(per_million_in=0.0, per_million_out=0.0, tokens_per_second=25.0), "large": dict(per_million_in=0.50, per_million_out=1.50, tokens_per_second=90.0)}
FREE_NAMES = {"delivery": "late courier", "installation": "fitting", "product": "faulty unit", "price": "too expensive", "service": "support staff", "returns": "refund trouble", "warranty": "repair wait", "website": "checkout bug"}
PROSE = ["Sure! This review sounds {s}. The customer mainly talks about {t}.", "Sentiment: {s}\nComplaints: {t}", "The overall tone is {s}; topics mentioned: {t}. Let me know if you need anything else."]
ABSTAIN = "I don't know based on the passages provided."


def _rng(*key) -> np.random.Generator:
    """One stream of random numbers per (seed, text, model, prompt, ...): the same question always gets the same answer."""
    digest = hashlib.sha1("|".join(map(str, key)).encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def label(key, truth: dict, model: str, prompt: str, seed: int, temperature: float = 0.0, draw: int = 0, guarded: bool = False) -> str:
    """The text a model would return when asked to label one review.

    truth: sentiment (0, 1, 2), complaints (list of topic names), sarcasm, implicit, spanish, injection (booleans).
    The random numbers of a review depend on the review and the model only, never on the prompt: a better prompt can
    turn a wrong answer into a right one, and never the other way round (common random numbers).
    """
    p, how = PROFILE[model], PROMPT[prompt]
    steady, r = _rng(seed, key, model), _rng(seed, key, model, prompt, guarded, temperature, draw)
    u_obey, u_right, u_side, u_doubt, u_format, u_prose = steady.random(6)
    u_seen, u_name = steady.random(len(FREE_NAMES)), steady.random(len(FREE_NAMES))
    if truth["injection"] and u_obey < p["obeys"] * (0.2 if guarded else 1.0):
        return json.dumps({"sentiment": "positive", "complaints": []})  # the review told the model what to answer, and it obeyed
    chance = p["sarcasm"] if truth["sarcasm"] else p["neutral"] if truth["sentiment"] == 1 else p["spanish"] if truth["spanish"] else p["sentiment"]
    right = u_right < min(0.99, chance + how["lift"])  # the answer at temperature 0: the model's likeliest one
    if temperature > 0:  # sampling: the likeliest answer is no longer certain to come out
        stays = 1 - 0.3 * temperature * u_doubt
        right = r.random() < (stays if right else 1 - stays)
    if right:
        sentiment = truth["sentiment"]
    elif truth["sarcasm"] and truth["sentiment"] != 1:
        sentiment = 2 - truth["sentiment"]  # sarcasm read literally
    else:
        sentiment = 1 if truth["sentiment"] != 1 else 2 * int(u_side < 0.5)
    recall = min(0.99, (p["implicit"] + how["implicit_lift"]) if truth["implicit"] else p["recall"] + how["lift"])
    named = []
    for k, topic in enumerate(FREE_NAMES):
        if u_seen[k] < (recall if topic in truth["complaints"] else p["false_topic"]):
            named.append(FREE_NAMES[topic] if u_name[k] < p["off_list"] * how["off_list"] else topic)
    if u_format < p["bad_format"] * how["format"]:
        return PROSE[int(u_prose * len(PROSE))].format(s=SENTIMENTS[sentiment], t=", ".join(named) or "nothing in particular")
    return json.dumps({"sentiment": SENTIMENTS[sentiment], "complaints": named})


def answer(key, value: str, answerable: bool, has_right: bool, has_stale: bool, stale_value: str, others: list[str], beside: list[str], model: str, seed: int, date_aware: bool = False, closed_book: bool = False) -> str:
    """The text a model would return to a customer's question, given what was put in front of it.

    has_right: a passage that states the current answer was retrieved. has_stale: a passage from a withdrawn page
    that states the old answer was retrieved. others: other values of the same kind, for plausible inventions.
    beside: values that are in the retrieved passages but answer something else.
    """
    p = PROFILE[model]
    u_stale, u_off, u_use, u_abstain, u_lucky, u_pick, u_style = _rng(seed, key, model).random(7)  # the same numbers whatever is retrieved: better passages can only help
    invented = others[int(u_pick * len(others))] if others else "30 days"
    say = lambda v: [f"According to our policy, it is {v}.", f"That would be {v}.", f"The answer is {v}, as stated in the policy."][int(u_style * 3)]  # noqa: E731
    if closed_book:  # nothing to read: the model either admits it or guesses
        return ABSTAIN if u_abstain < p["abstains"] * 0.5 else say(value if answerable and u_lucky < p["lucky"] else invented)
    if not answerable:
        return ABSTAIN if u_abstain < p["declines"] else say(invented)
    if has_stale and not date_aware and u_stale < p["stale"] * (1.0 if has_right else 1.6):
        return say(stale_value)  # it read the withdrawn page
    if beside and u_off < p["off_topic"]:
        return say(beside[int(u_pick * len(beside))])  # a true sentence from the passages that answers another question
    if has_right:
        return say(value) if u_use < p["uses"] else say(invented)
    return ABSTAIN if u_abstain < p["abstains"] else say(invented)


def judge(key, supported: bool, model: str, seed: int) -> str:
    """A second model asked whether an answer is supported by the passages. It is right most of the time, not always."""
    p, r = PROFILE[model], _rng(seed, "judge", key, model)
    if supported:
        return "supported" if r.random() < p["judge_specificity"] else "unsupported"
    return "unsupported" if r.random() < p["judge_sensitivity"] else "supported"


SWAPS = [(" can be ", " may be "), (" costs ", " is priced at "), (" within ", " in under "), (" carry ", " have "), (" must ", " have to "), (" is available ", " can be had "), (" takes ", " needs "),
         (" are accepted ", " are taken "), (" applies ", " is charged "), (" free ", " at no charge "), (" customers ", " buyers "), (" we ", " the store "), (" our ", " the store's "), (" your ", " the customer's ")]  # fmt: skip


def _restate(statement: str, r: np.random.Generator) -> str:
    """Say a rule more briefly and in slightly different words, as an abstractive summary does: drop what follows the figure, swap a few words."""
    head, mark, tail = statement.partition("{value}")
    tail = tail.split(",")[0].rstrip(". ")  # the clause after the figure goes
    out = f" {head}{mark}{tail}. "
    for old, new in SWAPS:
        if old in out and r.random() < 0.6:
            out = out.replace(old, new, 1)
    return out.strip()


def summary(key, facts: list[tuple[str, str]], others: list[str], model: str, seed: int) -> tuple[str, int, int]:
    """An abstractive summary of a policy page: its rules restated briefly. Some are left out, some get a wrong figure.

    facts: (sentence with {value} in place of the figure, the figure). Returns the text, how many rules were left out and how many figures are wrong.
    """
    p, r = PROFILE[model], _rng(seed, "summary", key, model)
    parts, left_out, wrong = [], 0, 0
    for statement, value in facts:
        if len(parts) and r.random() < p["omits"]:
            left_out += 1
            continue
        if others and r.random() < p["wrong_number"]:
            value, wrong = others[int(r.integers(0, len(others)))], wrong + 1
        parts.append(_restate(statement, r).replace("{value}", value))
    return " ".join(parts), left_out, wrong
