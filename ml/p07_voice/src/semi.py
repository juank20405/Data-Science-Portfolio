"""Self-training: let a model label the texts it is surest about, and learn again from its own answers."""

from __future__ import annotations

import numpy as np


def self_train(make_vec, make_model, texts, y, weight, pool_texts, tau: float = 0.9, rounds: int = 2):
    """Returns (vectoriser, model, history, confidence of the first model on the pool, its guesses).

    Each round: the current model reads the unlabelled pool, the texts on which its top probability is at least `tau`
    are added with the label it gave them (a pseudo-label), and vectoriser and model are fitted again on both sets.
    """
    texts, y, weight, pool_texts = np.asarray(texts, dtype=object), np.asarray(y), np.asarray(weight, dtype=float), np.asarray(pool_texts, dtype=object)
    vec = make_vec()
    model = make_model().fit(vec.fit_transform(texts), y, sample_weight=weight)
    history, first_conf, first_guess = [], None, None
    for r in range(rounds):
        proba = model.predict_proba(vec.transform(pool_texts))
        guess, sure = model.classes_[proba.argmax(1)], proba.max(1) >= tau
        if first_conf is None:
            first_conf, first_guess = proba.max(1), guess
        vec = make_vec()
        X = vec.fit_transform(np.concatenate([texts, pool_texts[sure]]))
        model = make_model().fit(X, np.concatenate([y, guess[sure]]), sample_weight=np.concatenate([weight, np.ones(int(sure.sum()))]))
        history.append({"round": r + 1, "added": int(sure.sum()), "sure": sure, "guess": guess})
    return vec, model, history, first_conf, first_guess
