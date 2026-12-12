"""Pre-deployment tests: what a candidate model must pass before it may be registered. Run by the workflow with pytest.

They test behaviour, not code: the answers the model gives, their stability, and what it does with bad input.
"""
import os

import joblib
import numpy as np
import pytest

from mlkit import calibration
from p01_retention.data_gen import simulate as p1
from p12_mlops.src import fastpath, onnx_writer, pipeline, serving
from p12_mlops.src.registry import Registry


@pytest.fixture(scope="module")
def kit():
    store = Registry(os.environ["REGISTRY"])
    run = store.runs().index[-1]
    model = joblib.load(store.root / "runs" / run / "model.joblib")
    raw, i_train, i_val, _ = pipeline.ml01_split()
    val = raw.iloc[i_val].reset_index(drop=True)
    return {"model": model, "raw": raw, "train": i_train, "val": val, "y": val["churned"].to_numpy(), "p": model.predict_proba(val[pipeline.FEATURES])[:, 1]}


def test_the_leaked_column_is_not_an_input(kit):
    assert p1.LEAK not in pipeline.FEATURES and len(pipeline.FEATURES) == 24


def test_good_enough_and_better_than_the_rule(kit):
    card = pipeline.scorecard(kit["y"], kit["p"])
    rule = ((kit["val"]["contract"] == "Monthly") & (kit["val"]["tenure_months"] < 12)).to_numpy()
    assert card["ROC AUC"] >= pipeline.FLOOR_AUC and card["leavers in top 10%"] > kit["y"][rule].mean()


def test_probabilities_can_be_read_as_probabilities(kit):
    assert calibration.ece(kit["y"], kit["p"]) <= pipeline.CEILING_ECE and abs(kit["p"].mean() - kit["y"].mean()) < 0.01


def test_training_again_gives_the_same_model(kit):
    again = pipeline.make_model().fit(kit["raw"].iloc[kit["train"]][pipeline.FEATURES], kit["raw"]["churned"].to_numpy()[kit["train"]])
    assert np.abs(again.predict_proba(kit["val"][pipeline.FEATURES])[:, 1] - kit["p"]).max() < 1e-12


def test_a_price_increase_never_lowers_the_risk(kit):
    some = kit["val"][kit["val"]["price_increase_pct"] == 0].head(500)
    raised = some.assign(price_increase_pct=10, monthly_charge=some["monthly_charge"] * 1.10)
    assert (kit["model"].predict_proba(raised[pipeline.FEATURES])[:, 1] >= kit["model"].predict_proba(some[pipeline.FEATURES])[:, 1]).all()


def test_columns_that_mean_nothing_move_nothing(kit):
    some = kit["val"].head(500)
    shuffled = some.assign(app_version_minor=(some["app_version_minor"] + 5) % 10, signup_weekday="Mon")
    assert np.abs(kit["model"].predict_proba(shuffled[pipeline.FEATURES])[:, 1] - kit["model"].predict_proba(some[pipeline.FEATURES])[:, 1]).mean() < 0.01


def test_gaps_in_the_input_do_not_break_it(kit):
    holes = kit["val"].head(200).assign(satisfaction_score=np.nan, household_income_k=np.nan, hours_change_pct=np.nan)
    p = kit["model"].predict_proba(holes[pipeline.FEATURES])[:, 1]
    assert np.isfinite(p).all() and ((p > 0) & (p < 1)).all()


def test_the_contract_refuses_nonsense(kit):
    asked = kit["val"][["customer_id"] + pipeline.FEATURES].head(1)
    row = asked.astype(object).where(asked.notna(), None).to_dict("records")[0]
    assert serving.validate(row)[0] is not None
    for broken in ({"hours_watched_30d": 5000}, {"plan": "Gold"}, {"age": 7}, {"surprise": 1}):
        assert serving.validate({**row, **broken})[0] is None


def test_every_way_of_saving_it_gives_the_same_answer(kit, tmp_path):
    import onnxruntime as ort
    import pickle

    some = kit["val"].head(1000)
    joblib.dump(kit["model"], tmp_path / "m.joblib")
    by_pickle = pickle.loads(pickle.dumps(kit["model"])).predict_proba(some[pipeline.FEATURES])[:, 1]
    by_joblib = joblib.load(tmp_path / "m.joblib").predict_proba(some[pipeline.FEATURES])[:, 1]
    matrix = kit["model"].named_steps["prepare"].transform(some[pipeline.FEATURES]).astype("float32")
    lr = kit["model"].named_steps["model"]
    by_onnx = ort.InferenceSession(onnx_writer.logistic_to_onnx(lr.coef_[0], lr.intercept_[0]), providers=["CPUExecutionProvider"]).run(None, {"x": matrix})[0][:, 0]
    assert np.array_equal(by_pickle, kit["p"][:1000]) and np.array_equal(by_joblib, kit["p"][:1000]) and np.abs(by_onnx - kit["p"][:1000]).max() < 1e-5


def test_the_fast_scorer_is_the_same_model(kit):
    some = kit["val"].head(1000)
    rows = some[pipeline.FEATURES].astype(object).where(some[pipeline.FEATURES].notna(), None).to_dict("records")
    fast = fastpath.compile_pipeline(kit["model"])
    assert np.abs(np.array([fast.score(r) for r in rows]) - kit["p"][:1000]).max() < 1e-9


def test_no_age_group_is_left_far_behind(kit):
    k = int(pipeline.CONTACT_SHARE * len(kit["y"]))
    called = np.zeros(len(kit["y"]), bool)
    called[np.argsort(-kit["p"], kind="stable")[:k]] = True
    band = np.digitize(kit["val"]["age"], [30, 60])
    reach = [called[(band == b) & (kit["y"] == 1)].mean() for b in range(3)]
    assert max(reach) - min(reach) < 0.20
