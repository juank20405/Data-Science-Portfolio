"""The same tracking and registry steps written for MLflow. SHOWN, NOT RUN: MLflow is not installed where this page is built.

`src/registry.py` does these steps on plain files and is what the notebook runs.
"""
import mlflow
from mlflow import MlflowClient

from p12_mlops.src import pipeline

mlflow.set_tracking_uri("http://mlflow.internal:5000")
mlflow.set_experiment("churn-model")

raw, i_train, i_val, _ = pipeline.ml01_split()
with mlflow.start_run(run_name="logistic, ML-01 training customers") as run:
    model = pipeline.make_model().fit(raw.iloc[i_train][pipeline.FEATURES], raw["churned"].to_numpy()[i_train])
    mlflow.log_params({"model": "logistic", "rows": len(i_train), "features": len(pipeline.FEATURES), "seed": 20261209})
    mlflow.log_metrics(pipeline.scorecard(raw["churned"].to_numpy()[i_val], model.predict_proba(raw.iloc[i_val][pipeline.FEATURES])[:, 1]))
    mlflow.sklearn.log_model(model, name="model", registered_model_name="churn")       # a new version of the registered model

client = MlflowClient()
version = client.get_latest_versions("churn")[0].version
client.set_registered_model_alias("churn", "challenger", version)                      # staging
client.set_registered_model_alias("churn", "champion", version)                        # production, after approval
champion = mlflow.pyfunc.load_model("models:/churn@champion")                          # what the service loads
