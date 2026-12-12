# ML-12 · A year in production: keeping the churn model of ML-01 reliable and worth its cost

The project rebuilds the model of ML-01 from ML-01's own code, takes it through a release (three file formats, a
registry of versions, a feature store, a scoring service with a data contract, eleven pre-deployment tests, a release
pipeline) and then lives a simulated year with it: gradual data drift, a broken data feed in May, and a competitor who
changes what makes customers leave in August. It ends with the service levels, the money and the governance.

## What runs, what is shown and not run, what is simulated

- **Runs** (every number on the page comes from this): the model and its retraining; `src/registry.py` (tracking and
  registry on plain files); `src/store.py` (feature store on DuckDB); `src/serving.py` (the service, on Starlette and
  pydantic, answering real HTTP requests on the local machine); `src/fastpath.py` (the same model compiled to plain
  arithmetic); `src/onnx_writer.py` (an ONNX file written by hand and read by onnxruntime); `tests/` (pre-deployment
  tests, run by pytest); `src/ci.py` (a local runner that executes the Python steps of the workflow file).
- **Shown, not run** (not installed where the page is built; the project installs and downloads nothing):
  `deploy/tracking_mlflow.py` (MLflow), `deploy/feature_repo.py` (Feast), `deploy/app_fastapi.py` (FastAPI),
  `deploy/Dockerfile` (the image was not built), `deploy/ci.yml` (GitHub Actions; GitHub did not run it).
  Expect to debug these files before relying on them.
- **Simulated**: the production year (`data_gen/simulate.py`, built on ML-01's simulator), its incidents, the service
  log and the price list of the machines. Timings (latency, pipeline seconds) are measured on the machine that builds
  the page and change a little from run to run.

## Layout

```
p12_mlops/
  data_gen/simulate.py   twelve months of customers with drift, the May fault, the competitor; the service log; the price list
  src/pipeline.py        train, score card, release gate; also the command line the workflow calls
  src/registry.py        runs, versions, stages, history, fingerprints
  src/store.py           feature store: point-in-time join (offline), latest-value lookup (online)
  src/serving.py         the data contract and the scoring service
  src/fastpath.py        the fitted pipeline as plain arithmetic for one customer
  src/onnx_writer.py     a logistic model as an ONNX file, written byte by byte
  src/ci.py              runs the Python steps of deploy/ci.yml locally
  tests/                 the eleven pre-deployment tests
  deploy/                the five files that are shown and not run
  topics.py              the 45 topics and what each means here
```

Shared helper added with this project: `mlkit/drift.py` (PSI, CSI, Kolmogorov-Smirnov and chi-square drift tests
with effect sizes). The project imports `p01_retention` (simulator, features, policy) and does not change it.

## Run it

```
pip install -r requirements.txt
jupytext --to ipynb ../../notebooks/ml12_mlops.py
jupyter nbconvert --to notebook --execute ../../notebooks/ml12_mlops.ipynb
```

About one minute on two processor cores. The last cells run 16 tests; if one fails, the run stops there.
