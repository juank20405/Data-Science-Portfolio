"""The scoring service written with FastAPI. SHOWN, NOT RUN: FastAPI is not installed where this page is built.

It is the same service as `src/serving.py` (which runs, on Starlette and pydantic, the two libraries FastAPI is
made of): the same contract, the same three routes, the same answers. FastAPI adds the automatic documentation
page (/docs) and turns a contract violation into a 422 answer by itself.
"""
import os

from fastapi import FastAPI

from p12_mlops.src import fastpath
from p12_mlops.src.registry import Registry
from p12_mlops.src.serving import Customer

registry = Registry(os.environ["MODEL_REGISTRY"])
VERSION = registry.version_in("Production")
scorer = fastpath.compile_pipeline(registry.load(VERSION))        # loaded once, when the service starts

app = FastAPI(title="Churn score", version=str(VERSION))


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_version": VERSION}


@app.post("/score")
def score(customer: Customer) -> dict:                             # a request that breaks the contract never gets here
    return {"customer_id": customer.customer_id, "churn_probability": round(scorer.score(customer.model_dump()), 6), "model_version": VERSION}


@app.post("/score/batch")
def score_batch(customers: list[Customer]) -> list[dict]:
    return [score(customer) for customer in customers]
