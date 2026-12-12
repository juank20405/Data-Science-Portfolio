"""The scoring service: one customer in, one probability out, over HTTP.

The service has three parts. A *contract* (`Customer`, a pydantic model) says what a valid request looks like:
which fields, which types, which ranges, which categories. A request that breaks it is answered with status 422
and never reaches the model. A *scorer* turns a valid customer into a probability. An *application* exposes
`/health`, `/score` and `/score/batch`.

FastAPI is not installed here. It is a thin layer over Starlette (routing) and pydantic (the contract), and both are
installed, so the application below is written with those two and runs for real; `deploy/app_fastapi.py` shows the
same service written with FastAPI, which is the file a team would release.
"""
from __future__ import annotations

import socket
import threading
import time
from typing import Literal, Optional

import uvicorn
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route

MAX_HOURS = 720.0     # a 30-day month has 720 hours: nobody watches more


class Customer(BaseModel):
    """The data contract of one scoring request: the 24 columns the model uses, with their plausible ranges."""

    model_config = ConfigDict(extra="forbid")       # an unknown field is an error, not something to ignore silently
    customer_id: int
    tenure_months: int = Field(ge=1, le=600)
    monthly_charge: float = Field(gt=0, le=500)
    price_increase_pct: float = Field(ge=0, le=100)
    discount_pct: float = Field(ge=0, le=100)
    hours_watched_30d: float = Field(ge=0, le=MAX_HOURS)
    hours_change_pct: Optional[float] = Field(default=None, ge=-5, le=5)
    days_since_last_login: int = Field(ge=0, le=3650)
    support_tickets_90d: int = Field(ge=0, le=200)
    payment_failures_6m: int = Field(ge=0, le=60)
    satisfaction_score: Optional[float] = Field(default=None, ge=1, le=10)
    n_profiles: int = Field(ge=1, le=10)
    age: int = Field(ge=18, le=110)
    household_income_k: Optional[float] = Field(default=None, ge=0, le=10_000)
    app_version_minor: int = Field(ge=0, le=99)
    has_kids_profile: Literal[0, 1]
    autopay: Literal[0, 1]
    plan: Literal["Basic", "Standard", "Premium"]
    email_engagement: Literal["Low", "Medium", "High"]
    contract: Literal["Monthly", "Annual"]
    payment_method: Literal["Card", "Direct debit", "Wallet", "Prepaid"]
    acquisition_channel: Literal["Organic", "Referral", "Partner bundle", "Paid social", "TV promo"]
    device_main: Literal["TV", "Mobile", "Web", "Console"]
    signup_weekday: Literal["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    city: str = Field(min_length=1, max_length=40)


def validate(payload: dict) -> tuple[Customer | None, list[str]]:
    """Check one request against the contract: (the customer, []) or (None, the reasons it was refused)."""
    try:
        return Customer(**payload), []
    except ValidationError as error:
        return None, [f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in error.errors()]


def create_app(score, version: str) -> Starlette:
    """`score` maps a dictionary of the 24 columns to a probability. Returns the web application."""
    counts = {"served": 0, "refused": 0}

    async def health(request):
        return JSONResponse({"status": "ok", "model_version": version, **counts})

    def answer(payload: dict) -> tuple[dict, int]:
        customer, problems = validate(payload)
        if customer is None:
            counts["refused"] += 1
            return {"detail": problems}, 422
        counts["served"] += 1
        return {"customer_id": customer.customer_id, "churn_probability": round(score(customer.model_dump()), 6), "model_version": version}, 200

    async def score_one(request):
        body, status = answer(await request.json())
        return JSONResponse(body, status_code=status)

    async def score_batch(request):
        answers = [answer(item) for item in await request.json()]
        return JSONResponse([body for body, _ in answers], status_code=200 if all(s == 200 for _, s in answers) else 207)

    return Starlette(routes=[Route("/health", health), Route("/score", score_one, methods=["POST"]), Route("/score/batch", score_batch, methods=["POST"])])


class Running:
    """Run the application on this machine, on a free local address, for the duration of a `with` block."""

    def __init__(self, app: Starlette):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            self.number = probe.getsockname()[1]
        self.server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=self.number, log_level="error", access_log=False))
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.url = f"http://127.0.0.1:{self.number}"

    def __enter__(self) -> "Running":
        self.thread.start()
        deadline = time.time() + 15
        while not self.server.started and time.time() < deadline:
            time.sleep(0.02)
        if not self.server.started:
            raise RuntimeError("the service did not start")
        return self

    def __exit__(self, *exc) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=10)
