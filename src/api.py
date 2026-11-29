"""masnaa serving layer: predict, health, metrics, drift and canary controls.

Run: uvicorn src.api:app --port 8000
"""
from __future__ import annotations

import json
import os
import time

from fastapi import FastAPI
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel

from . import canary as canary_mod, drift as drift_mod, model as model_mod

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
app = FastAPI(title="masnaa", version="1.0.0",
              description="Model deployment with canary releases, automatic rollback and drift monitoring")
_router = None


class PredictRequest(BaseModel):
    text: str
    label: int | None = None


def get_router():
    global _router
    if _router is None:
        _router = canary_mod.CanaryRouter(
            model_mod.load("stable.joblib"), model_mod.load("canary.joblib"),
            weight=0.10, min_samples=50)
    return _router


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "versions": {"stable": "1.0.0", "canary": "1.1.0"},
            "canary_weight": get_router().weight}


@app.post("/predict")
def predict(req: PredictRequest) -> dict:
    t0 = time.perf_counter()
    score, version = get_router().predict(req.text, label=req.label)
    return {"score": round(score, 4), "label": int(score >= 0.5), "version": version,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 3)}


@app.get("/metrics")
def metrics() -> dict:
    return get_router().snapshot()


@app.get("/metrics/prometheus", response_class=PlainTextResponse)
def prometheus() -> str:
    snap = get_router().snapshot()
    lines = ["masnaa_canary_weight %s" % snap["canary_weight"]]
    for name, s in snap["versions"].items():
        lines.append('masnaa_requests{version="%s"} %s' % (name, s["requests"]))
        lines.append('masnaa_error_rate{version="%s"} %s' % (name, s["error_rate"]))
    return "\n".join(lines) + "\n"


@app.post("/canary/promote")
def promote() -> dict:
    r = get_router()
    r.promote()
    return {"canary_weight": r.weight, "event": r.events[-1]}


@app.post("/canary/rollback")
def rollback(reason: str = "manual rollback") -> dict:
    r = get_router()
    r.rollback(reason)
    return {"canary_weight": r.weight, "event": r.events[-1] if r.events else None}


@app.post("/drift")
def drift(scores: list[float]) -> dict:
    ref = json.load(open(os.path.join(HERE, "models", "reference_scores.json")))
    p = drift_mod.psi(ref, scores)
    k = drift_mod.ks(ref, scores)
    return {"psi": round(p, 4), "ks": round(k, 4), "verdict": drift_mod.verdict(p, k)}
