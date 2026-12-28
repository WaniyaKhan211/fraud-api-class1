"""Fraud scoring API.   Run:  uvicorn app.main:app --reload"""
import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from src.config import ROOT, load_config
from src.predict import load_model, predict_many, predict_one


class Transaction(BaseModel):
    # unknown fields, "NaN" and "Infinity" are all rejected with status 422
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    Time: float = Field(ge=0, description="Seconds since the first transaction")
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    Amount: float = Field(ge=0, description="Transaction amount")


class Prediction(BaseModel):
    request_id: str
    fraud_probability: float
    label: str
    threshold: float


(ROOT / "logs").mkdir(exist_ok=True)
logger = logging.getLogger("fraud_api")
logger.setLevel(logging.INFO)
handler = logging.FileHandler(ROOT / "logs" / "predictions.log")
handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
logger.addHandler(handler)

state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # runs once when the server starts, not on every request
    cfg = load_config()
    bundle = load_model(cfg["model_path"])
    if set(bundle["metadata"]["features"]) != set(Transaction.model_fields):
        raise RuntimeError("API input schema does not match the model's feature list")
    state.update(bundle=bundle, threshold=cfg["threshold"])
    logger.info("model loaded, threshold=%s", cfg["threshold"])
    yield
    state.clear()


app = FastAPI(title="Fraud Scoring API", version="1.0.0", lifespan=lifespan)


@app.middleware("http")
async def add_timing(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Process-Time-ms"] = f"{(time.perf_counter() - start) * 1000:.1f}"
    return response


@app.get("/health")
def health():
    meta = state["bundle"]["metadata"]
    return {"status": "ok", "model": meta["model"], "trained_at": meta["trained_at"],
            "threshold": state["threshold"]}


@app.post("/predict", response_model=Prediction)
def predict(tx: Transaction):
    request_id = uuid.uuid4().hex[:8]
    record = tx.model_dump()
    try:
        proba, label = predict_one(state["bundle"], record, state["threshold"])
    except Exception:
        logger.exception("request=%s prediction failed", request_id)
        raise HTTPException(status_code=500, detail=f"Prediction failed (request {request_id})")
    # classroom logging; real payment data needs masking and access control
    logger.info("request=%s input=%s probability=%.6f label=%s", request_id, record, proba, label)
    return Prediction(request_id=request_id, fraud_probability=proba, label=label,
                      threshold=state["threshold"])


@app.post("/predict_batch", response_model=list[Prediction])
def predict_batch(txs: Annotated[list[Transaction], Field(min_length=1, max_length=100)]):
    batch_id = uuid.uuid4().hex[:8]
    records = [tx.model_dump() for tx in txs]
    try:
        results = predict_many(state["bundle"], records, state["threshold"])
    except Exception:
        logger.exception("batch=%s prediction failed", batch_id)
        raise HTTPException(status_code=500, detail=f"Batch prediction failed (batch {batch_id})")
    logger.info("batch=%s count=%d", batch_id, len(records))
    return [
        Prediction(
            request_id=f"{batch_id}-{i}",
            fraud_probability=proba,
            label=label,
            threshold=state["threshold"],
        )
        for i, (proba, label) in enumerate(results)
    ]
