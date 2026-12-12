"""API de pontuação de fraude.

Uso: uvicorn api.main:app --reload   (depois abra http://localhost:8000/docs)
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.fraud.data import CATEGORIES
from src.fraud.model import explain_one, load, predict_proba

DEFAULT_MODEL = Path(__file__).resolve().parents[1] / "models" / "fraud_model.joblib"

app = FastAPI(title="Detector de Fraude", version="1.0.0",
              description="Pontua transações e explica os principais motivos (SHAP). Projeto de portfólio com dados sintéticos.")


class Transaction(BaseModel):
    amount: float = Field(gt=0, description="Valor da compra (R$)")
    avg_amount_30d: float = Field(gt=0, description="Ticket médio do cliente nos últimos 30 dias (R$)")
    hour: int = Field(ge=0, le=23)
    day_of_week: int = Field(ge=0, le=6)
    merchant_category: Literal[tuple(CATEGORIES)]  # type: ignore[valid-type]
    is_international: int = Field(ge=0, le=1)
    card_present: int = Field(ge=0, le=1)
    distance_from_home_km: float = Field(ge=0)
    tx_last_24h: int = Field(ge=0)
    account_age_days: int = Field(ge=0)
    new_device: int = Field(ge=0, le=1)


class Reason(BaseModel):
    factor: str
    impact: float


class Prediction(BaseModel):
    fraud_probability: float
    decision: Literal["aprovar", "revisar"]
    threshold: float
    reasons: list[Reason]


@lru_cache(maxsize=1)
def get_bundle():
    path = Path(os.getenv("FRAUD_MODEL_PATH", DEFAULT_MODEL))
    if not path.exists():
        raise HTTPException(503, "Modelo não encontrado. Rode: python -m src.fraud.train")
    return load(str(path))


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=Prediction)
def predict(tx: Transaction):
    bundle = get_bundle()
    row = pd.DataFrame([tx.model_dump()])
    prob = float(predict_proba(bundle, row)[0])
    threshold = float(bundle["threshold"])
    flagged = prob >= threshold
    return Prediction(
        fraud_probability=round(prob, 4),
        decision="revisar" if flagged else "aprovar",
        threshold=round(threshold, 3),
        reasons=explain_one(bundle, row) if flagged else [],
    )
