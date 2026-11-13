"""FastAPI service that scores a job posting for fraud risk."""

from __future__ import annotations

import os
import pickle
from pathlib import Path

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

MODEL_PATH = Path(os.getenv("MODEL_PATH", Path(__file__).with_name("model.bin")))
with MODEL_PATH.open("rb") as f:
    artifact = pickle.load(f)

pipeline = artifact["pipeline"]
THRESHOLD: float = artifact["threshold"]

app = FastAPI(title="Fake job posting detector")


class JobPosting(BaseModel):
    title: str | None = Field(None, examples=["Data Entry Clerk - Work From Home"])
    location: str | None = Field(None, examples=["US, TX, Houston"])
    department: str | None = None
    salary_range: str | None = Field(None, examples=["40000-60000"])
    company_profile: str | None = None
    description: str | None = Field(
        None, examples=["Earn $5000 weekly from home! No experience needed. Contact us at #PHONE_1#."]
    )
    requirements: str | None = None
    benefits: str | None = None
    telecommuting: int = Field(0, ge=0, le=1)
    has_company_logo: int = Field(0, ge=0, le=1)
    has_questions: int = Field(0, ge=0, le=1)
    employment_type: str | None = Field(None, examples=["Full-time"])
    required_experience: str | None = None
    required_education: str | None = None
    industry: str | None = None
    function: str | None = None


class Prediction(BaseModel):
    fraud_probability: float
    is_fraudulent: bool
    threshold: float


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": artifact["model_name"], "threshold": THRESHOLD}


@app.post("/predict", response_model=Prediction)
def predict(posting: JobPosting) -> Prediction:
    df = pd.DataFrame([posting.model_dump()])
    probability = float(pipeline.predict_proba(df)[0, 1])
    return Prediction(
        fraud_probability=round(probability, 4),
        is_fraudulent=probability >= THRESHOLD,
        threshold=THRESHOLD,
    )
