
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"

MODEL_PATH = ARTIFACTS / "model.joblib"
SCHEMA_PATH = ARTIFACTS / "schema.json"
REF_STATS_PATH = ARTIFACTS / "reference_stats.json"

app = FastAPI(title="NYC Airbnb Nightly Price Inference", version="1.0.0")


def _load_json(p: Path) -> Dict[str, Any]:
    return json.loads(p.read_text(encoding="utf-8"))


schema = _load_json(SCHEMA_PATH)
features: List[str] = schema["features"]

model = joblib.load(MODEL_PATH)
ref_stats = _load_json(REF_STATS_PATH)


class PredictRequest(BaseModel):
    # Flexible payload: user can send any subset; missing fields are imputed by the pipeline.
    record: Dict[str, Any] = Field(..., description="Single Airbnb listing feature dict")


class PredictResponse(BaseModel):
    predicted_price: float
    currency: str = "USD"
    model_version: str = "local"


class DriftRequest(BaseModel):
    records: List[Dict[str, Any]] = Field(..., description="Batch of inference records to compare with training reference")


class DriftFeature(BaseModel):
    feature: str
    type: str
    drift_score: float
    details: Dict[str, Any]


class DriftResponse(BaseModel):
    n_records: int
    top_drift: List[DriftFeature]


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    try:
        df = pd.DataFrame([req.record], columns=features)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid record format: {e}")

    # Ensure all expected columns exist
    for c in features:
        if c not in df.columns:
            df[c] = np.nan
    df = df[features]

    yhat = float(model.predict(df)[0])
    # Clamp to non-negative
    yhat = max(0.0, yhat)
    return PredictResponse(predicted_price=yhat)


def _psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    expected = expected[~np.isnan(expected)]
    actual = actual[~np.isnan(actual)]
    if expected.size == 0 or actual.size == 0:
        return float("nan")

    qs = np.linspace(0, 1, bins + 1)
    breakpoints = np.unique(np.quantile(expected, qs))
    if breakpoints.size < 3:
        mn, mx = float(np.min(expected)), float(np.max(expected))
        breakpoints = np.linspace(mn, mx + 1e-9, bins + 1)

    exp_counts = np.histogram(expected, bins=breakpoints)[0].astype(float)
    act_counts = np.histogram(actual, bins=breakpoints)[0].astype(float)

    exp_perc = np.clip(exp_counts / exp_counts.sum(), 1e-6, None)
    act_perc = np.clip(act_counts / act_counts.sum(), 1e-6, None)
    return float(np.sum((act_perc - exp_perc) * np.log(act_perc / exp_perc)))


@app.post("/drift", response_model=DriftResponse)
def drift(req: DriftRequest) -> DriftResponse:
    if not req.records:
        raise HTTPException(status_code=400, detail="records must be a non-empty list")

    df = pd.DataFrame(req.records)
    # Ensure all columns exist
    for c in features:
        if c not in df.columns:
            df[c] = np.nan
    df = df[features]

    rows: List[DriftFeature] = []
    for feat in features:
        meta = ref_stats.get(feat)
        if not meta:
            continue
        if meta["type"] == "numeric":
            # Approximate expected distribution using quantile breakpoints stored in reference
            expected_q = meta["quantiles"]
            # reconstruct a pseudo-sample using quantiles (rough but portable)
            exp = np.array([
                expected_q["0.01"], expected_q["0.05"], expected_q["0.5"], expected_q["0.95"], expected_q["0.99"]
            ], dtype=float)
            act = pd.to_numeric(df[feat], errors="coerce").to_numpy(dtype=float)
            score = _psi(exp, act, bins=10)
            rows.append(DriftFeature(
                feature=feat,
                type="numeric",
                drift_score=0.0 if np.isnan(score) else float(score),
                details={"psi": score, "ref_mean": meta["mean"], "ref_std": meta["std"]}
            ))
        else:
            # Categorical: compare top frequencies overlap
            top = meta["top_freqs"]
            ser = df[feat].fillna("<<MISSING>>").astype(str)
            freq = ser.value_counts(normalize=True).to_dict()
            overlap = 0.0
            for k, v in top.items():
                overlap += min(v, freq.get(k, 0.0))
            score = float(1.0 - overlap)  # simple "distance" proxy
            rows.append(DriftFeature(
                feature=feat,
                type="categorical",
                drift_score=score,
                details={"overlap": overlap, "ref_top": list(top.items())[:10]}
            ))

    rows_sorted = sorted(rows, key=lambda r: r.drift_score, reverse=True)[:10]
    return DriftResponse(n_records=len(req.records), top_drift=rows_sorted)
