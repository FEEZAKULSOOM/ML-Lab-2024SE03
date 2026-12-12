import json
from pathlib import Path
from typing import Literal
import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
FRONTEND_DIR = BASE_DIR / "frontend"

model = joblib.load(ARTIFACTS_DIR / "model_joblib.joblib")
logic_meta = json.loads((ARTIFACTS_DIR / "model_logic.json").read_text(encoding="utf-8"))

FEATURE_COLUMNS: list[str] = logic_meta["feature_columns"]
REF_YEAR: int = int(logic_meta["ref_year"])

app = FastAPI(title="PakMotor Estimate · Used Car Price API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

CarModelName = Literal[
    "Alto",
    "Mehran VXR",
    "Cultus VXR",
    "City IVTEC",
    "Civic",
    "Corolla GLI",
]


class PredictRequest(BaseModel):
    model_name: CarModelName
    year: int = Field(..., ge=2005, le=2018)
    kms_driven: float = Field(..., ge=1000, le=300000)
    fuel: Literal["Petrol", "CNG"]


@app.get("/")
def serve_index():
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/styles.css")
def serve_css():
    return FileResponse(FRONTEND_DIR / "styles.css", media_type="text/css")


@app.get("/app.js")
def serve_js():
    return FileResponse(FRONTEND_DIR / "app.js", media_type="application/javascript")


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "model_serializer": "joblib",
        "loaded_from": "artifacts/model_joblib.joblib",
    }


@app.post("/api/predict")
def predict(payload: PredictRequest) -> dict:
    age = max(0, REF_YEAR - payload.year)
    km_k = payload.kms_driven / 1000.0
    cng = 1 if payload.fuel == "CNG" else 0

    raw_row = pd.DataFrame(
        [
            {
                "Age": age,
                "KM_k": km_k,
                "CNG": cng,
                "Model": payload.model_name,
            }
        ]
    )

    encoded = pd.get_dummies(raw_row, columns=["Model"], dtype=int)
    aligned = encoded.reindex(columns=FEATURE_COLUMNS, fill_value=0)

    raw_pred = float(model.predict(aligned)[0])
    pred_lakh = round(max(0.0, raw_pred), 2)

    return {
        "input": {
            "model_name": payload.model_name,
            "year": payload.year,
            "kms_driven": payload.kms_driven,
            "fuel": payload.fuel,
        },
        "predicted_price_lakh": pred_lakh,
        "estimated_pkr": int(round(pred_lakh * 100000)),
    }