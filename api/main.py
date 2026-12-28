import os
from functools import lru_cache
from pathlib import Path
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from predictmaint.inference import Predictor

app = FastAPI(title="PredictMaint AI", version="1.0.0", description="Research prototype for retrospective engine degradation analysis.")
ARTIFACTS = Path(os.getenv("PREDICTMAINT_ARTIFACTS", "artifacts"))

class Input(BaseModel):
    rows: list[dict[str, float]] = Field(min_length=1, max_length=50000)
    model: str | None = None
    timeline: bool = False

class ExplainInput(Input):
    engine_id: int
    model: str = "random_forest"

@lru_cache(maxsize=1)
def predictor():
    try:
        return Predictor(ARTIFACTS)
    except FileNotFoundError:
        raise HTTPException(503, "Models not trained. See README.")

@app.get("/health")
def health():
    return {"status":"ok", "trained":(ARTIFACTS/"manifest.json").exists()}

@app.get("/models")
def models():
    return predictor().manifest

@app.get("/sample")
def sample():
    predictor()
    return pd.read_csv(ARTIFACTS/"sample.csv").to_dict("records")

@app.get("/benchmark")
def benchmark():
    predictor()
    return pd.read_csv(ARTIFACTS/"test_predictions.csv").to_dict("records")

@app.get("/history")
def history():
    import json
    predictor()
    return json.loads((ARTIFACTS/"history.json").read_text())

@app.post("/predict")
def predict(body: Input):
    try:
        p = predictor()
        return {"model":body.model or p.manifest["best_model"],
                "predictions": p.predict(pd.DataFrame(body.rows), body.model, body.timeline).to_dict("records")}
    except ValueError as e:
        raise HTTPException(422, str(e)) from e

@app.post("/explain")
def explain(body: ExplainInput):
    try:
        return predictor().explain(pd.DataFrame(body.rows), body.model, body.engine_id)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    except ImportError as e:
        raise HTTPException(503, "SHAP dependencies unavailable") from e
