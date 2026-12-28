"""V2 API: orchestrates two isolated native model workers."""
import os
from functools import lru_cache
import math
import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from predictmaint.v2_catalog import Catalog
from predictmaint.v2_history import History, classify

app=FastAPI(title="PredictMaint AI V2",version="2.0.0")
WORKERS={"ml":os.getenv("PM_ML_URL","http://127.0.0.1:8011"),
         "dl":os.getenv("PM_DL_URL","http://127.0.0.1:8012")}
@lru_cache(maxsize=1)
def catalog():
    try:
        return Catalog({"ml":os.getenv("PM_ML_DIR","artifacts/ml"),"dl":os.getenv("PM_DL_DIR","artifacts/dl")})
    except (OSError, ValueError, KeyError) as exc:
        raise HTTPException(503,str(exc)) from exc
@lru_cache(maxsize=1)
def history():
    return History(os.getenv("PM_HISTORY_DB","predictmaint_history.db"))

class Input(BaseModel):
    rows:list[dict[str,float]]=Field(min_length=1,max_length=50000)
    model:str|None=None
    timeline:bool=False
    warning:float=Field(default=50,ge=0,le=10000)
    critical:float=Field(default=20,ge=0,le=10000)

class Explain(Input):
    model:str="random_forest"
    engine_id:int=Field(gt=0)

class SnapshotRow(BaseModel):
    engine_id:int=Field(gt=0)
    cycle:int=Field(gt=0)
    rul:float=Field(ge=0,allow_inf_nan=False)
    anomaly:bool
    anomaly_score:float=Field(allow_inf_nan=False)

class Snapshot(BaseModel):
    model:str
    source:str=Field(min_length=1,max_length=150)
    warning:float=Field(ge=0,le=10000)
    critical:float=Field(ge=0,le=10000)
    rows:list[SnapshotRow]=Field(min_length=1,max_length=5000)

def thresholds(warning,critical):
    if not(math.isfinite(warning) and math.isfinite(critical)) or critical>=warning:
        raise HTTPException(422,"Critical threshold must be lower than warning.")

def proxy(model,route,payload):
    group=catalog().lookup.get(model)
    if group is None:
        raise HTTPException(422,f"Unknown model: {model}")
    try:
        response=httpx.post(WORKERS[group]+route,json=payload,timeout=180,trust_env=False)
    except httpx.RequestError as exc:
        raise HTTPException(503,f"{group.upper()} worker unavailable. Restart the V2 launcher.") from exc
    if not response.is_success:
        try: detail=response.json().get("detail",response.text)
        except ValueError: detail=response.text
        raise HTTPException(response.status_code,detail)
    return response.json()

@app.get("/health")
def health():
    return {"status":"ok","families":list(catalog().groups)}
@app.get("/models")
def models():
    return catalog().summary()
@app.get("/sample")
def sample():
    return catalog().sample().to_dict("records")
@app.get("/benchmark")
def benchmark():
    return catalog().predictions().to_dict("records")
@app.get("/history")
def learning_history():
    return catalog().history()
@app.post("/predict")
def predict(body:Input):
    thresholds(body.warning,body.critical)
    name=body.model or catalog().summary()["best_model"]
    data=proxy(name,"/predict",{"rows":body.rows,"model":name,"timeline":body.timeline})
    for row in data["predictions"]:
        row["status"]=classify(row["rul"],body.warning,body.critical)
    return data
@app.post("/explain")
def explain(body:Explain):
    if body.model not in ("random_forest","xgboost"):
        raise HTTPException(422,"Tree SHAP only supports Random Forest and XGBoost.")
    return proxy(body.model,"/explain",{"rows":body.rows,"model":body.model,"engine_id":body.engine_id})
@app.post("/snapshots",status_code=201)
def save(body:Snapshot):
    thresholds(body.warning,body.critical)
    if body.model not in catalog().lookup:
        raise HTTPException(422,"Unknown model")
    if len({r.engine_id for r in body.rows}) != len(body.rows):
        raise HTTPException(422,"Snapshots need one final observation per engine.")
    rows=[{**r.model_dump(),"status":classify(r.rul,body.warning,body.critical)} for r in body.rows]
    ident=history().save(catalog().summary()["config"]["subset"],body.model,body.source,body.warning,body.critical,rows)
    return {"id":ident}
@app.get("/snapshots")
def snapshots():
    return history().list()
@app.get("/snapshots/{ident}")
def get_snapshot(ident:int):
    result=history().get(ident)
    if result is None: raise HTTPException(404,"Snapshot not found.")
    return result
