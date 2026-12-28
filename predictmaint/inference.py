import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from .data import validate, make_features, last_indices, sequences

class Predictor:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.manifest = json.loads((self.directory/"manifest.json").read_text())
        self.config = self.manifest["config"]
        self.pre = joblib.load(self.directory/"preprocessor.joblib")
        self.anomaly = joblib.load(self.directory/"anomaly.joblib")
        self.models = {}
    def prepare(self, frame):
        df = validate(frame)
        f = make_features(df, self.config["rolling_window"])
        x = self.pre["scaler"].transform(f[self.pre["features"]]).astype(np.float32)
        return df, x
    def load(self, name):
        if name not in self.models:
            entry = next((e for e in self.manifest["models"] if e["model"] == name), None)
            if entry is None:
                raise ValueError(f"Unknown model: {name}")
            file = self.directory / entry["file"]
            if entry["family"] == "ML":
                self.models[name] = ("ML", joblib.load(file))
            else:
                import torch
                from .deep import Regressor
                ckpt = torch.load(file, map_location="cpu", weights_only=True)
                model = Regressor(ckpt["kind"], ckpt["n_features"], ckpt["window"])
                model.load_state_dict(ckpt["state"])
                self.models[name] = ("DL", (model, ckpt["scale"]))
        return self.models[name]
    def predict(self, frame, name=None, timeline=False):
        name = name or self.manifest["best_model"]
        df, x = self.prepare(frame)
        idx = np.arange(len(df)) if timeline else last_indices(df)
        kind, model = self.load(name)
        if kind == "ML":
            pred = model.predict(x[idx])
        else:
            from .deep import predict
            model, scale = model
            pred = predict(model, sequences(x, df, self.config["window"], idx))*scale
        rul = np.maximum(0, pred)
        anomalies = self.anomaly.predict(x[idx]) == -1
        status = np.where(rul <= self.config["critical_rul"], "Critical",
                         np.where(rul <= self.config["warning_rul"], "Watch", "Normal"))
        return df.iloc[idx][["engine_id","cycle"]].assign(rul=rul.round(2), status=status,
                        anomaly=anomalies, anomaly_score=(-self.anomaly.decision_function(x[idx])).round(5))
    def explain(self, frame, name, engine):
        if name not in ("random_forest","xgboost"):
            raise ValueError("Tree SHAP supports random_forest and xgboost only")
        import shap
        df, x = self.prepare(frame)
        idx = last_indices(df)
        selected = idx[df.iloc[idx].engine_id.to_numpy() == engine]
        if len(selected) != 1:
            raise ValueError("Engine not present")
        _, model = self.load(name)
        explanation = shap.TreeExplainer(model)(x[selected])
        values = np.asarray(explanation.values).reshape(-1)
        features = self.pre["features"]
        order = np.argsort(np.abs(values))[::-1]
        return {"model":name, "engine_id":engine, "base_value":float(np.asarray(explanation.base_values).reshape(-1)[0]),
                "raw_prediction":float(model.predict(x[selected])[0]),
                "features":[{"feature":features[i], "shap":float(values[i])} for i in order[:15]]}
