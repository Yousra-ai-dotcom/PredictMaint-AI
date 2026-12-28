import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, IsolationForest
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from .data import load_dataset, split_engines, make_features, sequences, validation_endpoints, last_indices
from .metrics import evaluate

ML = ("linear", "random_forest", "xgboost")
DL = ("lstm", "gru", "cnn", "transformer")

def estimator(name, seed, quick, params=None):
    params = params or {}
    if name == "linear":
        return LinearRegression()
    if name == "random_forest":
        return RandomForestRegressor(**{**dict(n_estimators=30 if quick else 150, min_samples_leaf=3, random_state=seed, n_jobs=-1), **params})
    if name == "xgboost":
        from xgboost import XGBRegressor
        return XGBRegressor(**{**dict(n_estimators=40 if quick else 250, max_depth=5, learning_rate=.05,
                            objective="reg:squarederror", random_state=seed, n_jobs=4), **params})
    raise ValueError(name)

def train(args):
    config = json.loads(Path(args.config).read_text())
    config["subset"] = args.subset or config["subset"]
    if args.epochs is not None:
        config["epochs"] = args.epochs
    if args.quick:
        config["epochs"] = min(2, config["epochs"])
    if config["epochs"] < 1 or config["window"] < 1 or config["rolling_window"] < 1:
        raise ValueError("Epochs and windows must be positive")
    names = args.models.split(",") if args.models else list(ML + DL)
    if not names or len(set(names)) != len(names) or set(names) - set(ML+DL):
        raise ValueError("Unknown or duplicate model names")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    # Never present a partially overwritten artifact as a successful run.
    if (out / "manifest.json").exists():
        raise ValueError("Output already contains a trained run. Choose a new --out directory or back up the old one.")
    train_df, test = load_dataset(args.data, config["subset"])
    tr, va = split_engines(train_df, config["validation_fraction"], config["seed"])
    vi, ti = validation_endpoints(va, config["seed"]), last_indices(test)
    features = [make_features(d, config["rolling_window"]) for d in (tr, va, test)]
    # Remove constant features based on training engines only.
    cols = features[0].columns[features[0].std() > 1e-10].tolist()
    scaler = StandardScaler().fit(features[0][cols])
    x, vx, tx = [scaler.transform(f[cols]).astype(np.float32) for f in features]
    y, vy, ty = tr.rul.to_numpy(), va.rul.to_numpy()[vi], test.rul.to_numpy()[ti]
    joblib.dump({"scaler": scaler, "features": cols}, out / "preprocessor.joblib")
    healthy = y >= config["healthy_rul"]
    if healthy.sum() < 10:
        healthy = tr.cycle <= tr.groupby("engine_id").cycle.transform("max") * .25
    anomaly = IsolationForest(n_estimators=100, contamination=.05, random_state=config["seed"], n_jobs=-1).fit(x[healthy])
    joblib.dump(anomaly, out / "anomaly.joblib")
    tracking = None
    if not args.no_mlflow:
        import mlflow
        tracking = mlflow
        tracking.set_tracking_uri(args.tracking_uri)
        tracking.set_experiment(f"PredictMaint-{config['subset']}")
    results, predictions, histories = [], {}, {}
    if any(n in DL for n in names):
        sx, sv, st = (sequences(a, d, config["window"], i) for a,d,i in [(x,tr,None),(vx,va,vi),(tx,test,ti)])
    for name in names:
        print("Training", name, flush=True)
        with tracking.start_run(run_name=name) if tracking else nullcontext():
            start = time.perf_counter()
            if name in ML:
                model = estimator(name, config["seed"], args.quick, config.get("model_params",{}).get(name,{})).fit(x, y)
                vp, tp = model.predict(vx[vi]), model.predict(tx[ti])
                path = f"{name}.joblib"
                joblib.dump(model, out / path)
            else:
                import torch
                from .deep import fit, predict
                device = args.device
                if device == "mps" and not torch.backends.mps.is_available():
                    raise RuntimeError("MPS unavailable; try --device cpu")
                model, scale, hist = fit(name, sx, y, sv, vy, config, device)
                vp, tp = predict(model, sv)*scale, predict(model, st)*scale
                histories[name] = hist
                path = f"{name}.pt"
                torch.save({"state": model.state_dict(), "kind": name, "n_features": x.shape[1],
                            "window": config["window"], "scale": scale}, out / path)
            vp, tp = np.maximum(0, vp), np.maximum(0, tp)
            row = {"model": name, "file": path, "family": "ML" if name in ML else "DL",
                   "validation": evaluate(vy, vp), "test": evaluate(ty, tp),
                   "fit_and_eval_seconds": round(time.perf_counter()-start, 3)}
            results.append(row)
            predictions[name] = tp
            if tracking:
                tracking.log_params({**{k:json.dumps(v) if isinstance(v,dict) else v for k,v in config.items()}, "model": name, "quick": args.quick, "device": args.device})
                tracking.log_metrics({f"{split}_{k}": v for split in ("validation","test")
                                      for k,v in row[split].items() if v is not None})
                tracking.log_metric("fit_and_eval_seconds", row["fit_and_eval_seconds"])
                tracking.log_artifact(str(out / path))
                tracking.log_artifact(str(out / "preprocessor.joblib"))
    best = min(results, key=lambda r: r["validation"]["rmse"])["model"]
    manifest = {"schema_version": 1, "config": config, "best_model": best, "models": results,
                "train_engines": int(tr.engine_id.nunique()), "validation_engines": len(vi),
                "test_engines": len(ti), "quick": args.quick, "source": args.source}
    # Save sample full observed test trajectories (no labels) for dashboard.
    test.drop(columns="rul").to_csv(out / "sample.csv", index=False)
    pd.DataFrame({"engine_id": test.iloc[ti].engine_id.to_numpy(), "actual_rul": ty, **predictions}).to_csv(out/"test_predictions.csv", index=False)
    pd.DataFrame([{"model": r["model"], **{f"{s}_{k}":v for s in ("validation","test") for k,v in r[s].items()},
                   "seconds": r["fit_and_eval_seconds"]} for r in results]).to_csv(out/"benchmark.csv", index=False)
    (out/"history.json").write_text(json.dumps(histories, indent=2))
    (out/"manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False))
    print("Selected on validation:", best, "\n", pd.read_csv(out/"benchmark.csv").to_string(index=False))

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.json")
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="artifacts")
    p.add_argument("--subset", choices=["FD001","FD002","FD003","FD004"])
    p.add_argument("--models", help="Comma-separated: "+",".join(ML+DL))
    p.add_argument("--epochs", type=int)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--device", choices=["cpu","mps"], default="cpu")
    p.add_argument("--tracking-uri", default="sqlite:///mlflow.db")
    p.add_argument("--no-mlflow", action="store_true")
    p.add_argument("--source", choices=["NASA C-MAPSS","SYNTHETIC SMOKE TEST"], default="NASA C-MAPSS")
    train(p.parse_args())

if __name__ == "__main__":
    main()
