"""Optuna RF/XGB search using train-only engine grouped validation."""
import argparse,json
import numpy as np
from sklearn.preprocessing import StandardScaler
from .data import read_raw,split_engines,make_features,validation_endpoints
from .train import estimator
from .metrics import evaluate
from .safe_paths import project_path

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model",choices=["random_forest","xgboost"],default="xgboost")
    p.add_argument("--subset",choices=["FD001","FD002","FD003","FD004"],default="FD001")
    p.add_argument("--config",default="configs/default.json")
    p.add_argument("--data",default="data")
    p.add_argument("--trials",type=int,default=15)
    p.add_argument("--out",default="reports/tuned")
    a=p.parse_args()
    if a.trials<1: p.error("--trials must be positive")
    try:
        out = project_path(a.out, "reports")
        config_path = project_path(a.config, "configs", "reports")
        train_path = project_path(project_path(a.data, "data") / f"train_{a.subset}.txt", "data")
        target = project_path(out / f"{a.subset}_{a.model}_config.json", "reports")
        trials_path = project_path(out / f"{a.subset}_{a.model}_trials.csv", "reports")
        if config_path.suffix != ".json" or not config_path.is_file():
            raise ValueError("Config must be an existing JSON file.")
        if not train_path.is_file():
            raise ValueError("Training data not found.")
        if target.exists() or trials_path.exists():
            raise ValueError("Output exists. Use another --out directory.")
        out.mkdir(parents=True, exist_ok=True)
    except (OSError, ValueError) as exc:
        p.error(str(exc))
    import optuna
    config=json.loads(config_path.read_text(encoding="utf-8"));config["subset"]=a.subset
    # Read only train file, not test features or labels.
    df=read_raw(train_path)
    df["rul"]=df.groupby("engine_id").cycle.transform("max")-df.cycle
    tr,va=split_engines(df,config["validation_fraction"],config["seed"])
    vi=validation_endpoints(va,config["seed"])
    f,v=make_features(tr,config["rolling_window"]),make_features(va,config["rolling_window"])
    cols=f.columns[f.std()>1e-10]; scaler=StandardScaler().fit(f[cols])
    x=scaler.transform(f[cols]).astype(np.float32)
    vx=scaler.transform(v[cols]).astype(np.float32)[vi]
    y,vy=tr.rul.to_numpy(),va.rul.to_numpy()[vi]
    def objective(t):
        params={"n_estimators":t.suggest_int("n_estimators",60,300,step=30),
                "max_depth":t.suggest_int("max_depth",3,12)}
        if a.model=="xgboost":
            params.update(learning_rate=t.suggest_float("learning_rate",.02,.2,log=True),
                          subsample=t.suggest_float("subsample",.65,1.),
                          colsample_bytree=t.suggest_float("colsample_bytree",.65,1.))
        else:
            params.update(min_samples_leaf=t.suggest_int("min_samples_leaf",2,12),
                          max_features=t.suggest_float("max_features",.4,1.))
        model=estimator(a.model,config["seed"],False,params).fit(x,y)
        return evaluate(vy,np.maximum(0,model.predict(vx)))["rmse"]
    study=optuna.create_study(direction="minimize",sampler=optuna.samplers.TPESampler(seed=config["seed"]))
    study.optimize(objective,n_trials=a.trials)
    config.setdefault("model_params",{})[a.model]=study.best_params
    # Never overwrite an existing report, even if it appeared during training.
    with target.open("x", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2)
    with trials_path.open("x", encoding="utf-8", newline="") as handle:
        study.trials_dataframe().to_csv(handle, index=False)
    print("Best validation RMSE:",study.best_value,"\nConfig:",target)
    print("No test data used. Train the chosen configuration once for final evaluation.")
if __name__=="__main__":main()
