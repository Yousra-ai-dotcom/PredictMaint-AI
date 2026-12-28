"""Optuna RF/XGB search using train-only engine grouped validation."""
import argparse,json
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler
from .data import read_raw,split_engines,make_features,validation_endpoints
from .train import estimator
from .metrics import evaluate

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
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    target=out/f"{a.subset}_{a.model}_config.json"
    if target.exists(): p.error("Output exists. Use another --out directory.")
    import optuna
    config=json.loads(Path(a.config).read_text());config["subset"]=a.subset
    # Read only train file, not test features or labels.
    df=read_raw(Path(a.data)/f"train_{a.subset}.txt")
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
    target.write_text(json.dumps(config,indent=2))
    study.trials_dataframe().to_csv(out/f"{a.subset}_{a.model}_trials.csv",index=False)
    print("Best validation RMSE:",study.best_value,"\nConfig:",target)
    print("No test data used. Train the chosen configuration once for final evaluation.")
if __name__=="__main__":main()
