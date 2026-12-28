"""Exploration de la partie entraînement (sans exploiter les cibles test)."""
import argparse
from pathlib import Path
from .data import read_raw, SIGNALS

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--subset", default="FD001",choices=["FD001","FD002","FD003","FD004"])
    p.add_argument("--out", default="reports/eda")
    a = p.parse_args()
    df = read_raw(Path(a.data)/f"train_{a.subset}.txt")
    df["rul"] = df.groupby("engine_id").cycle.transform("max")-df.cycle
    out = Path(a.out)
    out.mkdir(parents=True,exist_ok=True)
    df.describe().T.to_csv(out/"summary.csv")
    df.groupby("engine_id").cycle.max().rename("lifetime_cycles").to_csv(out/"lifetimes.csv")
    df[SIGNALS+["rul"]].corr().to_csv(out/"correlation.csv")
    try:
        import plotly.express as px
        px.histogram(df.groupby("engine_id").cycle.max(), title="Durée de vie des moteurs d’entraînement").write_html(out/"lifetime.html")
        sensors = ["sensor_2","sensor_4","sensor_11"]
        first = df[df.engine_id.isin(df.engine_id.unique()[:4])]
        px.line(first,x="cycle",y=sensors,color="engine_id",title="Trajectoires capteurs (échantillon)").write_html(out/"sensors.html")
    except ImportError:
        print("Plotly unavailable; CSV reports generated.")
    print("EDA:", len(df), "rows,", df.engine_id.nunique(), "engines.",out)

if __name__=="__main__":
    main()
