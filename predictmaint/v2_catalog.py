"""Read-only catalog for separately trained ML and DL artifacts; no native models."""
from pathlib import Path
import json
import pandas as pd

class Catalog:
    def __init__(self, directories):
        self.groups = {}
        for family, directory in directories.items():
            path = Path(directory)
            if not (path/"manifest.json").is_file():
                continue
            meta = json.loads((path/"manifest.json").read_text())
            if meta.get("schema_version") != 1:
                raise ValueError(f"Unsupported manifest in {path}")
            if any(m["family"] != family.upper() for m in meta["models"]):
                raise ValueError(f"{path}: expected only {family.upper()} models")
            self.groups[family] = (path, meta)
        if not self.groups:
            raise ValueError("No trained ML or DL artifact directory found.")
        metas = [m for _,m in self.groups.values()]
        key = lambda m: (m["config"]["subset"], m["source"], m["config"]["seed"],
                         m["config"]["validation_fraction"], m["config"]["rolling_window"],
                         m["train_engines"], m["validation_engines"], m["test_engines"])
        self.comparable = all(key(m) == key(metas[0]) for m in metas)
        if not self.comparable:
            raise ValueError("Runs have incompatible subsets, sources or split/preprocessing settings.")
        self.lookup = {}
        for family, (_, meta) in self.groups.items():
            for model in meta["models"]:
                name = model["model"]
                if name in self.lookup:
                    raise ValueError(f"Duplicate model: {name}")
                self.lookup[name] = family
        self.metas = metas
        self.predictions()  # validate test engine IDs and truth alignment before exposing comparisons
        samples=[pd.read_csv(path/"sample.csv") for path,_ in self.groups.values()]
        if any(not samples[0].equals(s) for s in samples[1:]):
            raise ValueError("Observed test trajectories differ between runs")

    def summary(self):
        entries = [{**entry, "quick":m["quick"], "epochs":m["config"]["epochs"]}
                   for _,m in self.groups.values() for entry in m["models"]]
        selected = min(entries, key=lambda e:e["validation"]["rmse"])["model"]
        first = self.metas[0]
        return {**first,"models":entries,"best_model":selected,"quick":any(m["quick"] for m in self.metas),
                "families":list(self.groups),"comparable":True}
    def sample(self):
        path = next(iter(self.groups.values()))[0]
        return pd.read_csv(path/"sample.csv")
    def predictions(self):
        frames = []
        for path,meta in self.groups.values():
            cols = ["engine_id","actual_rul"]+[m["model"] for m in meta["models"]]
            df = pd.read_csv(path/"test_predictions.csv")[cols].sort_values("engine_id").reset_index(drop=True)
            if df.engine_id.duplicated().any():
                raise ValueError("Duplicate test engine IDs")
            if len(df) != meta["test_engines"]:
                raise ValueError("Unexpected test engine count")
            frames.append(df)
        result = frames[0]
        for f in frames[1:]:
            if not result[["engine_id","actual_rul"]].equals(f[["engine_id","actual_rul"]]):
                raise ValueError("Test truth/engine IDs differ between runs")
            result = result.merge(f.drop(columns="actual_rul"),on="engine_id",validate="one_to_one")
        return result
    def history(self):
        history = {}
        for path,_ in self.groups.values():
            history.update(json.loads((path/"history.json").read_text()))
        return history
