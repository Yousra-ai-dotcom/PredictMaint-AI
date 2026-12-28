import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from predictmaint.data import load_dataset, split_engines, make_features, last_indices, sequences, validate
from predictmaint.metrics import evaluate
from predictmaint.train import train
from predictmaint.inference import Predictor
from scripts.make_demo_data import generate
from api import main

class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        generate(cls.root/"data")
        cls.tr, cls.te = load_dataset(cls.root/"data", "FD001")
    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()
    def test_labels(self):
        self.assertTrue((self.tr.iloc[last_indices(self.tr)].rul == 0).all())
        self.assertTrue((self.te.iloc[last_indices(self.te)].rul > 0).all())
    def test_no_engine_overlap(self):
        a,b = split_engines(self.tr,.2,42)
        self.assertFalse(set(a.engine_id)&set(b.engine_id))
    def test_causal_features(self):
        df = self.tr.iloc[:30].copy()
        f = make_features(df)
        self.assertTrue(np.allclose(f.iloc[:10],make_features(df.iloc[:10])))
        self.assertNotIn("rul", f)
        self.assertNotIn("engine_id", f)
    def test_sequences_no_cross_engine(self):
        df = self.tr
        x = df[["engine_id","cycle"]].to_numpy()
        idx = df.groupby("engine_id").head(1).index.to_numpy()
        s = sequences(x,df,5,idx)
        self.assertTrue(np.all(s[:,:,0] == x[idx,0,None]))
        self.assertTrue(np.all(s[:,:,1] == 1))
    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            validate(pd.concat([self.tr.iloc[:1]]*2))
        with self.assertRaises(ValueError):
            validate(self.tr.drop(columns="sensor_1"))
    def test_metrics(self):
        self.assertEqual(evaluate([1,2],[1,2])["rmse"],0)
        self.assertGreater(evaluate([10],[15])["nasa_score"],evaluate([10],[5])["nasa_score"])
    def test_end_to_end(self):
        out = self.root/"artifacts"
        args = argparse.Namespace(config="configs/default.json",subset="FD001",epochs=None,quick=True,
            models="linear,random_forest",out=str(out),data=str(self.root/"data"),no_mlflow=True,
            tracking_uri="",device="cpu",source="SYNTHETIC SMOKE TEST")
        train(args)
        p = Predictor(out)
        input_df = self.te.drop(columns="rul")
        predictions = p.predict(input_df)
        self.assertEqual(len(predictions),self.te.engine_id.nunique())
        self.assertTrue((predictions.rul >= 0).all())
        with patch.object(main,"ARTIFACTS",out):
            main.predictor.cache_clear()
            try:
                c = TestClient(main.app)
                self.assertTrue(c.get("/health").json()["trained"])
                self.assertEqual(c.get("/models").status_code,200)
                self.assertEqual(c.get("/benchmark").status_code,200)
                engine = input_df[input_df.engine_id==1]
                r = c.post("/predict",json={"rows":engine.to_dict("records"),"timeline":True})
                self.assertEqual(r.status_code,200,r.text)
                self.assertEqual(len(r.json()["predictions"]),len(engine))
                self.assertEqual(c.post("/predict",json={"rows":[{"engine_id":1}]}).status_code,422)
            finally:
                main.predictor.cache_clear()

if __name__ == "__main__":
    unittest.main()
