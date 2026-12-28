import os,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import pandas as pd
from fastapi.testclient import TestClient
from predictmaint.v2_catalog import Catalog
from predictmaint.v2_history import History
from api import gateway

def fixture(root,family,model):
    p=root/family;p.mkdir()
    metrics={"rmse":11 if family=="ml" else 8,"mae":7,"r2":.5,"nasa_score":12}
    meta={"schema_version":1,"source":"SYNTHETIC SMOKE TEST","quick":True,"best_model":model,"config":{
      "subset":"FD001","seed":42,"validation_fraction":.2,"rolling_window":5,"epochs":1},
      "models":[{"model":model,"family":family.upper(),"validation":metrics,"test":metrics,"fit_and_eval_seconds":1}],
      "train_engines":4,"validation_engines":2,"test_engines":2}
    (p/"manifest.json").write_text(json.dumps(meta));(p/"history.json").write_text("{}")
    pd.DataFrame({"engine_id":[1,2],"actual_rul":[10,30],model:[12,25]}).to_csv(p/"test_predictions.csv",index=False)
    pd.DataFrame({"engine_id":[1],"cycle":[1]}).to_csv(p/"sample.csv",index=False)
    return p
class V2(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.ml=fixture(self.root,"ml","xgboost");self.dl=fixture(self.root,"dl","lstm")
        self.env=patch.dict(os.environ,{"PM_ML_DIR":str(self.ml),"PM_DL_DIR":str(self.dl),"PM_HISTORY_DB":str(self.root/"history.db")})
        self.env.start();gateway.catalog.cache_clear();gateway.history.cache_clear()
        self.client=TestClient(gateway.app)
    def tearDown(self):
        gateway.catalog.cache_clear();gateway.history.cache_clear();self.env.stop();self.tmp.cleanup()
    def test_catalog_merges(self):
        m=self.client.get("/models").json()
        self.assertEqual(m["best_model"],"lstm")
        rows=self.client.get("/benchmark").json()
        self.assertEqual(len(rows),2)
        self.assertIn("xgboost",rows[0]);self.assertIn("lstm",rows[0])
    def test_incompatible_truth(self):
        pd.DataFrame({"engine_id":[1,2],"actual_rul":[10,31],"lstm":[12,25]}).to_csv(self.dl/"test_predictions.csv",index=False)
        with self.assertRaises(ValueError): Catalog({"ml":self.ml,"dl":self.dl})
    def test_model_routing_and_thresholds(self):
        payload={"rows":[{"engine_id":1}],"model":"lstm","warning":40,"critical":15}
        class Response:
            is_success=True
            def json(self):return {"predictions":[{"rul":12,"status":"Normal"}]}
        with patch.object(gateway.httpx,"post",return_value=Response()) as call:
            res=self.client.post("/predict",json=payload)
            self.assertEqual(res.json()["predictions"][0]["status"],"Critical")
            self.assertTrue(call.call_args.args[0].endswith("8012/predict"))
        self.assertEqual(self.client.post("/predict",json={**payload,"critical":50}).status_code,422)
    def test_snapshot(self):
        row={"engine_id":1,"cycle":12,"rul":5,"anomaly":True,"anomaly_score":.05}
        r=self.client.post("/snapshots",json={"model":"xgboost","source":"Test","warning":50,"critical":20,"rows":[row]})
        self.assertEqual(r.status_code,201,r.text)
        ident=r.json()["id"];self.assertEqual(self.client.get("/snapshots").json()[0]["id"],ident)
        self.assertEqual(self.client.get(f"/snapshots/{ident}").json()["rows"][0]["status"],"Critical")
    def test_pdf(self):
        try: from predictmaint.v2_pdf import report_pdf
        except ImportError: self.skipTest("ReportLab optional in core CI")
        row={"engine_id":1,"cycle":12,"rul":5,"anomaly":True,"status":"Critical"}
        self.assertTrue(report_pdf([row],"xgboost","FD001","Test",50,20).startswith(b"%PDF"))

if __name__=="__main__": unittest.main()
