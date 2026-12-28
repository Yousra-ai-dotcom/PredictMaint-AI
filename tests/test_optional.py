"""Optional model tests run automatically when optional dependencies are installed."""
import importlib.util
import unittest
import numpy as np

class OptionalTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch not installed")
    def test_all_deep_architectures(self):
        from predictmaint.deep import fit, predict
        import torch
        torch.set_num_threads(1)
        rng = np.random.default_rng(42)
        x = rng.normal(size=(12,5,4)).astype(np.float32)
        y = np.arange(12,dtype=np.float32)
        cfg = dict(seed=42,batch_size=4,learning_rate=.001,epochs=1,patience=1)
        for kind in ("lstm","gru","cnn","transformer"):
            with self.subTest(kind=kind):
                model,scale,history = fit(kind,x,y,x[:4],y[:4],cfg,"cpu")
                self.assertEqual(predict(model,x).shape,(12,))
                self.assertTrue(np.isfinite(predict(model,x)).all())
                self.assertEqual(len(history),1)
    @unittest.skipUnless(importlib.util.find_spec("xgboost"), "XGBoost not installed")
    def test_xgboost(self):
        from predictmaint.train import estimator
        x = np.arange(60).reshape(20,3)
        model = estimator("xgboost",42,True).fit(x,np.arange(20))
        self.assertEqual(model.predict(x).shape,(20,))

if __name__ == "__main__":
    unittest.main()
