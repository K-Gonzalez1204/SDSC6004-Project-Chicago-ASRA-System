import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import unittest

from leak_free.config import INPUT_SHA256
from leak_free.main import run_pipeline


class MainTest(unittest.TestCase):
    def test_smoke_pipeline_writes_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            manifest = run_pipeline(limit=300, output_dir=output)
            self.assertEqual(manifest["input_sha256"], INPUT_SHA256)
            self.assertIn(
                manifest["best_model"],
                {
                    "LogisticRegression",
                    "KNN",
                    "RandomForest",
                    "GradientBoosting",
                    "AdaBoost",
                    "XGBoost",
                    "LightGBM",
                },
            )
            self.assertTrue((output / "cv_results.csv").is_file())
            self.assertTrue((output / "final_metrics.json").is_file())
            self.assertTrue((output / "best_model.pkl").is_file())
            self.assertTrue((output / "manifest.json").is_file())
            self.assertTrue((output / "figures" / "roc_curve.png").is_file())


if __name__ == "__main__":
    unittest.main()
