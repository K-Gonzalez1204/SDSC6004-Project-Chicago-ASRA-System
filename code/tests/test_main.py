import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import unittest

from fixture_data import write_fixture
from leak_free.main import run_pipeline


class MainTest(unittest.TestCase):
    def test_smoke_pipeline_writes_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "fixture.csv"
            output = Path(tmp)
            expected_hash = write_fixture(data)
            manifest = run_pipeline(
                limit=300,
                output_dir=output / "artifacts",
                input_path=data,
                input_sha256=expected_hash,
            )
            self.assertEqual(manifest["input_sha256"], expected_hash)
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
            self.assertTrue((output / "artifacts" / "cv_results.csv").is_file())
            self.assertTrue((output / "artifacts" / "final_metrics.json").is_file())
            self.assertTrue((output / "artifacts" / "best_model.pkl").is_file())
            self.assertTrue((output / "artifacts" / "manifest.json").is_file())
            self.assertTrue((output / "artifacts" / "figures" / "roc_curve.png").is_file())


if __name__ == "__main__":
    unittest.main()
