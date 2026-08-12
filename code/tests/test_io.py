import sys
import tempfile
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import unittest

from leak_free.config import INPUT_CSV, INPUT_SHA256, SEED, TEST_SIZE, CV_FOLDS, N_CLUSTERS
from leak_free.io import sha256_file, validate_input, write_json, write_records_csv


class IoTest(unittest.TestCase):
    def test_input_hash_matches(self):
        self.assertEqual(sha256_file(INPUT_CSV), INPUT_SHA256)

    def test_validate_input_accepts_known_hash(self):
        self.assertEqual(validate_input(INPUT_CSV, INPUT_SHA256), INPUT_SHA256)

    def test_validate_input_rejects_mismatch(self):
        with self.assertRaises(ValueError):
            validate_input(INPUT_CSV, "0" * 64)

    def test_write_json_creates_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "manifest.json"
            write_json(path, {"seed": SEED, "test_size": TEST_SIZE, "folds": CV_FOLDS, "clusters": N_CLUSTERS})
            self.assertTrue(path.is_file())
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["folds"], CV_FOLDS)

    def test_write_records_csv_creates_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.csv"
            write_records_csv(path, [{"model": "XGBoost", "fold": 0, "roc_auc": 0.85}])
            self.assertIn("roc_auc", path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
