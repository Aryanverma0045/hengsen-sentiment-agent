import tempfile
import unittest
from pathlib import Path

from src.pipeline import run


class PipelineSmokeTest(unittest.TestCase):
    """One real end-to-end run on the cached sample, in mock mode."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.out = Path(cls.tmp.name)
        cls.result = run(mode="mock", out_dir=cls.out, ablation=False, log_level="ERROR")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_artefacts_exist(self):
        for name in ["report.html", "metrics.json", "ticker_summary.csv"]:
            self.assertTrue((self.out / name).exists(), name)
        figures = sorted((self.out / "figures").glob("*.png"))
        self.assertEqual(len(figures), 5)

    def test_summary_has_required_part2_columns(self):
        cols = {"ticker", "asset_name", "current_price", "sentiment_score", "direction",
                "position_recommendation", "support_20d", "resistance_20d",
                "predicted_next_close", "expected_change_pct"}
        self.assertTrue(cols.issubset(set(self.result["summary"].columns)))
        self.assertEqual(len(self.result["summary"]), 10)

    def test_report_is_honest_about_mock_data(self):
        html = (self.out / "report.html").read_text(encoding="utf-8")
        self.assertIn("No Apify actor and no Exa call was made", html)

    def test_metrics_json_contains_validation(self):
        metrics = self.result["metrics"]
        self.assertEqual(metrics["mode"], "mock")
        self.assertIn("pooled", metrics["validation"])
        self.assertGreater(metrics["data"]["posts"], 1000)
        self.assertGreater(metrics["validation"]["pooled"]["n"], 0)


if __name__ == "__main__":
    unittest.main()
