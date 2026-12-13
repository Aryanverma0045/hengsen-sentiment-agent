import unittest
from datetime import datetime, timezone

import numpy as np

from src.config import load_config
from src.features import PRICE_FEATURES, SENTIMENT_FEATURES, add_standardised_features, build_panel, news_to_frame, posts_to_frame
from src.ingestion import get_source
from src.model import fit_and_predict_next, run_ablation, walk_forward
from src.news.exa import ExaNews
from src.prices import load_prices

CFG = load_config()
TICKERS = ["0700.HK", "9988.HK", "005930.KS"]


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prices = load_prices(TICKERS, mode="mock")
        assets = [a for _, a in CFG.assets() if a.ticker in TICKERS]
        since = datetime(2026, 7, 1, tzinfo=timezone.utc)
        until = datetime(2026, 12, 12, tzinfo=timezone.utc)
        posts = []
        for ex_id in ("hk", "kr"):
            for src in CFG.sources_for(ex_id):
                posts += get_source(src, mode="mock").fetch(assets, since, until)
        post_df = posts_to_frame(posts, CFG.sentiment)
        news_df = news_to_frame(ExaNews(CFG, mode="mock").fetch(assets, since, until))
        cls.panel = add_standardised_features(build_panel(prices, post_df, news_df, CFG.sentiment).panel)
        cls.features = PRICE_FEATURES + SENTIMENT_FEATURES

    def test_walk_forward_folds_are_chronological(self):
        res = walk_forward(self.panel, self.features, n_folds=3, test_days_per_fold=15, min_train_rows=100)
        self.assertEqual(len(res.folds), 3)
        for fold in res.folds:
            self.assertLess(fold.train_end, fold.test_start)
        self.assertGreater(res.folds[0].train_rows, 0)
        self.assertGreater(res.folds[-1].train_rows, res.folds[0].train_rows)

    def test_oos_predictions_cover_every_ticker(self):
        res = walk_forward(self.panel, self.features, n_folds=3, test_days_per_fold=15, min_train_rows=100)
        self.assertEqual(set(res.oos["ticker"]), set(TICKERS))
        self.assertTrue(np.isfinite(res.oos["pred_ret"]).all())
        self.assertEqual(len(res.oos), 3 * 15 * len(TICKERS))

    def test_metrics_are_reported_and_sane(self):
        res = walk_forward(self.panel, self.features, n_folds=3, test_days_per_fold=15, min_train_rows=100)
        for key in ["rmse_ret", "mae_ret", "direction_accuracy", "direction_accuracy_naive",
                    "ic_spearman", "mae_price", "mape_price_pct"]:
            self.assertIn(key, res.pooled)
        self.assertGreaterEqual(res.pooled["direction_accuracy"], 0.0)
        self.assertLessEqual(res.pooled["direction_accuracy"], 1.0)
        self.assertGreater(res.pooled["rmse_ret"], 0.0)

    def test_ablation_runs_all_three_feature_sets(self):
        out = run_ablation(self.panel, CFG.model)
        self.assertEqual(set(out), {"price_only", "sentiment_only", "combined"})
        for name, metrics in out.items():
            self.assertIn("direction_accuracy", metrics)

    def test_next_bar_prediction_per_ticker(self):
        latest, coefs = fit_and_predict_next(self.panel, self.features)
        self.assertEqual(set(latest["ticker"]), set(TICKERS))
        self.assertTrue(np.isfinite(latest["pred_close"]).all())
        self.assertTrue((latest["pred_close"] > 0).all())
        self.assertTrue(coefs)


if __name__ == "__main__":
    unittest.main()
