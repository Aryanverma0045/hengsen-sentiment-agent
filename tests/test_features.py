import unittest
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.config import load_config
from src.features import (PRICE_FEATURES, SENTIMENT_FEATURES, add_standardised_features,
                          build_panel, daily_social, fill_features, news_to_frame,
                          posts_to_frame)
from src.ingestion import get_source
from src.news.exa import ExaNews
from src.prices import load_prices

CFG = load_config()
TICKERS = ["0700.HK", "9988.HK"]


class FeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prices = load_prices(TICKERS, mode="mock")
        hk = [a for a in CFG.exchanges["hk"].assets if a.ticker in TICKERS]
        since = datetime(2026, 7, 1, tzinfo=timezone.utc)
        until = datetime(2026, 12, 12, tzinfo=timezone.utc)
        posts = get_source(CFG.sources["lihkg"], mode="mock").fetch(hk, since, until)
        posts += get_source(CFG.sources["aastocks"], mode="mock").fetch(hk, since, until)
        cls.post_df = posts_to_frame(posts, CFG.sentiment)
        news = ExaNews(CFG, mode="mock").fetch(hk, since, until)
        cls.news_df = news_to_frame(news)
        cls.bundle = build_panel(cls.prices, cls.post_df, cls.news_df, CFG.sentiment)
        cls.panel = add_standardised_features(cls.bundle.panel)

    def test_dates_are_naive_midnight(self):
        self.assertIsNone(self.post_df["date"].dt.tz)
        self.assertTrue((self.post_df["date"].dt.hour == 0).all())

    def test_daily_social_sums_match_raw(self):
        daily = daily_social(self.post_df)
        self.assertAlmostEqual(daily["mentions"].sum(), len(self.post_df))
        one = daily[(daily["ticker"] == "0700.HK")].iloc[0]
        raw = self.post_df[(self.post_df["ticker"] == "0700.HK") &
                           (self.post_df["date"] == one["date"])]
        self.assertEqual(int(one["mentions"]), len(raw))

    def test_panel_alignment_has_no_lookahead(self):
        px = self.prices["0700.HK"].set_index("date")
        sub = self.panel[self.panel["ticker"] == "0700.HK"].set_index("date").sort_index()
        merged = sub.join(px["close"], rsuffix="_px")
        # next_close must equal the *following* bar's close
        expected = merged["close_px"].shift(-1)
        pd.testing.assert_series_equal(merged["next_close"], expected, check_names=False)

    def test_all_model_features_exist_and_are_finite(self):
        cols = PRICE_FEATURES + SENTIMENT_FEATURES
        filled = fill_features(self.panel, cols)
        for col in cols:
            self.assertIn(col, filled.columns)
            self.assertTrue(np.isfinite(filled[col]).all(), msg=col)

    def test_target_defined_for_all_but_last_bar(self):
        sub = self.panel[self.panel["ticker"] == "0700.HK"]
        self.assertEqual(int(sub["next_ret"].isna().sum()), 1)


if __name__ == "__main__":
    unittest.main()
