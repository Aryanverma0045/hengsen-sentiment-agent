import unittest
from datetime import datetime, timedelta, timezone

from src.config import load_config
from src.ingestion import ADAPTERS, SourceError, get_source, match_asset

CFG = load_config()


class IngestionTests(unittest.TestCase):
    def setUp(self):
        self.assets = CFG.exchanges["hk"].assets
        self.since = datetime(2026, 9, 1, tzinfo=timezone.utc)
        self.until = datetime(2026, 12, 12, tzinfo=timezone.utc)

    def test_all_nine_sources_implemented(self):
        expected = {"lihkg", "telegram", "futu", "aastocks", "etnet",
                    "naver_finance", "daum_finance", "kakaotalk", "blind"}
        self.assertEqual(expected, set(ADAPTERS))

    def test_two_sources_enabled_per_exchange(self):
        self.assertEqual(len(CFG.sources_for("hk")), 2)
        self.assertEqual(len(CFG.sources_for("kr")), 2)

    def test_mock_fetch_normalises_and_attributes(self):
        adapter = get_source(CFG.sources["lihkg"], mode="mock")
        posts = adapter.fetch(self.assets, self.since, self.until)
        self.assertGreater(len(posts), 100)
        tickers = {a.ticker for a in self.assets}
        for post in posts[:200]:
            self.assertIn(post.ticker, tickers)
            self.assertTrue(post.created_at.endswith("Z"))
            self.assertEqual(post.source, "lihkg")
            self.assertIsInstance(post.text, str)

    def test_window_filter_is_respected(self):
        adapter = get_source(CFG.sources["aastocks"], mode="mock")
        since = datetime(2026, 12, 1, tzinfo=timezone.utc)
        posts = adapter.fetch(self.assets, since, self.until)
        self.assertTrue(posts)
        for post in posts:
            self.assertGreaterEqual(post.created_at, "2026-12-01T00:00:00Z")

    def test_live_mode_requires_token_and_actor(self):
        adapter = get_source(CFG.sources["lihkg"], mode="live", token=None)
        with self.assertRaises(SourceError) as ctx:
            adapter.fetch(self.assets, self.since, self.until)
        self.assertIn("actor", str(ctx.exception).lower())

    def test_unattributed_posts_are_dropped(self):
        adapter = get_source(CFG.sources["lihkg"], mode="mock")
        raw = {"postId": "x", "createTime": "2026-12-01T01:00:00Z",
               "content": "anyone watching the weather", "likeCount": 1}
        self.assertIsNone(adapter.normalise(raw, self.assets))

    def test_match_asset_prefers_longest_keyword(self):
        text = "삼성전자 오늘 급등"  # Samsung Electronics
        self.assertEqual(match_asset(text, CFG.exchanges["kr"].assets), "005930.KS")


if __name__ == "__main__":
    unittest.main()
