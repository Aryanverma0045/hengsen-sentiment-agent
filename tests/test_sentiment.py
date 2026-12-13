import unittest

from src.sentiment import score, score_text


class SentimentTests(unittest.TestCase):
    def test_bullish_english(self):
        res = score_text("Strong results, broker upgrade, shares rally to record high")
        self.assertGreater(res.score, 0.3)
        self.assertEqual(res.label, "bullish")

    def test_bearish_korean(self):
        res = score_text("삼성전자 실적부진으로 급락, 손절 매물 출회")
        self.assertLess(res.score, -0.3)
        self.assertEqual(res.label, "bearish")

    def test_bullish_chinese(self):
        res = score_text("騰訊業績好過預期，大行上調目標價，突破阻力 🚀")
        self.assertGreater(res.score, 0.4)

    def test_negation_flips_sign(self):
        positive = score("this is good news for the stock")
        negative = score("this is not good news for the stock")
        self.assertGreater(positive, 0)
        self.assertLess(negative, 0)

    def test_neutral_and_empty(self):
        self.assertEqual(score_text("").score, 0.0)
        self.assertEqual(score_text("the meeting is at four").label, "neutral")

    def test_score_is_bounded(self):
        extreme = " ".join(["crash plunge panic bankruptcy"] * 20)
        self.assertGreaterEqual(score(extreme), -1.0)
        self.assertLessEqual(score(extreme), 0.0)


if __name__ == "__main__":
    unittest.main()
