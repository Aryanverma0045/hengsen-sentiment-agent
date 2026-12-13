"""Lexicon sentiment scorer (English / Traditional Chinese / Korean).

Why a lexicon and not a transformer: the assessment asks for a reproducible
pipeline that runs on cached data with no model downloads, and a transparent
scorer makes the feature layer auditable. README lists the upgrade path
(fine-tuned multilingual model or an LLM scorer) and the cost of not using it.

Score contract: ``score`` in [-1, 1], saturating, with the number of matched
terms exposed so downstream code can weight confidence.
"""
from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass

# Weights are hand-set: 1.0 = strong directional language, 0.4 = mild.
LEXICON: dict[str, float] = {
    # --- English -----------------------------------------------------------
    "bullish": 1.0, "bearish": -1.0, "rally": 0.8,
    "good": 0.5, "great": 0.7, "excellent": 0.8, "positive": 0.6, "upside surprise": 0.8,
    "bad": -0.5, "poor": -0.6, "terrible": -0.8, "negative": -0.6, "selloff": -0.8, "surge": 0.9, "soar": 0.9,
    "jump": 0.6, "gain": 0.6, "gains": 0.6, "rise": 0.6, "rises": 0.6,
    "upgrade": 0.8, "beat": 0.7, "beats": 0.7, "record high": 0.9,
    "breakout": 0.7, "buy": 0.6, "buying": 0.5, "long": 0.4, "upside": 0.7,
    "strong": 0.6, "outperform": 0.8, "rebound": 0.7, "recovery": 0.6,
    "profit": 0.5, "growth": 0.5, "dividend": 0.3, "optimistic": 0.6,
    "crash": -1.0, "plunge": -1.0, "slump": -0.8, "drop": -0.6, "drops": -0.6,
    "fall": -0.6, "falls": -0.6, "sell": -0.6, "selling": -0.5, "short": -0.4,
    "downgrade": -0.8, "miss": -0.7, "misses": -0.7, "weak": -0.6,
    "loss": -0.6, "losses": -0.6, "fear": -0.7, "panic": -0.9, "dump": -0.8,
    "warning": -0.6, "probe": -0.5, "lawsuit": -0.6, "fraud": -0.9,
    "bankruptcy": -1.0, "default": -0.8, "recession": -0.8, "risk": -0.4,
    # --- Traditional Chinese (HK) -----------------------------------------
    "牛市": 1.0, "看漲": 0.9, "看涨": 0.9, "利好": 0.9, "爆升": 1.0,
    "急升": 0.9, "上升": 0.6, "反彈": 0.7, "反弹": 0.7, "突破": 0.7,
    "強勢": 0.7, "强势": 0.7, "買入": 0.7, "买入": 0.7, "增持": 0.8,
    "目標價上調": 0.9, "目标价上调": 0.9, "業績好": 0.7, "业绩好": 0.7,
    "賺錢": 0.6, "赚钱": 0.6, "撈底": 0.5, "捞底": 0.5, "上車": 0.5, "上车": 0.5,
    "熊市": -1.0, "看跌": -0.9, "利空": -0.9, "暴跌": -1.0, "急跌": -0.9,
    "下跌": -0.6, "跌穿": -0.8, "跌穿支持": -0.8, "弱勢": -0.7, "弱势": -0.7,
    "沽空": -0.7, "賣出": -0.7, "卖出": -0.7, "減持": -0.8, "减持": -0.8,
    "目標價下調": -0.9, "目标价下调": -0.9, "蝕錢": -0.6, "蚀钱": -0.6,
    "割肉": -0.7, "爆倉": -1.0, "爆仓": -1.0, "停牌": -0.7, "調查": -0.5, "调查": -0.5,
    # --- Korean ------------------------------------------------------------
    "상승": 0.6, "급등": 1.0, "폭등": 1.0, "반등": 0.7, "강세": 0.7,
    "호재": 0.9, "매수": 0.7, "매집": 0.6, "불타기": 0.8, "신고가": 0.9,
    "목표가상향": 0.9, "실적호조": 0.8, "흑자": 0.7, "수주": 0.6, "저점매수": 0.6,
    "하락": -0.6, "급락": -1.0, "폭락": -1.0, "약세": -0.7, "악재": -0.9,
    "매도": -0.7, "손절": -0.8, "물타기": -0.3, "신저가": -0.9,
    "목표가하향": -0.9, "실적부진": -0.8, "적자": -0.7, "공매도": -0.7,
    "상장폐지": -1.0, "횡령": -0.9, "조사": -0.5,
}

EMOJI: dict[str, float] = {
    "🚀": 0.9, "🔥": 0.6, "📈": 0.8, "💎": 0.4, "🤑": 0.6, "🙌": 0.5,
    "📉": -0.8, "💩": -0.7, "😱": -0.6, "🩸": -0.8, "😭": -0.6, "🐻": -0.5,
}

NEGATORS = {"not", "no", "never", "isn't", "aren't", "don't", "doesn't", "won't", "cannot", "can't"}
CJK_OR_KO = re.compile(r"[\u4e00-\u9fff\uac00-\ud7af]")
WORD = re.compile(r"[a-z']+")
SATURATION = 3.0


@dataclass
class SentimentResult:
    score: float
    hits: int
    positive_hits: int
    negative_hits: int
    matched: list[str]

    @property
    def label(self) -> str:
        if self.score >= 0.15:
            return "bullish"
        if self.score <= -0.15:
            return "bearish"
        return "neutral"


def _normalise_text(text: str) -> str:
    return unicodedata.normalize("NFKC", text or "").lower()


def score_text(text: str) -> SentimentResult:
    norm = _normalise_text(text)
    if not norm.strip():
        return SentimentResult(0.0, 0, 0, 0, [])

    total = 0.0
    matched: list[str] = []
    pos_hits = neg_hits = 0

    # CJK / Hangul: substring counts (no whitespace tokenisation available)
    for term, weight in LEXICON.items():
        if CJK_OR_KO.search(term):
            count = norm.count(term)
            if count:
                total += weight * count
                matched.extend([term] * count)
                if weight > 0:
                    pos_hits += count
                else:
                    neg_hits += count

    # Latin: word-boundary tokens, with a one-token negation window
    tokens = WORD.findall(norm)
    for i, token in enumerate(tokens):
        weight = LEXICON.get(token)
        if weight is None:
            continue
        if i and tokens[i - 1] in NEGATORS:
            weight = -weight
        total += weight
        matched.append(token)
        if weight > 0:
            pos_hits += 1
        else:
            neg_hits += 1

    # Phrase-level terms that contain a space ("record high", "目標價上調" is CJK already)
    for term, weight in LEXICON.items():
        if " " in term and term in norm:
            total += weight
            matched.append(term)
            if weight > 0:
                pos_hits += 1
            else:
                neg_hits += 1

    for emoji, weight in EMOJI.items():
        count = norm.count(emoji)
        if count:
            total += weight * count
            matched.extend([emoji] * count)
            if weight > 0:
                pos_hits += count
            else:
                neg_hits += count

    score = math.tanh(total / SATURATION)
    return SentimentResult(
        score=round(score, 6),
        hits=len(matched),
        positive_hits=pos_hits,
        negative_hits=neg_hits,
        matched=sorted(set(matched))[:12],
    )


def score(text: str) -> float:
    return score_text(text).score
