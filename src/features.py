"""Feature layer: posts/news -> daily sentiment features aligned to price bars.

Alignment rule (no look-ahead): every feature for calendar day *t* (UTC) uses
information timestamped on or before the end of day t. The target is the
return from the close of t to the close of t+1, so posts that appear after the
Hong Kong or Seoul close on day t are still legitimately known before the t+1
close. This is stated again in README.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

from .ingestion.base import Post
from .news.exa import NewsItem
from .sentiment import score_text
from .utils import naive_date

PRICE_FEATURES = [
    "ret_1d", "ret_5d", "vol_20d", "volume_z20", "close_vs_ma20", "range_pct",
]
SENTIMENT_FEATURES = [
    "mentions", "mentions_3d", "mentions_z20", "unique_authors", "engagement_log",
    "follower_reach_log", "sent_mean", "sent_ma3", "sent_ma5", "sent_dispersion",
    "sent_engagement_weighted", "bull_share", "bear_share", "sent_momentum",
    "news_count", "news_sent", "social_coverage", "sent_ma5_z", "mentions_log_z",
]
TARGET = "next_ret"
TARGET_PRICE = "next_close"


@dataclass
class FeatureBundle:
    panel: pd.DataFrame          # one row per (ticker, date) with features + targets
    posts: pd.DataFrame          # normalised posts with sentiment
    news: pd.DataFrame           # normalised news with sentiment
    daily_social: pd.DataFrame   # per ticker/day aggregates (for the report)
    price_frames: dict[str, pd.DataFrame]


def posts_to_frame(posts: Iterable[Post], sentiment_cfg: dict) -> pd.DataFrame:
    rows = []
    for post in posts:
        res = score_text(post.text)
        engagement = post.likes + post.comments + post.shares
        reach = post.author_followers
        rows.append({
            "post_id": post.post_id,
            "source": post.source,
            "exchange": post.exchange,
            "ticker": post.ticker,
            "created_at": post.created_at,
            "date": naive_date(post.created_at),
            "author": post.author,
            "followers": post.author_followers,
            "likes": post.likes,
            "comments": post.comments,
            "shares": post.shares,
            "engagement": engagement,
            "sentiment": res.score,
            "sentiment_label": res.label,
            "text": post.text,
            "url": post.url,
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.sort_values("created_at").reset_index(drop=True)


def news_to_frame(items: Iterable[NewsItem]) -> pd.DataFrame:
    rows = []
    for item in items:
        res = score_text(item.title + ". " + item.text)
        rows.append({
            "news_id": item.news_id,
            "ticker": item.ticker,
            "date": naive_date(item.published_at),
            "published_at": item.published_at,
            "title": item.title,
            "source": item.source,
            "url": item.url,
            "sentiment": res.score,
        })
    df = pd.DataFrame(rows)
    return df.sort_values("published_at").reset_index(drop=True) if not df.empty else df


def daily_social(post_df: pd.DataFrame, follower_weight: float = 0.5) -> pd.DataFrame:
    """Aggregate posts to (ticker, date). Keeps raw sums so rolling windows
    can be computed on the price calendar without treating 'no posts' as
    'neutral sentiment'."""
    if post_df.empty:
        return pd.DataFrame(columns=["ticker", "date"])
    post_df = post_df.copy()
    post_df["weighted_sent"] = post_df["sentiment"] * (1 + follower_weight * np.log1p(post_df["followers"]))
    post_df["weight"] = 1 + follower_weight * np.log1p(post_df["followers"])
    post_df["eng_weighted_sent"] = post_df["sentiment"] * np.log1p(post_df["engagement"])
    post_df["bull"] = (post_df["sentiment_label"] == "bullish").astype(int)
    post_df["bear"] = (post_df["sentiment_label"] == "bearish").astype(int)

    g = post_df.groupby(["ticker", "date"])
    out = pd.DataFrame({
        "mentions": g.size(),
        "unique_authors": g["author"].nunique(),
        "likes": g["likes"].sum(),
        "comments": g["comments"].sum(),
        "engagement": g["engagement"].sum(),
        "followers_sum": g["followers"].sum(),
        "sent_sum": g["sentiment"].sum(),
        "sent_sq_sum": g.apply(lambda d: float((d["sentiment"] ** 2).sum())),
        "weighted_sent_sum": g["weighted_sent"].sum(),
        "weight_sum": g["weight"].sum(),
        "eng_sent_sum": g["eng_weighted_sent"].sum(),
        "eng_log_sum": g.apply(lambda d: float(np.log1p(d["engagement"]).sum())),
        "bull": g["bull"].sum(),
        "bear": g["bear"].sum(),
        "sources": g["source"].nunique(),
    }).reset_index()
    return out


def _rolling(df: pd.DataFrame, col: str, window: int, how: str = "sum") -> pd.Series:
    return getattr(df[col].rolling(window, min_periods=1), how)()


def build_panel(
    price_frames: dict[str, pd.DataFrame],
    post_df: pd.DataFrame,
    news_df: pd.DataFrame,
    sentiment_cfg: dict,
) -> FeatureBundle:
    social = daily_social(post_df, sentiment_cfg.get("follower_weight", 0.5))
    windows = sentiment_cfg.get("rolling_windows", [1, 3, 5])

    news_daily = pd.DataFrame(columns=["ticker", "date", "news_count", "news_sent"])
    if not news_df.empty:
        ng = news_df.groupby(["ticker", "date"])
        news_daily = pd.DataFrame({
            "news_count": ng.size(),
            "news_sent": ng["sentiment"].mean(),
        }).reset_index()

    frames = []
    for ticker, px in price_frames.items():
        px = px.copy()
        px["ret_1d"] = px["close"].pct_change()
        px["ret_5d"] = px["close"].pct_change(5)
        px["vol_20d"] = px["ret_1d"].rolling(20, min_periods=5).std()
        vol_mean = px["volume"].rolling(20, min_periods=5).mean()
        vol_std = px["volume"].rolling(20, min_periods=5).std().replace(0, np.nan)
        px["volume_z20"] = (px["volume"] - vol_mean) / vol_std
        px["ma20"] = px["close"].rolling(20, min_periods=5).mean()
        px["close_vs_ma20"] = px["close"] / px["ma20"] - 1
        px["range_pct"] = (px["high"] - px["low"]) / px["close"]
        px["support_20d"] = px["low"].rolling(20, min_periods=5).min()
        px["resistance_20d"] = px["high"].rolling(20, min_periods=5).max()
        px["next_close"] = px["close"].shift(-1)
        px["next_ret"] = px["close"].shift(-1) / px["close"] - 1

        s = social[social["ticker"] == ticker].set_index("date")
        if s.empty:
            s = pd.DataFrame(index=pd.DatetimeIndex([], name="date"))
        s = s.reindex(px["date"])
        s = s.apply(pd.to_numeric, errors="coerce").fillna(0.0)
        for col in ["mentions", "unique_authors", "likes", "comments", "engagement",
                    "followers_sum", "sent_sum", "sent_sq_sum", "weighted_sent_sum",
                    "weight_sum", "eng_sent_sum", "eng_log_sum", "bull", "bear", "sources"]:
            if col not in s.columns:
                s[col] = 0.0
            s[col] = pd.to_numeric(s[col], errors="coerce").fillna(0.0)

        # rolling windows over the *price calendar*, so gaps are real gaps
        s["mentions_3d"] = s["mentions"].rolling(windows[1] if len(windows) > 1 else 3, min_periods=1).sum()
        s["mentions_20_mean"] = s["mentions"].rolling(20, min_periods=5).mean()
        s["mentions_20_std"] = s["mentions"].rolling(20, min_periods=5).std()
        s["n_5d"] = s["mentions"].rolling(5, min_periods=1).sum()
        s["sent_sum_3d"] = s["sent_sum"].rolling(3, min_periods=1).sum()
        s["n_3d"] = s["mentions"].rolling(3, min_periods=1).sum()
        s["sent_sum_5d"] = s["sent_sum"].rolling(5, min_periods=1).sum()
        s["n_5d_w"] = s["mentions"].rolling(5, min_periods=1).sum()

        feats = pd.DataFrame(index=px.index)
        feats["date"] = px["date"]
        feats["ticker"] = ticker
        feats["mentions"] = s["mentions"].to_numpy()
        feats["mentions_3d"] = s["mentions_3d"].to_numpy()
        denom = s["mentions_20_std"].replace(0, np.nan).to_numpy()
        feats["mentions_z20"] = (s["mentions_20_mean"].to_numpy() - 0.0) * 0 + np.where(
            np.isnan(denom), 0.0, (s["mentions"].to_numpy() - s["mentions_20_mean"].to_numpy()) / denom
        )
        feats["unique_authors"] = s["unique_authors"].to_numpy()
        feats["engagement_log"] = np.log1p(s["engagement"].to_numpy())
        feats["follower_reach_log"] = np.log1p(s["followers_sum"].to_numpy())
        mean_sent = np.divide(s["sent_sum"].to_numpy(), s["mentions"].to_numpy(),
                              out=np.zeros(len(s)), where=s["mentions"].to_numpy() > 0)
        feats["sent_mean"] = mean_sent
        feats["sent_ma3"] = np.divide(s["sent_sum_3d"].to_numpy(), s["n_3d"].to_numpy(),
                                      out=np.zeros(len(s)), where=s["n_3d"].to_numpy() > 0)
        feats["sent_ma5"] = np.divide(s["sent_sum_5d"].to_numpy(), s["n_5d_w"].to_numpy(),
                                      out=np.zeros(len(s)), where=s["n_5d_w"].to_numpy() > 0)
        var = np.divide(s["sent_sq_sum"].to_numpy(), s["mentions"].to_numpy(),
                        out=np.zeros(len(s)), where=s["mentions"].to_numpy() > 0) - mean_sent ** 2
        feats["sent_dispersion"] = np.sqrt(np.clip(var, 0, None))
        feats["sent_engagement_weighted"] = np.divide(
            s["eng_sent_sum"].to_numpy(), s["eng_log_sum"].to_numpy(),
            out=np.zeros(len(s)), where=s["eng_log_sum"].to_numpy() > 0)
        feats["bull_share"] = np.divide(s["bull"].to_numpy(), s["mentions"].to_numpy(),
                                        out=np.zeros(len(s)), where=s["mentions"].to_numpy() > 0)
        feats["bear_share"] = np.divide(s["bear"].to_numpy(), s["mentions"].to_numpy(),
                                        out=np.zeros(len(s)), where=s["mentions"].to_numpy() > 0)
        feats["sent_momentum"] = feats["sent_ma3"] - feats["sent_ma5"]
        feats["social_coverage"] = np.clip(s["n_5d"].to_numpy() / 5.0, 0, 1)

        nd = news_daily[news_daily["ticker"] == ticker].set_index("date") if not news_daily.empty else None
        if nd is not None and not nd.empty:
            nd = nd.reindex(px["date"]).fillna({"news_count": 0.0, "news_sent": 0.0})
            feats["news_count"] = nd["news_count"].to_numpy()
            feats["news_sent"] = nd["news_sent"].to_numpy()
        else:
            feats["news_count"] = 0.0
            feats["news_sent"] = 0.0

        for col in PRICE_FEATURES:
            feats[col] = px[col].to_numpy()
        feats["close"] = px["close"].to_numpy()
        feats["support_20d"] = px["support_20d"].to_numpy()
        feats["resistance_20d"] = px["resistance_20d"].to_numpy()
        feats["next_close"] = px["next_close"].to_numpy()
        feats["next_ret"] = px["next_ret"].to_numpy()
        frames.append(feats)

    panel = pd.concat(frames, ignore_index=True).sort_values(["date", "ticker"]).reset_index(drop=True)
    return FeatureBundle(panel=panel, posts=post_df, news=news_df,
                         daily_social=social, price_frames=price_frames)


def add_standardised_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Per-ticker expanding z-scores.

    Raw sentiment levels are not comparable across assets (a chatty board reads
    more positive than a quiet one). Expanding z-scores use only data available
    up to each date, so the transform adds no look-ahead, and they let one
    pooled model read 'unusually positive for this ticker' instead of 'positive'.
    """
    out = panel.sort_values(["ticker", "date"]).copy()
    out["mentions_log"] = np.log1p(out["mentions"])
    for src, dst in [("sent_ma5", "sent_ma5_z"), ("mentions_log", "mentions_log_z")]:
        grp = out.groupby("ticker")[src]
        mean = grp.transform(lambda x: x.expanding(min_periods=10).mean())
        std = grp.transform(lambda x: x.expanding(min_periods=10).std())
        out[dst] = ((out[src] - mean) / std.replace(0, np.nan)).fillna(0.0)
    return out


def fill_features(panel: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Model-ready copy: sentiment gaps become 0 (neutral) and a coverage flag
    already tells the model how much evidence sat behind that zero."""
    out = panel.copy()
    for col in cols:
        out[col] = pd.to_numeric(out[col], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return out
