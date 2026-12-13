"""Naver Finance discussion board (KR) - primary Korean social source."""
from __future__ import annotations

from ..config import Asset
from . import _register
from .base import ApifySource


@_register
class NaverFinanceSource(ApifySource):
    SOURCE_ID = "naver_finance"
    FIELD_MAP = {
        "post_id": ("id", "postId", "articleId"),
        "created_at": ("writeDate", "createdAt", "date"),
        "text": ("content", "body"),
        "author": ("writerId", "author"),
        "author_followers": ("writerFanCount", "authorFollowerCount"),
        "likes": ("likeCount", "recommendCount"),
        "comments": ("commentCount", "replyCount"),
        "shares": ("shareCount",),
        "url": ("url",),
    }

    def build_actor_input(self, assets: list[Asset], since, until, limit) -> dict:
        return {
            "boardUrls": [
                {"url": f"https://finance.naver.com/item/board.naver?code={a.ticker.split('.')[0]}", "ticker": a.ticker}
                for a in assets
            ],
            "since": since.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "until": until.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "maxItems": limit or 1000,
        }
