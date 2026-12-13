"""AAStocks (HK) - second Hong Kong social source (forum + comment stream)."""
from __future__ import annotations

from ..config import Asset
from . import _register
from .base import ApifySource


@_register
class AAStocksSource(ApifySource):
    SOURCE_ID = "aastocks"
    FIELD_MAP = {
        "post_id": ("articleId", "commentId", "id"),
        "created_at": ("publishTime", "createdAt", "date"),
        "text": ("content", "body"),
        "author": ("author", "nickname"),
        "author_followers": ("authorFollowerCount",),
        "likes": ("likeCount", "goodCount"),
        "comments": ("commentCount", "replyCount"),
        "shares": ("shareCount",),
        "url": ("url", "link"),
    }

    def build_actor_input(self, assets: list[Asset], since, until, limit) -> dict:
        return {
            "startUrls": [
                {"url": f"http://www.aastocks.com/en/stocks/analysis/company-fundamental/basic-information?symbol={a.ticker.split('.')[0]}"}
                for a in assets
            ],
            "keywords": [kw for a in assets for kw in a.keywords],
            "since": since.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "until": until.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "maxItems": limit or 1000,
        }
