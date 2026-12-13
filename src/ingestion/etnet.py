"""ETNet (HK) news/forum. Implemented but not enabled by default."""
from __future__ import annotations

from ..config import Asset
from . import _register
from .base import ApifySource


@_register
class EtnetSource(ApifySource):
    SOURCE_ID = "etnet"
    FIELD_MAP = {
        "post_id": ("newsId", "id"),
        "created_at": ("publishDate", "createdAt"),
        "text": ("body", "content"),
        "author": ("author", "source"),
        "author_followers": ("authorFollowerCount",),
        "likes": ("likeCount",),
        "comments": ("commentCount",),
        "shares": ("shareCount",),
        "url": ("url",),
    }

    def build_actor_input(self, assets: list[Asset], since, until, limit) -> dict:
        return {
            "startUrls": [{"url": "https://www.etnet.com.hk/www/eng/stocks/realtime/quote_news.php"}],
            "keywords": [kw for a in assets for kw in a.keywords],
            "since": since.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "until": until.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "maxItems": limit or 1000,
        }
