"""Futu / Moomoo community (HK). Implemented but not enabled by default."""
from __future__ import annotations

from ..config import Asset
from . import _register
from .base import ApifySource


@_register
class FutuSource(ApifySource):
    SOURCE_ID = "futu"
    FIELD_MAP = {
        "post_id": ("postId", "id"),
        "created_at": ("createTime", "createdAt"),
        "text": ("content", "text"),
        "author": ("userName", "author"),
        "author_followers": ("followerCount",),
        "likes": ("likeCount",),
        "comments": ("commentCount",),
        "shares": ("shareCount",),
        "url": ("url",),
    }

    def build_actor_input(self, assets: list[Asset], since, until, limit) -> dict:
        return {
            "communityUrls": [{"url": "https://www.futunn.com/stock/" + a.ticker.split(".")[0]} for a in assets],
            "keywords": [kw for a in assets for kw in a.keywords],
            "since": since.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "until": until.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "maxItems": limit or 1000,
        }
