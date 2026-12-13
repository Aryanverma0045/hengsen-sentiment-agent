"""Daum Finance (KR) discussion board. Implemented but not enabled by default."""
from __future__ import annotations

from ..config import Asset
from . import _register
from .base import ApifySource


@_register
class DaumFinanceSource(ApifySource):
    SOURCE_ID = "daum_finance"
    FIELD_MAP = {
        "post_id": ("id", "postId"),
        "created_at": ("createdAt", "date"),
        "text": ("content", "body"),
        "author": ("author", "nickname"),
        "author_followers": ("followerCount",),
        "likes": ("likeCount",),
        "comments": ("commentCount",),
        "shares": ("shareCount",),
        "url": ("url",),
    }

    def build_actor_input(self, assets: list[Asset], since, until, limit) -> dict:
        return {
            "startUrls": [{"url": "https://finance.daum.net/domestic/discussions"}],
            "keywords": [kw for a in assets for kw in a.keywords],
            "since": since.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "until": until.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "maxItems": limit or 1000,
        }
