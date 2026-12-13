"""LIHKG (HK) - one of the two Hong Kong social sources.

LIHKG has no follower graph; author reach is approximated by the thread's
reply count, so ``author_followers`` stays 0 for this source and the feature
layer falls back to raw engagement. Documented in README (data limits).
"""
from __future__ import annotations

from ..config import Asset
from . import _register
from .base import ApifySource


@_register
class LihkgSource(ApifySource):
    SOURCE_ID = "lihkg"
    FIELD_MAP = {
        "post_id": ("postId", "threadId", "id"),
        "created_at": ("createTime", "createdAt", "date"),
        "text": ("content", "message"),
        "author": ("author.nickname", "authorName", "nickname"),
        "author_followers": ("author.followerCount",),
        "likes": ("likeCount", "positiveCount"),
        "comments": ("replyCount", "commentCount"),
        "shares": ("shareCount",),
        "url": ("url", "threadUrl"),
    }

    def build_actor_input(self, assets: list[Asset], since, until, limit) -> dict:
        return {
            "mode": "search",
            "searchTerms": [kw for a in assets for kw in ([a.name] + a.keywords)],
            "startUrls": [{"url": f"https://lihkg.com/search?q={a.keywords[0]}"} for a in assets],
            "since": since.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "until": until.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "maxItems": limit or 1000,
        }
