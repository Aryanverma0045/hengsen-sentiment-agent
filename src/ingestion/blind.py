"""Blind (KR) - second Korean social source (anonymous workplace app)."""
from __future__ import annotations

from ..config import Asset
from . import _register
from .base import ApifySource


@_register
class BlindSource(ApifySource):
    SOURCE_ID = "blind"
    FIELD_MAP = {
        "post_id": ("postId", "id"),
        "created_at": ("createdAt", "created_at", "date"),
        "text": ("content", "body"),
        "author": ("authorName", "author"),
        "author_followers": ("authorFollowerCount",),
        "likes": ("likeCount", "upvoteCount"),
        "comments": ("commentCount", "replyCount"),
        "shares": ("shareCount",),
        "url": ("url", "postUrl"),
    }

    def build_actor_input(self, assets: list[Asset], since, until, limit) -> dict:
        return {
            "searchKeywords": [kw for a in assets for kw in a.keywords],
            "channels": ["stocks", "corp"],
            "since": since.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "until": until.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "maxItems": limit or 1000,
        }
