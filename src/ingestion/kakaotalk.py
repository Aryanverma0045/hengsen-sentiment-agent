"""KakaoTalk open chat (KR). Implemented but not enabled by default.

Open-chat scraping needs an authenticated Kakao session, so this adapter is
kept as a stub with a documented input contract rather than a working actor.
"""
from __future__ import annotations

from ..config import Asset
from . import _register
from .base import ApifySource


@_register
class KakaoTalkSource(ApifySource):
    SOURCE_ID = "kakaotalk"
    FIELD_MAP = {
        "post_id": ("messageId", "id"),
        "created_at": ("sentAt", "createdAt"),
        "text": ("text", "message"),
        "author": ("sender", "senderId"),
        "author_followers": ("senderFollowerCount",),
        "likes": ("likeCount",),
        "comments": ("replyCount",),
        "shares": ("shareCount",),
        "url": ("url",),
    }

    def build_actor_input(self, assets: list[Asset], since, until, limit) -> dict:
        return {
            "roomIds": ["REPLACE_WITH_OPEN_CHAT_ROOM_IDS"],
            "keywords": [kw for a in assets for kw in a.keywords],
            "since": since.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "until": until.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "maxItems": limit or 1000,
        }
