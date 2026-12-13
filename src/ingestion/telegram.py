"""Telegram public channels (HK). Implemented but not enabled by default."""
from __future__ import annotations

from ..config import Asset
from . import _register
from .base import ApifySource


@_register
class TelegramSource(ApifySource):
    SOURCE_ID = "telegram"
    FIELD_MAP = {
        "post_id": ("messageId", "id"),
        "created_at": ("date", "createdAt"),
        "text": ("text", "message"),
        "author": ("channel.username", "channelName", "senderId"),
        "author_followers": ("channel.participantsCount",),
        "likes": ("reactions.total", "reactionCount"),
        "comments": ("commentsCount", "replyCount"),
        "shares": ("forwards", "views"),
        "url": ("url",),
    }

    def build_actor_input(self, assets: list[Asset], since, until, limit) -> dict:
        return {
            "channels": ["REPLACE_WITH_PUBLIC_HK_FINANCE_CHANNELS"],
            "keywords": [kw for a in assets for kw in a.keywords],
            "since": since.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "until": until.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "maxItems": limit or 1000,
        }
