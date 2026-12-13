"""Source adapters. One module per platform named in the brief."""
from .base import ApifySource, Post, SourceError, get_source, match_asset

# populated below by the individual adapters
ADAPTERS: dict[str, type[ApifySource]] = {}


def _register(cls):
    ADAPTERS[cls.SOURCE_ID] = cls
    return cls


from . import (  # noqa: E402  (import order matters: adapters register themselves)
    aastocks,
    blind,
    daum_finance,
    etnet,
    futu,
    kakaotalk,
    lihkg,
    naver_finance,
    telegram,
)

__all__ = [
    "ApifySource",
    "Post",
    "SourceError",
    "get_source",
    "match_asset",
    "ADAPTERS",
]
