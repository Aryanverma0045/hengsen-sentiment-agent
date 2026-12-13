"""Shared ingestion machinery for every social source.

Two execution paths live here and nowhere else:

* ``mock``  - reads a cached dataset from ``data/sample/``. The cached rows keep
  the raw shape the actor returns, so the normalisation code is exercised on
  every run. This is what makes the repo runnable with no accounts and no keys.
* ``live``  - calls the configured Apify actor synchronously through
  ``run-sync-get-dataset-items`` and normalises the same way.

A source adapter only declares three things: its actor input builder, the raw
field mapping, and (optionally) a text post-processor. Everything else -
filtering, dedupe, UTC handling, ticker attribution - is shared, so adding a
new source is ~20 lines.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

from ..config import Asset, Source
from ..utils import get_logger, read_jsonl, repo_path, to_utc

log = get_logger("ingestion")

APIFY_RUN_SYNC = "https://api.apify.com/v2/acts/{actor}/run-sync-get-dataset-items"


class SourceError(RuntimeError):
    """Raised when a source cannot produce data in the current mode."""


@dataclass
class Post:
    """Normalised social post. One row per post, one ticker attribution."""

    post_id: str
    source: str
    exchange: str
    ticker: str
    created_at: str  # ISO-8601, always UTC ("...Z")
    text: str
    author: str = ""
    author_followers: int = 0
    likes: int = 0
    comments: int = 0
    shares: int = 0
    url: str = ""
    lang: str = ""
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    def to_dict(self, include_raw: bool = False) -> dict[str, Any]:
        d = asdict(self)
        if not include_raw:
            d.pop("raw", None)
        return d


def _dig(raw: dict[str, Any], path: str) -> Any:
    cur: Any = raw
    for part in path.split("."):
        if isinstance(cur, dict):
            cur = cur.get(part)
        elif isinstance(cur, list) and part.isdigit() and int(part) < len(cur):
            cur = cur[int(part)]
        else:
            return None
    return cur


def safe_int(value: Any) -> int:
    if value is None or value == "":
        return 0
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return int(value)
    text = str(value).strip().replace(",", "")
    mult = 1
    if text and text[-1] in "kK":
        mult, text = 1000, text[:-1]
    elif text and text[-1] in "mM":
        mult, text = 1_000_000, text[:-1]
    try:
        return int(float(text) * mult)
    except ValueError:
        return 0


def match_asset(text: str, assets: Iterable[Asset]) -> str | None:
    """Attribute a post to a ticker via cashtags, codes and name keywords.

    Deliberately simple and auditable: first match wins, longest keyword first
    so '삼성전자' beats '삼성'. Posts matching nothing are dropped (counted in
    the run log) rather than guessed onto an asset.
    """
    haystack = text.lower()
    candidates: list[tuple[int, str]] = []
    for asset in assets:
        keys = list(asset.keywords) + [asset.ticker.split(".")[0]]
        for kw in keys:
            kw_l = kw.lower().strip()
            if kw_l and kw_l in haystack:
                candidates.append((len(kw_l), asset.ticker))
    if not candidates:
        return None
    candidates.sort(reverse=True)
    return candidates[0][1]


class ApifySource:
    """Base adapter. Subclasses set SOURCE_ID / FIELD_MAP / build_actor_input."""

    SOURCE_ID = "base"
    # canonical field -> candidate raw paths, tried in order
    FIELD_MAP: dict[str, tuple[str, ...]] = {
        "post_id": ("post_id", "postId", "id"),
        "created_at": ("created_at", "createdAt", "createTime", "timestamp", "date"),
        "text": ("text", "content", "body", "message"),
        "author": ("author", "authorName", "user", "username", "nickname"),
        "author_followers": ("author_followers", "followerCount", "author.followerCount", "followers"),
        "likes": ("likes", "likeCount", "like_count", "upvotes"),
        "comments": ("comments", "commentCount", "replyCount", "replies"),
        "shares": ("shares", "shareCount", "forwardCount", "views"),
        "url": ("url", "postUrl", "link"),
    }

    def __init__(self, source: Source, mode: str = "mock", token: str | None = None):
        self.source = source
        self.mode = mode
        self.token = token

    # -- public API ---------------------------------------------------------
    def fetch(
        self,
        assets: list[Asset],
        since: datetime,
        until: datetime,
        limit: int | None = None,
    ) -> list[Post]:
        if self.mode == "mock":
            raws = self._load_mock(since, until)
        else:
            raws = self._run_actor(assets, since, until, limit)
        posts, dropped = self.normalise_all(raws, assets)
        log.info(
            "%-14s %-5s raw=%-5d posts=%-5d unattributed=%d",
            self.SOURCE_ID, self.mode, len(raws), len(posts), dropped,
        )
        return posts

    # -- normalisation ------------------------------------------------------
    def normalise_all(self, raws: list[dict], assets: list[Asset]) -> tuple[list[Post], int]:
        seen: set[str] = set()
        out: list[Post] = []
        dropped = 0
        for raw in raws:
            post = self.normalise(raw, assets)
            if post is None:
                dropped += 1
                continue
            key = post.post_id
            if key in seen:
                continue
            seen.add(key)
            out.append(post)
        out.sort(key=lambda p: p.created_at)
        return out, dropped

    def normalise(self, raw: dict[str, Any], assets: list[Asset]) -> Post | None:
        text = self.extract_text(raw)
        if not text or len(text.strip()) < 2:
            return None
        ticker = match_asset(text, assets)
        if ticker is None:
            return None
        created = self._pick(raw, "created_at")
        if created in (None, ""):
            return None
        try:
            created_at = to_utc(created if isinstance(created, datetime) else str(created))
        except (ValueError, TypeError):
            return None
        post_id = self._pick(raw, "post_id") or ""
        return Post(
            post_id=str(post_id) or f"{self.SOURCE_ID}-{abs(hash(text)) % 10**12}",
            source=self.SOURCE_ID,
            exchange=self.source.exchange,
            ticker=ticker,
            created_at=created_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
            text=text.strip(),
            author=str(self._pick(raw, "author") or ""),
            author_followers=safe_int(self._pick(raw, "author_followers")),
            likes=safe_int(self._pick(raw, "likes")),
            comments=safe_int(self._pick(raw, "comments")),
            shares=safe_int(self._pick(raw, "shares")),
            url=str(self._pick(raw, "url") or ""),
            lang=self.source.lang,
            raw=raw,
        )

    def extract_text(self, raw: dict[str, Any]) -> str:
        title = raw.get("title") or raw.get("subject") or ""
        body = self._pick(raw, "text") or ""
        return f"{title} {body}".strip() if title and title != body else str(body)

    def _pick(self, raw: dict[str, Any], canonical: str) -> Any:
        for path in self.FIELD_MAP.get(canonical, ()):
            value = _dig(raw, path)
            if value not in (None, ""):
                return value
        return None

    # -- mock path ----------------------------------------------------------
    def _load_mock(self, since: datetime, until: datetime) -> list[dict]:
        path = repo_path(self.source.mock_file)
        if not path.exists():
            raise SourceError(
                f"No cached sample for source '{self.SOURCE_ID}' at {self.source.mock_file}. "
                "The sample dataset covers the two sources enabled per exchange "
                "(lihkg, aastocks, naver_finance, blind). Enable it only in live mode, "
                "or add a cached dataset in the actor's output shape."
            )
        rows = read_jsonl(path)
        kept = []
        for row in rows:
            created = self._pick(row, "created_at")
            if not created:
                continue
            try:
                ts = to_utc(str(created))
            except (ValueError, TypeError):
                continue
            if since <= ts <= until:
                kept.append(row)
        return kept

    # -- live path ----------------------------------------------------------
    def build_actor_input(self, assets: list[Asset], since: datetime, until: datetime, limit: int | None) -> dict:
        return {
            "searchTerms": [kw for a in assets for kw in ([a.name] + a.keywords)],
            "since": since.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "until": until.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "maxItems": limit or 1000,
        }

    def _run_actor(
        self, assets: list[Asset], since: datetime, until: datetime, limit: int | None
    ) -> list[dict]:
        if not self.source.actor_configured:
            raise SourceError(
                f"Source '{self.SOURCE_ID}' has no actor configured. Set APIFY_ACTOR_"
                f"{self.SOURCE_ID.upper()} (or edit config/config.yaml) with an actor ID you "
                f"are entitled to use. Hint: {self.source.actor_hint}"
            )
        if not self.token:
            raise SourceError("APIFY_TOKEN is not set; live scraping needs your own Apify token.")
        import requests  # local import keeps mock mode dependency-light

        url = APIFY_RUN_SYNC.format(actor=self.source.actor_id)
        payload = self.build_actor_input(assets, since, until, limit)
        log.info("POST %s (input keys: %s)", url, sorted(payload))
        resp = requests.post(url, params={"token": self.token}, json=payload, timeout=300)
        if resp.status_code >= 400:
            raise SourceError(
                f"Apify actor {self.source.actor_id} for '{self.SOURCE_ID}' failed: "
                f"HTTP {resp.status_code} {resp.text[:300]}"
            )
        data = resp.json()
        if not isinstance(data, list):
            raise SourceError(f"Unexpected actor output for '{self.SOURCE_ID}': {type(data).__name__}")
        return data


def get_source(source: Source, mode: str, token: str | None = None) -> ApifySource:
    from . import ADAPTERS

    cls = ADAPTERS.get(source.id, ApifySource)
    return cls(source=source, mode=mode, token=token)
