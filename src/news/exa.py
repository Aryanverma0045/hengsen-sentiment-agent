"""Exa news ingestion, with the same mock / live split as the social sources."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any

from ..config import Asset, Config
from ..utils import get_logger, read_jsonl, repo_path, to_utc

log = get_logger("news.exa")


class NewsError(RuntimeError):
    pass


@dataclass
class NewsItem:
    news_id: str
    ticker: str
    title: str
    published_at: str  # ISO-8601 UTC
    source: str
    url: str
    text: str
    score: float = 0.0
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    def to_dict(self, include_raw: bool = False) -> dict[str, Any]:
        d = asdict(self)
        if not include_raw:
            d.pop("raw", None)
        return d


class ExaNews:
    def __init__(self, config: Config, mode: str = "mock", api_key: str | None = None):
        self.cfg = config.news
        self.mode = mode
        self.api_key = api_key

    def fetch(self, assets: list[Asset], since: datetime, until: datetime) -> list[NewsItem]:
        items = self._fetch_mock(since, until) if self.mode == "mock" else self._fetch_live(assets, since, until)
        wanted = {a.ticker for a in assets}
        items = [i for i in items if i.ticker in wanted]
        items.sort(key=lambda i: i.published_at)
        log.info("exa %-5s items=%d tickers=%d", self.mode, len(items), len({i.ticker for i in items}))
        return items

    # -- mock ---------------------------------------------------------------
    def _fetch_mock(self, since: datetime, until: datetime) -> list[NewsItem]:
        path = repo_path(self.cfg["mock_file"])
        if not path.exists():
            raise NewsError(f"Missing cached Exa sample at {self.cfg['mock_file']}")
        out = []
        for row in read_jsonl(path):
            ts = to_utc(row["published_at"])
            if not (since <= ts <= until):
                continue
            out.append(
                NewsItem(
                    news_id=row.get("id") or f"exa-{abs(hash(row['title'])) % 10**12}",
                    ticker=row["ticker"],
                    title=row.get("title", ""),
                    published_at=ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    source=row.get("source", ""),
                    url=row.get("url", ""),
                    text=row.get("text", "") or row.get("title", ""),
                    score=float(row.get("score", 0.0)),
                    raw=row,
                )
            )
        return out

    # -- live ---------------------------------------------------------------
    def _fetch_live(self, assets: list[Asset], since: datetime, until: datetime) -> list[NewsItem]:
        if not self.api_key:
            raise NewsError(
                "EXA_API_KEY is not set. Live news needs your own Exa key; "
                "run with --mode mock to use the cached sample."
            )
        import requests

        out: list[NewsItem] = []
        for asset in assets:
            query = self.cfg["query_template"].format(name=asset.name, ticker=asset.ticker)
            payload = {
                "query": query,
                "numResults": int(self.cfg["num_results_per_ticker"]),
                "startPublishedDate": since.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "endPublishedDate": until.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "category": "news",
                "contents": {"text": {"maxCharacters": 1200}},
            }
            resp = requests.post(
                self.cfg["endpoint"],
                headers={"x-api-key": self.api_key, "Content-Type": "application/json"},
                data=json.dumps(payload),
                timeout=60,
            )
            if resp.status_code >= 400:
                raise NewsError(f"Exa request for {asset.ticker} failed: HTTP {resp.status_code} {resp.text[:300]}")
            for rank, row in enumerate(resp.json().get("results", [])):
                published = row.get("publishedDate") or row.get("published_date")
                if not published:
                    continue
                text = row.get("text") or row.get("summary") or row.get("title", "")
                out.append(
                    NewsItem(
                        news_id=row.get("id") or f"exa-{asset.ticker}-{rank}",
                        ticker=asset.ticker,
                        title=row.get("title", ""),
                        published_at=to_utc(published).strftime("%Y-%m-%dT%H:%M:%SZ"),
                        source=(row.get("author") or "exa"),
                        url=row.get("url", ""),
                        text=text,
                        raw=row,
                    )
                )
        return out
