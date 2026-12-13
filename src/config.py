"""Configuration loading.

The YAML file is the single source of truth for which exchanges, assets and
sources the pipeline runs. Environment variables may override the Apify actor
IDs and provide API tokens; nothing secret ever lives in the YAML.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .utils import repo_path

DEFAULT_CONFIG = repo_path("config", "config.yaml")


@dataclass
class Asset:
    ticker: str
    name: str
    keywords: list[str] = field(default_factory=list)


@dataclass
class Source:
    id: str
    label: str
    kind: str
    exchange: str
    enabled: bool
    apify_actor: str
    actor_hint: str
    mock_file: str
    lang: str
    engagement_fields: list[str] = field(default_factory=list)

    @property
    def actor_id(self) -> str:
        """Env override wins, so a user can wire their own actor without editing YAML."""
        env_key = f"APIFY_ACTOR_{self.id.upper()}"
        return os.environ.get(env_key) or self.apify_actor

    @property
    def actor_configured(self) -> bool:
        actor = self.actor_id or ""
        return bool(actor) and not actor.startswith("REPLACE_WITH")


@dataclass
class Exchange:
    id: str
    label: str
    currency: str
    sources: list[str]
    assets: list[Asset]


@dataclass
class Config:
    raw: dict[str, Any]
    sources: dict[str, Source]
    exchanges: dict[str, Exchange]
    project: dict[str, Any]
    model: dict[str, Any]
    sentiment: dict[str, Any]
    report: dict[str, Any]
    news: dict[str, Any]

    def assets(self) -> list[tuple[Exchange, Asset]]:
        out = []
        for ex in self.exchanges.values():
            for asset in ex.assets:
                out.append((ex, asset))
        return out

    def sources_for(self, exchange_id: str) -> list[Source]:
        ex = self.exchanges[exchange_id]
        return [self.sources[s] for s in ex.sources if self.sources[s].enabled]


def load_config(path: str | Path | None = None) -> Config:
    cfg_path = Path(path) if path else DEFAULT_CONFIG
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    sources = {sid: Source(id=sid, **spec) for sid, spec in raw["sources"].items()}
    exchanges = {
        eid: Exchange(
            id=eid,
            label=spec["label"],
            currency=spec["currency"],
            sources=list(spec["sources"]),
            assets=[Asset(**a) for a in spec["assets"]],
        )
        for eid, spec in raw["exchanges"].items()
    }
    return Config(
        raw=raw,
        sources=sources,
        exchanges=exchanges,
        project=raw["project"],
        model=raw["model"],
        sentiment=raw["sentiment"],
        report=raw["report"],
        news=raw["news"],
    )


def resolve_mode(cli_mode: str | None = None) -> str:
    """mock | live. Explicit flag > env var > config default."""
    if cli_mode:
        mode = cli_mode.lower()
    else:
        mode = os.environ.get("HSA_MODE") or "mock"
    if mode not in {"mock", "live"}:
        raise ValueError(f"unknown mode {mode!r}: use 'mock' or 'live'")
    return mode


def require_env(name: str, purpose: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(
            f"{name} is not set. It is required for {purpose} in live mode. "
            "Copy .env.example to .env and add your own key, or run with --mode mock."
        )
    return value
