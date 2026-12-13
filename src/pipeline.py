"""End-to-end pipeline: ingest -> sentiment -> features -> model -> report.

    python -m src.pipeline --mode mock

Everything it writes lands under ``reports/`` and ``data/processed/``.
"""
from __future__ import annotations

import argparse
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config, load_config, resolve_mode
from .features import (
    PRICE_FEATURES,
    SENTIMENT_FEATURES,
    add_standardised_features,
    build_panel,
    news_to_frame,
    posts_to_frame,
)
from .ingestion import get_source
from .model import fit_and_predict_next, run_ablation, walk_forward
from .news.exa import ExaNews
from .prices import load_prices
from .report import build_report
from .utils import (get_logger, iso_z, naive_date, repo_path, setup_logging,
                    to_utc, write_json, write_jsonl)

log = get_logger("pipeline")

ALL_FEATURES = PRICE_FEATURES + SENTIMENT_FEATURES


def _load_dotenv(path: Path) -> None:
    """Minimal .env reader: no python-dotenv dependency, no shell sourcing."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key and value and key not in os.environ:
            os.environ[key] = value


def _window(cfg: Config, mode: str, price_frames: dict[str, pd.DataFrame]) -> tuple[datetime, datetime]:
    """(social_since, until). Mock mode anchors on the last cached bar so a run
    is reproducible; live mode anchors on now."""
    if mode == "mock":
        last_bar = max(px["date"].max() for px in price_frames.values()).to_pydatetime()
        until = last_bar.replace(tzinfo=timezone.utc) + timedelta(days=1)
        days = int(cfg.project.get("mock_window_days", 140))
        return until - timedelta(days=days), until
    until = datetime.now(timezone.utc)
    return until - timedelta(days=int(cfg.project["lookback_days"])), until


def run(config_path: str | None = None, mode: str | None = None,
        out_dir: str | Path = "reports", ablation: bool = True,
        log_level: str = "INFO") -> dict:
    setup_logging(log_level)
    _load_dotenv(repo_path(".env"))
    cfg = load_config(config_path)
    mode = resolve_mode(mode)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if mode == "live":
        missing = [k for k in ("APIFY_TOKEN", "EXA_API_KEY") if not os.environ.get(k, "").strip()]
        if missing:
            raise RuntimeError(
                "live mode needs " + ", ".join(missing) + " in the environment. "
                "Copy .env.example to .env and add your own keys, or run with --mode mock."
            )
    log.info("mode=%s exchanges=%s", mode, list(cfg.exchanges))
    if mode == "live":
        log.warning("LIVE MODE: this calls real Apify actors and the Exa API on your own keys. "
                    "Nothing is cached unless you keep data/processed/.")

    assets = cfg.assets()
    tickers = [a.ticker for _, a in assets]
    name_of = {a.ticker: a.name for _, a in assets}
    exchange_of = {a.ticker: ex.id for ex, a in assets}

    # ---- prices ----------------------------------------------------------
    price_end = datetime.now(timezone.utc) if mode == "live" else None
    price_start = (price_end or datetime(2026, 12, 11, tzinfo=timezone.utc)) - timedelta(
        days=int(cfg.project["history_days"]))
    price_frames = load_prices(tickers, mode=mode, start=price_start, end=price_end)
    social_since, until = _window(cfg, mode, price_frames)
    log.info("social window %s .. %s", iso_z(social_since), iso_z(until))

    # ---- social ----------------------------------------------------------
    all_posts = []
    for exchange_id, ex in cfg.exchanges.items():
        for source_cfg in cfg.sources_for(exchange_id):
            adapter = get_source(source_cfg, mode=mode, token=os.environ.get("APIFY_TOKEN"))
            all_posts.extend(adapter.fetch(ex.assets, social_since, until))
    if not all_posts:
        raise RuntimeError("no posts ingested - check the source config and the window")
    post_df = posts_to_frame(all_posts, cfg.sentiment)
    log.info("posts=%d tickers=%d sources=%d", len(post_df), post_df["ticker"].nunique(),
             post_df["source"].nunique())

    # ---- news ------------------------------------------------------------
    exa = ExaNews(cfg, mode=mode, api_key=os.environ.get("EXA_API_KEY"))
    news_items = exa.fetch([a for _, a in assets], social_since, until)
    news_df = news_to_frame(news_items)

    # ---- features --------------------------------------------------------
    bundle = build_panel(price_frames, post_df, news_df, cfg.sentiment)
    panel = add_standardised_features(bundle.panel)
    log.info("panel rows=%d tickers=%d dates=%d", len(panel), panel["ticker"].nunique(),
             panel["date"].nunique())

    # ---- model -----------------------------------------------------------
    validation = walk_forward(
        panel, ALL_FEATURES,
        alpha=cfg.model.get("alpha", 1.0),
        n_folds=cfg.model.get("n_folds", 5),
        test_days_per_fold=cfg.model.get("test_days_per_fold", 20),
        min_train_rows=cfg.model.get("min_train_rows", 120),
    )
    ablation_results = run_ablation(panel, cfg.model) if ablation else {}
    latest, coefficients = fit_and_predict_next(panel, ALL_FEATURES, cfg.model.get("alpha", 1.0))

    # ---- part 2: per-ticker snapshot ------------------------------------
    snapshot_since = until - timedelta(days=int(cfg.project["lookback_days"]))
    snap = post_df[post_df["date"] >= naive_date(snapshot_since)]
    rows = []
    for ticker in tickers:
        t_posts = snap[snap["ticker"] == ticker]
        t_latest = latest[latest["ticker"] == ticker].iloc[0]
        mentions = int(len(t_posts))
        sent = float(t_posts["sentiment"].mean()) if mentions else 0.0
        weighted = (float((t_posts["sentiment"] * (1 + 0.5 * np.log1p(t_posts["followers"]))).mean())
                    if mentions else 0.0)
        pred_ret = float(t_latest["pred_ret"])
        threshold = float(cfg.model.get("direction_threshold", 0.0015))
        conviction = float(cfg.model.get("position_conviction", 0.004))
        direction = "up" if pred_ret > threshold else ("down" if pred_ret < -threshold else "flat")
        if direction == "up" and pred_ret >= conviction:
            position = "long"
        elif direction == "down" and pred_ret <= -conviction:
            position = "short"
        else:
            position = "flat"
        rows.append({
            "ticker": ticker,
            "asset_name": name_of[ticker],
            "exchange": exchange_of[ticker],
            "as_of": str(pd.Timestamp(t_latest["date"]).date()),
            "current_price": round(float(t_latest["close"]), 2),
            "predicted_next_close": round(float(t_latest["pred_close"]), 2),
            "expected_change_pct": round(pred_ret * 100, 2),
            "direction": direction,
            "position_recommendation": position,
            "sentiment_score": round(sent, 4),
            "sentiment_label": "bullish" if sent >= 0.15 else ("bearish" if sent <= -0.15 else "neutral"),
            "sentiment_weighted": round(weighted, 4),
            "mentions_10d": mentions,
            "news_items_10d": int((news_df[(news_df["ticker"] == ticker) &
                                           (news_df["date"] >= naive_date(snapshot_since))].shape[0])
                                  if not news_df.empty else 0),
            "support_20d": round(float(t_latest["support_20d"]), 2),
            "resistance_20d": round(float(t_latest["resistance_20d"]), 2),
        })
    summary = pd.DataFrame(rows).sort_values(["exchange", "mentions_10d"], ascending=[True, False])

    # ---- artefacts -------------------------------------------------------
    processed = repo_path("data", "processed")
    write_jsonl(processed / "posts.jsonl", post_df.to_dict("records"))
    if not news_df.empty:
        write_jsonl(processed / "news.jsonl", news_df.to_dict("records"))
    panel.to_csv(processed / "panel.csv", index=False)
    summary.to_csv(out / "ticker_summary.csv", index=False)

    metrics = {
        "generated_at": iso_z(datetime.now(timezone.utc)),
        "mode": mode,
        "data": {
            "posts": int(len(post_df)),
            "news": int(len(news_df)),
            "panel_rows": int(len(panel)),
            "tickers": int(panel["ticker"].nunique()),
            "date_range": [str(panel["date"].min().date()), str(panel["date"].max().date())],
            "social_window": [iso_z(social_since), iso_z(until)],
        },
        "model": {"type": "Ridge", "alpha": cfg.model.get("alpha", 1.0),
                  "features": ALL_FEATURES, "target": "next_ret"},
        "validation": {
            "pooled": validation.pooled,
            "folds": [
                {"fold": f.fold, "train_rows": f.train_rows, "test_rows": f.test_rows,
                 "train": [f.train_start, f.train_end], "test": [f.test_start, f.test_end],
                 **f.metrics}
                for f in validation.folds
            ],
            "ablation": ablation_results,
        },
        "top_coefficients": dict(list(coefficients.items())[:12]),
    }
    write_json(out / "metrics.json", metrics)

    figures = build_report(
        summary=summary, post_df=post_df, news_df=news_df, panel=panel,
        validation=validation, ablation=ablation_results, metrics=metrics,
        cfg=cfg, out_dir=out, mode=mode,
    )

    print("\n=== n+1 forecast (as of", str(panel['date'].max().date()), ") ===")
    print(summary[["ticker", "current_price", "predicted_next_close", "expected_change_pct",
                   "direction", "position_recommendation", "sentiment_label", "mentions_10d"]]
          .to_string(index=False))
    print("\n=== out-of-sample (pooled, %d folds) ===" % len(validation.folds))
    for k, v in validation.pooled.items():
        print(f"  {k:<26} {v:.4f}")
    if ablation_results:
        print("\n=== ablation (direction accuracy / IC) ===")
        for name, m in ablation_results.items():
            print(f"  {name:<15} dir={m.get('direction_accuracy', float('nan')):.3f} "
                  f"ic={m.get('ic_spearman', float('nan')):.3f} rmse={m.get('rmse_ret', float('nan')):.5f}")
    print("\nartefacts:", out.resolve())

    return {"summary": summary, "metrics": metrics, "figures": figures,
            "validation": validation, "ablation": ablation_results}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="HengSeng sentiment -> n+1 price pipeline")
    ap.add_argument("--mode", choices=["mock", "live"], default=None,
                    help="mock (cached sample, default) or live (needs your own keys)")
    ap.add_argument("--config", default=None, help="path to config.yaml")
    ap.add_argument("--out", default="reports", help="output directory")
    ap.add_argument("--no-ablation", action="store_true", help="skip the 3-way feature ablation")
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args(argv)
    run(config_path=args.config, mode=args.mode, out_dir=args.out,
        ablation=not args.no_ablation, log_level=args.log_level)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
