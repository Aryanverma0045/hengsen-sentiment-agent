"""Visual report: charts + a self-contained HTML page.

Charts are the part of the brief that has to be read at a glance, so each one
answers exactly one question:

1. which tickers are being talked about, per exchange, split by source
2. how the crowd feels about each ticker, per exchange
3. does the out-of-sample forecast track reality
4. what the model expects for the next bar
5. is there any relationship between sentiment and the next-day return
"""
from __future__ import annotations

import html
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: no display needed on a server
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .config import Config  # noqa: E402
from .utils import get_logger, iso_z  # noqa: E402

log = get_logger("report")

plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 150,
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9,
    "figure.autolayout": False,
})


def _palette(cfg: Config) -> list[str]:
    return cfg.report.get("palette", ["#2E5EAA", "#C1553B", "#3E8E7E", "#B58B2A", "#6B5B95"])


def _save(fig, path: Path) -> str:
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path.name


def chart_mentions(post_df: pd.DataFrame, cfg: Config, out: Path) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    palette = _palette(cfg)
    for ax, (ex_id, ex) in zip(axes, cfg.exchanges.items()):
        sub = post_df[post_df["exchange"] == ex_id]
        if sub.empty:
            ax.set_visible(False)
            continue
        counts = sub.pivot_table(index="ticker", columns="source", values="post_id",
                                 aggfunc="count").fillna(0)
        counts["total"] = counts.sum(axis=1)
        counts = counts.sort_values("total", ascending=True).drop(columns="total")
        left = np.zeros(len(counts))
        for i, source in enumerate(counts.columns):
            ax.barh(counts.index, counts[source], left=left, color=palette[i % len(palette)],
                    label=source, height=0.6)
            left += counts[source].to_numpy()
        totals = counts.sum(axis=1).to_numpy()
        for y, total in enumerate(totals):
            ax.text(total + totals.max() * 0.02, y, f"{int(total)}", va="center",
                    fontsize=8, color="#444444")
        ax.set_xlim(0, totals.max() * 1.16)
        ax.set_title(f"{ex.label}: posts per ticker")
        ax.set_xlabel("posts in window")
        ax.legend(frameon=False, fontsize=8, loc="upper center",
                  bbox_to_anchor=(0.5, -0.20), ncol=2)
    fig.suptitle("Social mentions by ticker and source", fontsize=13, fontweight="bold", x=0.01, ha="left")
    return _save(fig, out / "figures" / "01_mentions_by_ticker.png")


def chart_sentiment(summary: pd.DataFrame, cfg: Config, out: Path) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, (ex_id, ex) in zip(axes, cfg.exchanges.items()):
        sub = summary[summary["exchange"] == ex_id].sort_values("sentiment_score")
        if sub.empty:
            ax.set_visible(False)
            continue
        colors = ["#3E8E7E" if v >= 0.15 else "#C1553B" if v <= -0.15 else "#9AA0A6"
                  for v in sub["sentiment_score"]]
        bars = ax.barh(sub["ticker"], sub["sentiment_score"], color=colors, height=0.6)
        for bar, mentions, label in zip(bars, sub["mentions_10d"], sub["sentiment_label"]):
            x = bar.get_width()
            ax.text(x + (0.015 if x >= 0 else -0.015), bar.get_y() + bar.get_height() / 2,
                    f"{label} · {int(mentions)} posts", va="center",
                    ha="left" if x >= 0 else "right", fontsize=8, color="#333333")
        ax.axvline(0, color="#333333", linewidth=0.8)
        lim = max(0.45, min(1.0, float(sub["sentiment_score"].abs().max()) * 2.1))
        ax.set_xlim(-lim, lim)
        ax.set_title(f"{ex.label}: mean sentiment (last {int(cfg.project['lookback_days'])} days)")
        ax.set_xlabel("sentiment score (-1 bearish .. +1 bullish)")
    fig.suptitle("Crowd sentiment by ticker", fontsize=13, fontweight="bold", x=0.01, ha="left")
    return _save(fig, out / "figures" / "02_sentiment_by_ticker.png")


def chart_oos(validation, cfg: Config, out: Path) -> str:
    oos = validation.oos
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))
    if oos.empty:
        ax1.set_visible(False)
        ax2.set_visible(False)
        return _save(fig, out / "figures" / "03_oos_predicted_vs_actual.png")

    palette = _palette(cfg)
    ax1.scatter(oos["pred_ret"] * 100, oos["next_ret"] * 100, s=8, alpha=0.45,
                color=palette[0], edgecolors="none")
    lim = float(np.nanpercentile(np.abs(oos["next_ret"] * 100), 99))
    lim = max(lim, float(np.nanpercentile(np.abs(oos["pred_ret"] * 100), 99)), 1.0)
    ax1.plot([-lim, lim], [-lim, lim], color="#9AA0A6", linewidth=1, linestyle="--")
    ax1.set_xlim(-lim, lim)
    ax1.set_ylim(-lim, lim)
    m = validation.pooled
    ax1.set_title("Out-of-sample: predicted vs realised next-day return")
    ax1.set_xlabel("predicted return (%)")
    ax1.set_ylabel("realised return (%)")
    ax1.text(0.02, 0.97,
             f"n={int(m.get('n', 0))}\ndirection accuracy={m.get('direction_accuracy', 0):.3f}\n"
             f"IC (Spearman)={m.get('ic_spearman', 0):.3f}\nRMSE={m.get('rmse_ret', 0):.5f}",
             transform=ax1.transAxes, va="top", fontsize=8,
             bbox=dict(boxstyle="round,pad=0.4", facecolor="#F4F6F8", edgecolor="#D0D4D9"))

    folds = validation.folds
    if folds:
        labels = [f"fold {f.fold}" for f in folds]
        acc = [f.metrics.get("direction_accuracy", np.nan) for f in folds]
        base = [f.metrics.get("direction_accuracy_naive", np.nan) for f in folds]
        x = np.arange(len(folds))
        w = 0.36
        ax2.bar(x - w / 2, acc, w, color=palette[0], label="model")
        ax2.bar(x + w / 2, base, w, color="#B8BEC4", label="momentum baseline")
        ax2.axhline(0.5, color="#333333", linewidth=0.8, linestyle="--")
        for xi, value in zip(x, acc):
            ax2.text(xi - w / 2, value + 0.004, f"{value:.2f}", ha="center", fontsize=8)
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels)
        lo = min(min(acc), min(base), 0.5) - 0.04
        hi = max(max(acc), max(base), 0.5) + 0.05
        ax2.set_ylim(max(0.0, lo), hi)
        ax2.set_ylabel("direction accuracy")
        ax2.set_title("Per-fold out-of-sample direction accuracy")
        ax2.legend(frameon=False, fontsize=8, loc="upper center",
                   bbox_to_anchor=(0.5, -0.12), ncol=2)
    else:
        ax2.set_visible(False)
    return _save(fig, out / "figures" / "03_oos_predicted_vs_actual.png")


def chart_forecast(summary: pd.DataFrame, out: Path) -> str:
    fig, ax = plt.subplots(figsize=(10, 4.4))
    sub = summary.sort_values("expected_change_pct")
    colors = ["#3E8E7E" if v > 0 else "#C1553B" for v in sub["expected_change_pct"]]
    ax.barh(sub["ticker"], sub["expected_change_pct"], color=colors, height=0.62)
    for y, (val, pos) in enumerate(zip(sub["expected_change_pct"], sub["position_recommendation"])):
        ax.text(val + (0.006 if val >= 0 else -0.006), y, f"{val:+.2f}% · {pos}",
                va="center", ha="left" if val >= 0 else "right", fontsize=8, color="#333333")
    ax.axvline(0, color="#333333", linewidth=0.8)
    span = max(abs(sub["expected_change_pct"]).max() * 1.45, 0.15)
    ax.set_xlim(-span, span)
    ax.set_title("Model expectation for the next close")
    ax.set_xlabel("expected change (%)")
    return _save(fig, out / "figures" / "04_next_day_forecast.png")


def chart_sentiment_vs_return(panel: pd.DataFrame, out: Path) -> str:
    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    data = panel.dropna(subset=["next_ret"])
    data = data[data["social_coverage"] > 0]
    ax.scatter(data["sent_ma5"], data["next_ret"] * 100, s=7, alpha=0.3, color="#2E5EAA",
               edgecolors="none", label=f"ticker-day with posts (n={len(data)})")
    if len(data) > 40:
        bins = pd.qcut(data["sent_ma5"], 8, duplicates="drop")
        grp = data.groupby(bins, observed=True).agg(x=("sent_ma5", "mean"), y=("next_ret", "mean"))
        ax.plot(grp["x"], grp["y"] * 100, color="#C1553B", marker="o", linewidth=1.6,
                label="octile mean")
    ax.axhline(0, color="#9AA0A6", linewidth=0.8)
    ax.axvline(0, color="#9AA0A6", linewidth=0.8)
    lo, hi = np.nanpercentile(data["next_ret"] * 100, [2, 98])
    ax.set_ylim(lo, hi)
    ax.set_xlabel("3-day mean sentiment at t (tickers with posts)")
    ax.set_ylabel("next-day return (%)")
    ax.set_title("Sentiment vs the return it is supposed to predict")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    return _save(fig, out / "figures" / "05_sentiment_vs_next_return.png")


def _table(df: pd.DataFrame, cols: list[str], headers: list[str] | None = None,
           classes: str = "data") -> str:
    headers = headers or cols
    head = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    body = []
    for _, row in df.iterrows():
        cells = "".join(f"<td>{html.escape(str(row[c]))}</td>" for c in cols)
        body.append(f"<tr>{cells}</tr>")
    return (f'<table class="{classes}"><thead><tr>{head}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table>')


def build_report(*, summary: pd.DataFrame, post_df: pd.DataFrame, news_df: pd.DataFrame,
                 panel: pd.DataFrame, validation, ablation: dict, metrics: dict,
                 cfg: Config, out_dir: Path, mode: str) -> list[str]:
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    figures = [
        chart_mentions(post_df, cfg, out_dir),
        chart_sentiment(summary, cfg, out_dir),
        chart_oos(validation, cfg, out_dir),
        chart_forecast(summary, out_dir),
        chart_sentiment_vs_return(panel, out_dir),
    ]
    log.info("figures written: %s", figures)

    pooled = validation.pooled
    ablation_rows = pd.DataFrame([
        {"feature set": k, "n": v.get("n", 0),
         "direction accuracy": round(v.get("direction_accuracy", float("nan")), 3),
         "IC (Spearman)": round(v.get("ic_spearman", float("nan")), 3),
         "RMSE (return)": round(v.get("rmse_ret", float("nan")), 5),
         "MAE (price, %)": round(v.get("mae_price_pct", float("nan")), 2)}
        for k, v in ablation.items()
    ]) if ablation else pd.DataFrame()

    key_rows = pd.DataFrame([
        {"metric": "out-of-sample rows", "value": int(pooled.get("n", 0))},
        {"metric": "direction accuracy", "value": f"{pooled.get('direction_accuracy', 0):.3f}"},
        {"metric": "direction accuracy, momentum baseline",
         "value": f"{pooled.get('direction_accuracy_naive', 0):.3f}"},
        {"metric": "information coefficient (Spearman)", "value": f"{pooled.get('ic_spearman', 0):.3f}"},
        {"metric": "RMSE, next-day return", "value": f"{pooled.get('rmse_ret', 0):.5f}"},
        {"metric": "RMSE, flat-forecast baseline", "value": f"{pooled.get('rmse_ret_naive', 0):.5f}"},
        {"metric": "MAE, next-day price (% of price)",
         "value": f"{pooled.get('mae_price_pct', 0):.2f}%"},
        {"metric": "MAE, price unchanged baseline (% of price)",
         "value": f"{pooled.get('mae_price_naive_pct', 0):.2f}%"},
        {"metric": "folds", "value": len(validation.folds)},
    ])

    cols = ["ticker", "asset_name", "current_price", "predicted_next_close",
            "expected_change_pct", "direction", "position_recommendation",
            "sentiment_score", "sentiment_label", "mentions_10d", "news_items_10d",
            "support_20d", "resistance_20d"]
    headers = ["Ticker", "Asset", "Price", "Pred. n+1", "Exp. %", "Direction",
               "Position", "Sentiment", "Label", "Mentions", "News", "Support", "Resistance"]

    sections = []
    for ex_id, ex in cfg.exchanges.items():
        sub = summary[summary["exchange"] == ex_id]
        sections.append(f"<h3>{html.escape(ex.label)} <span class='muted'>({ex.currency})</span></h3>"
                        + _table(sub, cols, headers))

    sources_used = ", ".join(sorted(post_df["source"].unique()))
    caveat = ("Mock mode: every number on this page comes from the synthetic cached sample in "
              "data/sample. No Apify actor and no Exa call was made. Treat the metrics as a check "
              "that the pipeline works, not as evidence of predictive skill on real markets."
              if mode == "mock" else
              "Live mode: data was fetched with the operator's own Apify/Exa credentials.")

    html_doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>HengSeng sentiment report - {html.escape(str(panel['date'].max().date()))}</title>
<style>
  :root {{ --ink:#1b1f23; --muted:#6a737d; --line:#e1e4e8; --accent:#2E5EAA; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:40px 48px 64px; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
         color:var(--ink); background:#fff; line-height:1.5; max-width:1180px; }}
  h1 {{ font-size:26px; margin:0 0 4px; letter-spacing:-0.01em; }}
  h2 {{ font-size:16px; margin:36px 0 10px; padding-bottom:6px; border-bottom:1px solid var(--line); }}
  h3 {{ font-size:13px; margin:22px 0 8px; color:var(--muted); text-transform:uppercase; letter-spacing:0.06em; }}
  p {{ margin:8px 0; }}
  .muted {{ color:var(--muted); font-weight:400; text-transform:none; letter-spacing:0; }}
  .sub {{ color:var(--muted); font-size:13px; margin-bottom:22px; }}
  .banner {{ background:#FFF8E6; border:1px solid #F0D9A8; border-radius:6px; padding:10px 14px;
             font-size:13px; color:#6b4f16; margin:18px 0 8px; }}
  table.data {{ border-collapse:collapse; width:100%; font-size:12px; margin:8px 0 4px; }}
  table.data th {{ text-align:left; font-weight:600; color:var(--muted); border-bottom:1px solid var(--line);
                   padding:6px 8px; white-space:nowrap; }}
  table.data td {{ padding:6px 8px; border-bottom:1px solid #f2f3f5; font-variant-numeric:tabular-nums; }}
  table.data tr:hover td {{ background:#fafbfc; }}
  table.data.compact {{ width:auto; min-width:560px; }}
  img {{ width:100%; border:1px solid var(--line); border-radius:6px; margin:10px 0 4px; }}
  figure {{ margin:14px 0 26px; }}
  figcaption {{ font-size:12px; color:var(--muted); }}
  code {{ background:#f6f8fa; padding:1px 5px; border-radius:3px; font-size:12px; }}
  footer {{ margin-top:40px; padding-top:14px; border-top:1px solid var(--line); font-size:12px; color:var(--muted); }}
</style></head><body>
<h1>Sentiment to n+1 price: Hong Kong and Korea</h1>
<div class="sub">Generated {html.escape(metrics['generated_at'])} · mode <code>{html.escape(mode)}</code> ·
{sources_used} + Exa news · {metrics['data']['posts']} posts · {metrics['data']['news']} news items ·
panel {metrics['data']['date_range'][0]} to {metrics['data']['date_range'][1]}</div>

<div class="banner">{html.escape(caveat)}</div>

<h2>1. Social volume and sentiment by exchange</h2>
<figure><img src="figures/{figures[0]}" alt="posts per ticker by source">
<figcaption>Post counts in the collection window, stacked by source, one panel per exchange.</figcaption></figure>
<figure><img src="figures/{figures[1]}" alt="mean sentiment per ticker">
<figcaption>Mean lexicon sentiment per ticker over the last {int(cfg.project['lookback_days'])} days,
with the label and post count that produced it.</figcaption></figure>

<h2>2. Per-ticker snapshot</h2>
{sections[0]}
{sections[1] if len(sections) > 1 else ''}

<h2>3. Out-of-sample validation</h2>
{_table(key_rows, ['metric', 'value'], ['Metric', 'Value'], classes='data compact')}
<figure><img src="figures/{figures[2]}" alt="predicted vs realised returns">
<figcaption>Walk-forward out-of-sample predictions. The dashed line is a perfect forecast;
a cloud along it would mean skill.</figcaption></figure>
<figure><img src="figures/{figures[4]}" alt="sentiment vs next-day return">
<figcaption>Decile means show whether higher sentiment precedes higher next-day returns at all.</figcaption></figure>

<h2>4. Next-bar expectation</h2>
<figure><img src="figures/{figures[3]}" alt="expected change per ticker">
<figcaption>Predicted n+1 return per ticker, converted to a suggested stance with fixed thresholds
(see <code>model.direction_threshold</code> and <code>model.position_conviction</code>).</figcaption></figure>

{('<h2>5. Ablation: does sentiment add anything?</h2>' + _table(ablation_rows, list(ablation_rows.columns)) +
  '<p class="muted">Identical folds and target; only the feature set changes. If the sentiment-only model is no better than the price-only one, the sentiment layer is not earning its place.</p>')
 if not ablation_rows.empty else ''}

<footer>Built by the assessment pipeline. Prices: {html.escape('cached sample' if mode == 'mock' else 'Yahoo Finance')}.
Sentiment: lexicon scorer in <code>src/sentiment.py</code>. Model: Ridge on standardised features,
expanding-window walk-forward validation.</footer>
</body></html>"""
    (out_dir / "report.html").write_text(html_doc, encoding="utf-8")
    log.info("html report: %s", out_dir / "report.html")
    return figures
