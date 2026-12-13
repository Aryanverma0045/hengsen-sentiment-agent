# Sentiment to n+1 price: Hong Kong and Korea

A Python pipeline that collects social posts and news for five Hong Kong and five Korean
tickers, scores sentiment, aligns it to daily price bars, trains a model with walk-forward
out-of-sample validation, and predicts the next close. It writes a visual report sorted by
social mentions and sentiment per exchange.

Built as the assessment deliverable for the HengSeng "Sentiment Price Prediction agent" role.

---

## Status: read this first

**Nothing in this repo was produced with a live Apify actor or a live Exa call. No Apify,
Exa or other account was created, and no third-party API key is included.**

The repo runs end to end today, offline, on a cached sample dataset (`MOCK_MODE`). Every
number in the generated report comes from that synthetic sample. The code paths that call
Apify and Exa are implemented and are exercised by tests up to the network call, but they
have never been pointed at production actors, so the actor inputs are plausible rather than
verified against a specific actor's schema. Section
[Wiring real keys](#wiring-real-keys-live-mode) says exactly what to change.

That is a deliberate choice, not an omission: the brief asks for the operator's tokens so the
pipeline can be reproduced. Shipping someone else's credentials in a zip is a bad idea, and
handing over a repo that pretends to have run live scraping would be worse. Anyone can drop
in their own keys and run the same code.

---

## What it produces

One command produces:

| Artefact | What it is |
|---|---|
| `reports/report.html` | The visual report: per-exchange tables, five charts, validation numbers |
| `reports/figures/01_mentions_by_ticker.png` | Posts per ticker, stacked by source, one panel per exchange |
| `reports/figures/02_sentiment_by_ticker.png` | Mean sentiment per ticker, labelled with post count |
| `reports/figures/03_oos_predicted_vs_actual.png` | Out-of-sample scatter plus per-fold direction accuracy |
| `reports/figures/04_next_day_forecast.png` | Predicted n+1 change per ticker with suggested stance |
| `reports/figures/05_sentiment_vs_next_return.png` | Sentiment against the return it is meant to predict |
| `reports/ticker_summary.csv` | The per-ticker table: price, sentiment, direction, position, support, resistance, forecast |
| `reports/metrics.json` | Every validation number, per fold, plus the feature ablation |
| `data/processed/panel.csv` | The full feature panel, one row per ticker-day |

### Result on the cached sample

Out-of-sample, 5 expanding-window folds, 1,000 ticker-day predictions, 10 tickers:

| Metric | Model | Baseline |
|---|---|---|
| Direction accuracy | **0.535** | 0.506 (momentum) |
| Information coefficient (Spearman) | **0.071** | n/a |
| RMSE of next-day return | 0.0189 | 0.0185 (flat forecast) |
| MAPE of next-day price | 1.47% | 1.43% (price unchanged) |

Feature ablation, identical folds:

| Feature set | Direction accuracy | IC | RMSE (return) |
|---|---|---|---|
| Price only | 0.511 | 0.004 | 0.0186 |
| Sentiment only | 0.523 | 0.062 | 0.0190 |
| Combined | 0.535 | 0.071 | 0.0189 |

Read that honestly: the sentiment features carry a small amount of directional information
(53.5% against a 50.6% momentum baseline, and sentiment alone beats price alone on IC), but
the model does **not** beat a "price stays where it is" forecast on squared error or price
error. Next-day price level is dominated by the last close, and a 1.5% MAPE is roughly the
daily volatility of these names. This is what a weak, real signal looks like; it is not
evidence of a tradeable edge, and the sample is synthetic anyway.

---

## Quickstart

Python 3.10+.

```bash
python3 -m pip install -r requirements.txt
python3 -m src.pipeline --mode mock
```

That is the whole demo. It takes about three seconds, needs no network and no keys, and
writes `reports/report.html` plus the artefacts above.

`reports/` already holds the output of one mock run, so the report can be opened without
running anything. Re-running overwrites it deterministically.

```bash
make run     # same thing
make test    # 27 tests, ~3s
```

---

## Architecture

```
config/config.yaml ──┐
                     │
   src/ingestion/    │        ┌── mock: data/sample/posts_*.jsonl  (actor-shaped rows)
   lihkg, aastocks,  ├──────► ┤
   naver_finance,    │        └── live: Apify run-sync-get-dataset-items
   blind, telegram,  │                     │
   futu, etnet,      │                     ▼
   daum, kakaotalk   │            normalise -> Post (UTC timestamp, ticker, engagement)
                     │                     │
   src/news/exa.py ──┼─────────────────────┤  Exa search (mock: cached JSONL)
                     │                     ▼
   src/prices/       │            src/sentiment.py  lexicon score in [-1, 1]
   loader.py ────────┘                     │
                                           ▼
                              src/features.py  daily aggregates -> rolling features
                                           │   aligned to price bars, target = next close
                                           ▼
                              src/model.py     Ridge + expanding-window walk-forward
                                           │   ablation, baselines, n+1 prediction
                                           ▼
                              src/report.py    charts + report.html
```

| Module | Responsibility |
|---|---|
| `src/config.py` | Typed config, env overrides for actor IDs, mode resolution |
| `src/ingestion/base.py` | `Post` schema, field mapping, ticker attribution, mock/live split, dedupe |
| `src/ingestion/<source>.py` | Nine adapters, ~30 lines each: actor input + field map |
| `src/news/exa.py` | Exa search client, mock and live |
| `src/prices/loader.py` | Daily OHLCV from cached CSV or yfinance, normalised to one schema |
| `src/sentiment.py` | Trilingual lexicon scorer, saturating, with negation handling |
| `src/features.py` | Aggregation, alignment, rolling windows, expanding z-scores, targets |
| `src/model.py` | Ridge, walk-forward validation, metrics, baselines, ablation, n+1 |
| `src/report.py` | Five charts, HTML report, honest caveat banner |
| `src/pipeline.py` | CLI and orchestration |
| `scripts/generate_sample_data.py` | Regenerates the synthetic sample deterministically |

Adding a tenth source means writing one class: set `SOURCE_ID`, a `FIELD_MAP`, and
`build_actor_input`. Filtering, dedupe, UTC parsing and ticker attribution are shared.

---

## Data sources

The brief lists five Hong Kong and four Korean sources, two per exchange. All nine are
implemented; the two per exchange that are switched on are the ones with a plausible public
actor path.

| Source | Exchange | Enabled | Actor ID in config | Engagement captured | Author follower count |
|---|---|---|---|---|---|
| LIHKG | HK | yes | `REPLACE_WITH_LIHKG_ACTOR_ID` | likes, replies | not available on the platform |
| AAStocks | HK | yes | `REPLACE_WITH_AASTOCKS_ACTOR_ID` | likes, comments | not available |
| Telegram public channels | HK | no | `REPLACE_WITH_TELEGRAM_ACTOR_ID` | views, forwards | channel subscriber count |
| Futu / Moomoo | HK | no | `REPLACE_WITH_FUTU_ACTOR_ID` | likes, comments | yes |
| ETNet | HK | no | `REPLACE_WITH_ETNET_ACTOR_ID` | likes | no |
| Naver Finance board | KR | yes | `REPLACE_WITH_NAVER_FINANCE_ACTOR_ID` | views, likes, comments | fan count |
| Blind | KR | yes | `REPLACE_WITH_BLIND_ACTOR_ID` | likes, comments | yes |
| Daum Finance | KR | no | `REPLACE_WITH_DAUM_ACTOR_ID` | likes | no |
| KakaoTalk open chat | KR | no | `REPLACE_WITH_KAKAOTALK_ACTOR_ID` | message count | no |

The actor IDs are placeholders on purpose. No actor was selected or paid for. Each entry in
`config/config.yaml` carries an `actor_hint` describing what to search for and what the input
should contain.

Follower counts are only available on some platforms. LIHKG and AAStocks have no follower
graph, so `author_followers` is 0 there and the feature layer falls back to raw engagement.
This is a real data limitation, not a bug, and it is visible in the panel rather than papered
over with a made-up number.

---

## Method

### Timestamps and alignment

Every post is stored with an ISO-8601 UTC timestamp (`created_at` ends in `Z`). Source
timestamps are parsed into aware datetimes and converted to UTC in `src/utils.py::to_utc`;
naive timestamps are treated as UTC and this is stated in the code.

Features for calendar day *t* use only posts and news timestamped on or before the end of day
*t*. The target is `close(t+1) / close(t) - 1`. So a post that appears after the Hong Kong
close on day *t* is still legitimately known before the *t+1* close. There is no future
information in the feature row, and `tests/test_features.py::test_panel_alignment_has_no_lookahead`
checks the target is exactly the next bar's close.

### Sentiment

`src/sentiment.py` is a hand-built lexicon over English, Traditional Chinese and Korean
finance vocabulary plus common emoji, with a one-token negation window for Latin text and a
saturating `tanh` so one screaming post cannot dominate a day. It returns a score in [-1, 1],
the matched terms, and a bullish/bearish/neutral label at +/-0.15.

Why a lexicon: it runs offline, is auditable line by line, and costs nothing. Its weakness is
real and listed in [Limits](#assumptions-and-limits): it misses sarcasm, new slang, and
anything phrased outside the vocabulary. The upgrade path is a fine-tuned multilingual
finance model or an LLM scorer behind the same `score_text` interface, and nothing downstream
would change.

### Features

Per ticker-day, from posts in the trailing window:

- volume: `mentions`, `mentions_3d`, `mentions_z20`, `unique_authors`, `social_coverage`
- reach: `engagement_log`, `follower_reach_log`
- tone: `sent_mean`, `sent_ma3`, `sent_ma5`, `sent_dispersion`, `bull_share`, `bear_share`,
  `sent_momentum`, `sent_engagement_weighted`, `sent_ma5_z` (expanding z-score within ticker)
- news: `news_count`, `news_sent`

From prices: `ret_1d`, `ret_5d`, `vol_20d`, `volume_z20`, `close_vs_ma20`, `range_pct`.

Rolling means are computed as sum-of-scores over sum-of-posts, so a day with no posts is a
gap, not a neutral reading. Gaps are filled to 0 at model time and `social_coverage` tells the
model how much evidence sat behind that zero.

### Model and validation

Ridge regression on standardised features. One pooled model across all ten tickers rather
than ten per-ticker models, because each ticker has ~260 daily rows and ten separate models
would each be too thin to validate.

Validation is expanding-window walk-forward: the last 100 trading days are cut into five
consecutive 20-day blocks, and each block is predicted by a model trained only on earlier
days. No shuffling and no k-fold, so no leakage across time. Reported: direction accuracy, IC
(Spearman), RMSE of the return, MAE and MAPE of the price, each against a naive baseline, plus
a three-way feature ablation on identical folds.

The final model is refit on all labelled rows and predicts the next close per ticker:

```
predicted_close(t+1) = close(t) * (1 + predicted_return(t+1))
```

### Direction and position

`direction` is up/down/flat from the predicted return against `model.direction_threshold`
(0.15%). `position_recommendation` is long/short only when the predicted move also clears
`model.position_conviction` (0.40%), otherwise flat. The brief's "any position" is read as a
suggested stance, since no portfolio or existing book was supplied. Both thresholds are in
config and are policy choices, not fitted parameters.

Support and resistance are the trailing 20-day low and high, which is why they are labelled
`support_20d` and `resistance_20d` rather than presented as levels with any deeper method.

---

## Wiring real keys (live mode)

1. `cp .env.example .env` and fill in `APIFY_TOKEN` and `EXA_API_KEY` with your own.
2. In `config/config.yaml`, replace each `REPLACE_WITH_*_ACTOR_ID` you intend to use, or
   export `APIFY_ACTOR_LIHKG`, `APIFY_ACTOR_AASTOCKS`, `APIFY_ACTOR_NAVER_FINANCE`,
   `APIFY_ACTOR_BLIND` (env wins over YAML).
3. Check the actor input against your actor's schema. `build_actor_input` in each adapter
   holds the exact payload the pipeline sends; actor schemas differ and this is the one place
   that needs adjusting per actor.
4. Run `python3 -m src.pipeline --mode live`.

The run checks for both keys before it touches anything and names the ones that are missing,
rather than failing halfway through with a stack trace.

Live mode refuses to start without a token, and it refuses per source if that source's actor
ID is still a placeholder, so a half-configured run fails loudly instead of silently
returning nothing.

Things to expect on the first live run:

- **Cost.** Apify charges per compute unit and Exa per search. Ten tickers with a 10-day
  window is a small run, but set `maxItems` deliberately in the actor input.
- **The 10-day window is not a training set.** The brief's window gives a snapshot; the model
  needs history. Either run the pipeline daily and accumulate `data/processed/posts.jsonl`,
  or backfill each actor further back. The mock dataset spans 140 days for exactly this
  reason. `project.mock_window_days` and `project.lookback_days` are separate knobs.
- **Actor schema drift.** If an actor renames a field, add the new path to that adapter's
  `FIELD_MAP`; the canonical `Post` shape does not change.
- **Ticker attribution.** Posts are assigned to the longest matching keyword in
  `config/config.yaml`. Ambiguous posts are dropped, not guessed. If attribution looks thin,
  add cashtags and Chinese/Korean name variants to the asset's `keywords`.

---

## Assumptions and limits

Data and coverage

- **The sample data is synthetic.** Prices are a seeded random walk with a deliberate, weak
  sentiment-to-next-day-return link; posts are templated text whose tone follows the same
  latent series. Every metric above measures the pipeline, not a market.
- **Two sources per exchange, not five.** That is what the brief asks for; the other seven
  adapters exist but are untested against real actors.
- **Follower counts are missing on two enabled sources** (LIHKG, AAStocks) because the
  platforms do not expose them.
- **Trading calendars are approximated** as Monday to Friday, with no exchange holidays.
  A live run should join a real calendar; a stale bar across a holiday is a silent off-by-one
  in every lagged feature.
- **Prices are daily bars only.** Intraday sentiment cannot be aligned to intraday bars
  without intraday price data, so the whole pipeline works at daily resolution.

Method

- **The lexicon scorer is crude.** It reads vocabulary, not meaning. Sarcasm, negation in
  Chinese and Korean, and new slang are all missed. The 53.5% direction accuracy reflects
  that.
- **Sentiment is pooled, not per-source-weighted.** LIHKG and AAStocks are aggregated with
  equal weight. A real system would weight by source reliability, which needs labelled data
  to estimate.
- **One pooled Ridge model** treats all ten tickers as exchangeable apart from expanding
  z-scores. A hierarchical or per-exchange model would be the next step with more history.
- **The model predicts the return, not the price level.** That is the defensible choice for
  stationarity, and it is why the price MAPE is dominated by the last close rather than by
  the model.
- **Direction accuracy near 53% is not a trading strategy.** It ignores costs, slippage,
  borrow, and the fact that a flat position earns nothing. It also has no confidence
  interval; with 1,000 predictions, 53.5% is roughly two standard errors above 50%, which is
  suggestive, not conclusive.
- **No hyperparameter search.** `alpha=1.0` is fixed. Tuning it on the same folds used for
  reporting would inflate the result.
- **Position thresholds are policy, not fitted.** They are visible in config so a reader can
  disagree with them.

Operational

- **Nothing is persisted between live runs** except `data/processed/`. There is no database,
  no scheduler and no incremental update; each run re-fetches its window.
- **Rate limits and actor failures surface as exceptions** with the source name attached.
  There is no retry or backoff; a real deployment needs both.
- **Secrets are read from the environment only.** `.env` is gitignored, and the pipeline never
  writes a key into an artefact or a log line.

---

## What would need real data to be meaningful

1. **A real post archive over 6 to 12 months**, so sentiment features have enough history to
   train and validate across regimes rather than one synthetic year.
2. **Labelled sentiment** on a few thousand real posts per language, to measure the scorer
   against human labels and to justify replacing it with a fine-tuned model.
3. **Realised returns with costs** (spread, commission, borrow) to turn direction accuracy
   into something that can be judged as a strategy rather than a statistic.
4. **A real trading calendar and corporate-action-adjusted prices** per exchange.
5. **Per-source volumes and reliability**, to weight sources instead of pooling them.
6. **A proper out-of-time test** (a held-out quarter never touched during development),
   because five walk-forward folds on one year still allow a lot of implicit selection.

---

## Tests

```bash
python3 -m unittest discover -s tests -v    # or: make test
```

27 tests, about three seconds, all offline:

| File | Covers |
|---|---|
| `test_sentiment.py` | bullish/bearish/neutral across three languages, negation, bounds |
| `test_ingestion.py` | all nine adapters registered, two enabled per exchange, mock normalisation, window filtering, unattributed posts dropped, live mode fails loudly without a token |
| `test_features.py` | UTC date normalisation, aggregation totals, **no look-ahead in the target**, every model feature finite |
| `test_model.py` | folds are chronological, expanding train size, OOS covers every ticker, metric keys, ablation, n+1 prediction |
| `test_pipeline.py` | one real end-to-end run: artefacts, required part-2 columns, honest mock caveat in the HTML |

---

## Repo layout

```
config/config.yaml              assets, sources, actor placeholders, model settings
data/sample/                    cached sample: 4 post files, news, 10 price CSVs
data/processed/                 generated: posts.jsonl, news.jsonl, panel.csv
docs/design-notes.md            why the pipeline is built this way
docs/data-dictionary.md         every field, type and unit
reports/                        generated report, figures, metrics
scripts/generate_sample_data.py deterministic sample generator (seeded)
src/                            pipeline modules (see Architecture)
tests/                          unittest suite
.env.example                    the two keys you need for live mode, and nothing else
```

Regenerate the sample data with `python3 scripts/generate_sample_data.py` (seed 20261213, so
the output is reproducible).

---

## Notes for the reviewer

- The tokens and actor IDs the brief asks for are not in this repo, by design. `.env.example`
  lists the two keys; `config/config.yaml` lists every actor placeholder with a hint about
  what to look for. With your own keys, `--mode live` runs the same code path the mock mode
  exercises.
- Where the sample is synthetic, the report says so in a banner at the top and in every
  figure caption context, so no number can be mistaken for a live result.
- The part-2 fields the brief asks for are all in `reports/ticker_summary.csv`: ticker, asset
  name, current price, sentiment, direction, position, support and resistance, plus the n+1
  prediction.
