# Data dictionary

## `Post` (`src/ingestion/base.py`)

One row per social post after normalisation. Every source adapter produces this shape.

| Field | Type | Notes |
|---|---|---|
| `post_id` | str | Source-native id when present, otherwise a hash of the text |
| `source` | str | Adapter id: `lihkg`, `aastocks`, `naver_finance`, `blind`, ... |
| `exchange` | str | `hk` or `kr` |
| `ticker` | str | Yahoo-style symbol, e.g. `0700.HK`, `005930.KS` |
| `created_at` | str | ISO-8601 UTC, always ends in `Z` |
| `text` | str | Title and body joined where the source has both |
| `author` | str | Display name or handle |
| `author_followers` | int | 0 where the platform has no follower graph |
| `likes`, `comments`, `shares` | int | Normalised to ints; `"1.2k"` becomes 1200 |
| `url` | str | Permalink when the actor returns one |
| `lang` | str | Source language hint: `zh-Hant` or `ko` |

## `NewsItem` (`src/news/exa.py`)

| Field | Type | Notes |
|---|---|---|
| `news_id` | str | Exa id or a synthetic one |
| `ticker` | str | The asset the query was issued for |
| `title`, `text` | str | Headline and extracted text |
| `published_at` | str | ISO-8601 UTC |
| `source` | str | Outlet / author |
| `url` | str | Article URL |

## Panel (`data/processed/panel.csv`)

One row per ticker-day. Feature columns, then targets.

| Column | Type | Meaning |
|---|---|---|
| `date` | date | Trading day, midnight, naive (exchange local date as returned by the price source) |
| `ticker` | str | Symbol |
| `mentions` | int | Posts attributed to the ticker that day |
| `mentions_3d` | int | 3-day sum |
| `mentions_z20` | float | Mentions against their own trailing 20-day mean and sd |
| `unique_authors` | int | Distinct authors that day |
| `engagement_log` | float | `log1p(likes + comments + shares)` |
| `follower_reach_log` | float | `log1p(sum of author followers)` |
| `sent_mean` | float | Mean lexicon score, -1..1, 0 when no posts |
| `sent_ma3`, `sent_ma5` | float | Score sum / post count over 3 and 5 days |
| `sent_dispersion` | float | Within-day sd of scores |
| `sent_engagement_weighted` | float | Scores weighted by `log1p(engagement)` |
| `bull_share`, `bear_share` | float | Share of posts labelled bullish / bearish |
| `sent_momentum` | float | `sent_ma3 - sent_ma5` |
| `sent_ma5_z`, `mentions_log_z` | float | Expanding z-score within ticker (no look-ahead) |
| `news_count`, `news_sent` | int, float | Exa items that day and their mean score |
| `social_coverage` | float | Share of the last 5 days that had at least one post |
| `ret_1d`, `ret_5d` | float | Close-to-close returns |
| `vol_20d` | float | 20-day sd of `ret_1d` |
| `volume_z20` | float | Volume against its trailing 20-day mean and sd |
| `close_vs_ma20` | float | `close / ma20 - 1` |
| `range_pct` | float | `(high - low) / close` |
| `close` | float | Close of `date` |
| `support_20d`, `resistance_20d` | float | Trailing 20-day low / high |
| `next_close` | float | Close of the next trading day (target) |
| `next_ret` | float | `next_close / close - 1` (target) |

## `reports/ticker_summary.csv`

The part-2 table from the brief.

| Column | Meaning |
|---|---|
| `ticker`, `asset_name`, `exchange` | Identity |
| `as_of` | Date of the last bar used |
| `current_price` | Last close |
| `predicted_next_close`, `expected_change_pct` | n+1 forecast |
| `direction` | up / down / flat from the predicted return |
| `position_recommendation` | long / short / flat, needs both the direction and the conviction threshold |
| `sentiment_score`, `sentiment_label` | Mean lexicon score over the report window |
| `sentiment_weighted` | Same, weighted by follower reach |
| `mentions_10d`, `news_items_10d` | Volume in the report window |
| `support_20d`, `resistance_20d` | Trailing 20-day low and high |

## `reports/metrics.json`

`data` (counts and windows), `model` (type, alpha, feature list, target), `validation.pooled`
(pooled OOS metrics), `validation.folds` (per-fold rows and metrics), `validation.ablation`
(three feature sets), `top_coefficients` (largest absolute Ridge coefficients).
