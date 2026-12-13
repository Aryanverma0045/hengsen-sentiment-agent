# Design notes

Short reasons for the choices a reviewer is most likely to question.

## Why predict the return instead of the price

Price levels are non-stationary. A model trained on levels in one year extrapolates a trend
into the next and looks accurate for the wrong reason: next-day price is almost equal to
today's price, so a level model that predicts "unchanged" scores a MAPE near the daily
volatility and calls it skill. Predicting `close(t+1)/close(t) - 1` and re-anchoring on the
known close makes the hard part explicit, and it lets the evaluation compare against the flat
forecast honestly.

That comparison is in the report: on the sample, the model loses to the flat forecast on RMSE
(-4.3% skill) while beating the momentum baseline on direction. Both facts belong in the
report. Publishing only the flattering one is how sentiment projects end up not working in
production.

## Why walk-forward and not k-fold

K-fold on time series leaks. A random split puts days from the same week in both train and
test, and because sentiment and volatility are autocorrelated, the model sees a near-copy of
the test rows. Expanding-window walk-forward keeps every test block strictly after its
training data, which is the only split that answers "what would this have predicted at the
time".

The cost is that early folds train on little data. That is visible in the fold table rather
than hidden.

## Why Ridge and not gradient boosting

Roughly 2,600 ticker-days, 23 features, a weak signal and a lot of noise. A boosted tree
ensemble will fit the noise and report a better in-sample number that does not survive the
walk-forward. Ridge with a fixed alpha is also readable: the coefficients are signed and
interpretable, and `reports/metrics.json` lists the top ones.

If history grows to several years, gradient boosting with early stopping inside each fold is
the natural next step. It needs enough rows per fold to tune on, which this sample does not
have.

## Why one pooled model

Per-ticker models with ~260 rows each cannot be validated in five folds without training on
almost nothing. Pooling across ten tickers gives ~2,600 rows, and expanding z-scores per
ticker let the pooled model read "unusually positive for this ticker" rather than "positive
in absolute terms", which is what makes pooling defensible. The cost is that cross-sectional
differences in how a board talks are compressed into one coefficient.

## Why rolling sentiment is a ratio of sums

The naive approach is `sentiment.rolling(3).mean()`. That treats a day with no posts as a
neutral day, which quietly drags every average toward zero on quiet tickers and makes
"nobody talked about it" look like "the crowd is undecided". Summing scores and dividing by
the number of posts in the same window keeps the two cases apart, and `social_coverage`
carries how much evidence there was.

## Why the lexicon instead of a transformer

Reproducibility and auditability. A reviewer can read every term that moved a score. A
multilingual finance model would score better, but it would add a download, a version pin and
a failure mode to a pipeline whose main job here is to show the plumbing works. The interface
(`score_text(text) -> SentimentResult`) is the seam: swapping the implementation changes
nothing downstream.

Known weaknesses, stated rather than hidden: sarcasm ("great, another -5% day"), Chinese and
Korean negation, and slang that postdates the lexicon.

## Why the mock/live split is inside each adapter

The alternative, a separate `mock/` package, drifts: the mock path stops exercising the
normalisation code, and the first live run fails on a field name. Here the cached rows keep
the actor's raw shape, so mock mode runs the same `normalise()` as live mode. The only thing
mock skips is the HTTP call.

## Why the ticker attribution is deliberately dumb

Longest keyword match, first hit wins, no match means dropped. A fuzzy matcher would assign
more posts and introduce silent errors: a post about Samsung the conglomerate becomes a post
about Samsung Electronics, and nobody notices. Dropped posts are counted in the run log, so
attribution quality is visible.

## Why thresholds instead of a classifier for direction

A three-class classifier on a near-random target produces confident nonsense. A threshold on
the predicted return says exactly what it does: below 0.15% expected move, call it flat;
above 0.40%, take a stance. Both numbers are in config so a reviewer can change them and see
the effect.
