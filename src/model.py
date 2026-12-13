"""Model + validation.

Design choices, and why:

* **Target**: ``next_ret`` = close(t+1)/close(t) - 1. Predicting the return and
  re-anchoring on the known close is more stationary than predicting the price
  level, and it makes the n+1 price an explicit output.
* **Validation**: expanding-window walk-forward. The last N trading days are cut
  into consecutive blocks; each block is predicted by a model trained only on
  the days before it. No shuffling, no k-fold, so no leakage across time.
* **Ablation**: price-only, sentiment-only and combined models are validated
  identically, which is the only way to say whether sentiment adds anything.
* **Baselines**: a zero-return forecast (price stays flat) and a momentum
  forecast (tomorrow repeats today's sign). A model that cannot beat these is
  not adding value, however good its R² looks.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .features import PRICE_FEATURES, SENTIMENT_FEATURES, TARGET, fill_features
from .utils import get_logger

log = get_logger("model")

TARGET_PRICE = "next_close"


@dataclass
class FoldResult:
    fold: int
    train_rows: int
    test_rows: int
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    metrics: dict[str, float]


@dataclass
class ValidationResult:
    folds: list[FoldResult]
    oos: pd.DataFrame                      # per-row out-of-sample predictions
    pooled: dict[str, float]
    coefficients: dict[str, float] = field(default_factory=dict)


def _ridge(alpha: float) -> Pipeline:
    return Pipeline([("scale", StandardScaler()), ("ridge", Ridge(alpha=alpha))])


def _metrics(df: pd.DataFrame) -> dict[str, float]:
    if df.empty:
        return {}
    pred_ret = df["pred_ret"].to_numpy()
    act_ret = df[TARGET].to_numpy()
    close = df["close"].to_numpy()
    act_price = df[TARGET_PRICE].to_numpy()
    pred_price = close * (1 + pred_ret)
    naive_price = close
    eps = 1e-12
    direction_hit = np.sign(pred_ret) == np.sign(act_ret)
    naive_dir_hit = np.sign(df["ret_1d"].fillna(0).to_numpy()) == np.sign(act_ret)
    mse = float(np.mean((pred_ret - act_ret) ** 2))
    mse_naive = float(np.mean(act_ret ** 2))
    return {
        "n": int(len(df)),
        "rmse_ret": float(np.sqrt(mse)),
        "mae_ret": float(np.mean(np.abs(pred_ret - act_ret))),
        "rmse_ret_naive": float(np.sqrt(mse_naive)),
        "skill_vs_flat": float(1 - mse / mse_naive) if mse_naive > 0 else 0.0,
        "direction_accuracy": float(np.mean(direction_hit)),
        "direction_accuracy_naive": float(np.mean(naive_dir_hit)),
        "ic_spearman": float(pd.Series(pred_ret).corr(pd.Series(act_ret), method="spearman")),
        "mae_price": float(np.mean(np.abs(pred_price - act_price))),
        "mae_price_pct": float(np.mean(np.abs(pred_price - act_price) / np.maximum(act_price, eps)) * 100),
        "mape_price_pct": float(np.mean(np.abs(pred_price - act_price) / np.maximum(act_price, eps)) * 100),
        "mae_price_naive": float(np.mean(np.abs(naive_price - act_price))),
        "mae_price_naive_pct": float(np.mean(np.abs(naive_price - act_price) / np.maximum(act_price, eps)) * 100),
    }


def walk_forward(
    panel: pd.DataFrame,
    features: list[str],
    alpha: float = 1.0,
    n_folds: int = 5,
    test_days_per_fold: int = 20,
    min_train_rows: int = 120,
) -> ValidationResult:
    data = fill_features(panel, features)
    data = data.dropna(subset=[TARGET]).sort_values("date").reset_index(drop=True)
    dates = np.sort(data["date"].unique())
    needed = n_folds * test_days_per_fold
    if len(dates) <= needed + 20:
        raise ValueError(f"not enough history for {n_folds} folds x {test_days_per_fold} days "
                         f"(have {len(dates)} dates)")
    holdout_dates = dates[-needed:]
    blocks = [holdout_dates[i:i + test_days_per_fold] for i in range(0, needed, test_days_per_fold)]

    folds: list[FoldResult] = []
    oos_parts = []
    for i, block in enumerate(blocks, start=1):
        train = data[data["date"] < block[0]]
        test = data[data["date"].isin(block)]
        if len(train) < min_train_rows or test.empty:
            log.warning("fold %d skipped: train=%d test=%d", i, len(train), len(test))
            continue
        model = _ridge(alpha)
        model.fit(train[features], train[TARGET])
        pred = test.copy()
        pred["pred_ret"] = model.predict(test[features])
        pred["fold"] = i
        oos_parts.append(pred)
        folds.append(FoldResult(
            fold=i, train_rows=len(train), test_rows=len(test),
            train_start=str(pd.Timestamp(train["date"].min()).date()),
            train_end=str(pd.Timestamp(train["date"].max()).date()),
            test_start=str(pd.Timestamp(test["date"].min()).date()),
            test_end=str(pd.Timestamp(test["date"].max()).date()),
            metrics=_metrics(pred),
        ))
        log.info("fold %d train=%d test=%d dir_acc=%.3f rmse=%.5f",
                 i, len(train), len(test), folds[-1].metrics["direction_accuracy"],
                 folds[-1].metrics["rmse_ret"])

    oos = pd.concat(oos_parts, ignore_index=True) if oos_parts else pd.DataFrame()
    pooled = _metrics(oos) if not oos.empty else {}

    final = _ridge(alpha).fit(data[features], data[TARGET])
    coefs = dict(zip(features, final.named_steps["ridge"].coef_.tolist()))
    return ValidationResult(folds=folds, oos=oos, pooled=pooled,
                            coefficients=dict(sorted(coefs.items(), key=lambda kv: -abs(kv[1]))))


def run_ablation(panel: pd.DataFrame, cfg: dict) -> dict[str, dict[str, float]]:
    """Same folds, three feature sets. Answers: does sentiment add anything?"""
    price_cols = [c for c in PRICE_FEATURES if c in panel.columns]
    sent_cols = [c for c in SENTIMENT_FEATURES if c in panel.columns]
    out: dict[str, dict[str, float]] = {}
    for name, cols in [
        ("price_only", price_cols),
        ("sentiment_only", sent_cols),
        ("combined", price_cols + sent_cols),
    ]:
        res = walk_forward(
            panel, cols,
            alpha=cfg.get("alpha", 1.0),
            n_folds=cfg.get("n_folds", 5),
            test_days_per_fold=cfg.get("test_days_per_fold", 20),
            min_train_rows=cfg.get("min_train_rows", 120),
        )
        out[name] = {k: v for k, v in res.pooled.items()}
        log.info("ablation %-14s dir_acc=%.3f ic=%.3f rmse=%.5f",
                 name, out[name].get("direction_accuracy", float("nan")),
                 out[name].get("ic_spearman", float("nan")),
                 out[name].get("rmse_ret", float("nan")))
    return out


def fit_and_predict_next(
    panel: pd.DataFrame, features: list[str], alpha: float = 1.0
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Train on every labelled row, then predict the next close per ticker."""
    data = fill_features(panel, features)
    train = data.dropna(subset=[TARGET]).sort_values("date")
    model = _ridge(alpha).fit(train[features], train[TARGET])
    latest = data.sort_values("date").groupby("ticker").tail(1).copy()
    latest["pred_ret"] = model.predict(latest[features])
    latest["pred_close"] = latest["close"] * (1 + latest["pred_ret"])
    coefs = dict(zip(features, model.named_steps["ridge"].coef_.tolist()))
    return latest, dict(sorted(coefs.items(), key=lambda kv: -abs(kv[1])))
