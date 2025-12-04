import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from feature_engineering import prepare_feature_data
from signal_generator import generate_signals
from backtest import run_backtest
from train_model import train_and_evaluate


def _build_temp_dataset(tmp_path: Path):
    rng = np.random.default_rng(0)
    dates = pd.date_range("2023-01-01", periods=25, freq="D")
    rows = []
    for ticker in ["AAA", "BBB"]:
        base = 100 if ticker == "AAA" else 105
        prices = base + np.linspace(0, 5, len(dates)) + rng.normal(scale=0.5, size=len(dates))
        for d, p in zip(dates, prices):
            rows.append(
                {
                    "date": d,
                    "ticker": ticker,
                    "open": p,
                    "high": p + 1,
                    "low": p - 1,
                    "close": p,
                    "volume": 1_000_000,
                }
            )

    market_path = tmp_path / "market.csv"
    pd.DataFrame(rows).to_csv(market_path, index=False)

    tickers_path = tmp_path / "tickers.csv"
    pd.DataFrame({"symbol": ["AAA", "BBB"]}).to_csv(tickers_path, index=False)

    config_path = tmp_path / "features_config.json"
    config_path.write_text(
        json.dumps(
            {
                "features": ["return_1d", "return_3d", "return_5d", "sma_5", "sma_10", "rsi_14", "macd"],
                "label": "direction",
            }
        ),
        encoding="utf-8",
    )

    params_path = tmp_path / "model_params.json"
    params_path.write_text(
        json.dumps(
            {
                "LogisticRegression": {"max_iter": 50},
                "RandomForestClassifier": {"n_estimators": 20, "max_depth": 3},
            }
        ),
        encoding="utf-8",
    )

    return {
        "market": market_path,
        "tickers": tickers_path,
        "config": config_path,
        "params": params_path,
    }


def test_feature_engineering_creates_features(tmp_path):
    paths = _build_temp_dataset(tmp_path)
    model_df, feature_cols, label_col = prepare_feature_data(
        str(paths["market"]), str(paths["tickers"]), str(paths["config"])
    )

    assert label_col == "direction"
    assert set(["return_1d", "sma_5", "rsi_14"]).issubset(feature_cols)
    assert not model_df[feature_cols].isna().any().any()
    assert set(model_df[label_col].unique()).issubset({0, 1})


def test_training_and_predictions_shape(tmp_path):
    paths = _build_temp_dataset(tmp_path)
    cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        summary = train_and_evaluate(
            str(paths["market"]), str(paths["tickers"]), str(paths["config"]), str(paths["params"])
        )
    finally:
        os.chdir(cwd)

    assert "best_model" in summary
    pred_path = Path(tmp_path / "outputs" / f"predictions_{summary['best_model']}.csv")
    assert pred_path.exists()
    preds = pd.read_csv(pred_path)
    assert {"y_true", "y_pred"}.issubset(preds.columns)


def test_signal_and_backtest(tmp_path):
    dates = pd.date_range("2023-02-01", periods=6, freq="D")
    pred_df = pd.DataFrame(
        {
            "date": dates,
            "ticker": ["AAA"] * len(dates),
            "future_return": [0.01, -0.005, 0.02, -0.01, 0.015, 0.0],
            "y_pred": [1, 0, 1, 0, 1, 0],
            "y_proba": [0.6, 0.4, 0.7, 0.45, 0.65, 0.55],
            "y_true": [1, 0, 1, 0, 1, 0],
        }
    )
    pred_path = tmp_path / "preds.csv"
    pred_df.to_csv(pred_path, index=False)

    signals_path = tmp_path / "signals.csv"
    _ = generate_signals(str(pred_path), threshold=0.55, output_path=signals_path)

    cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        stats = run_backtest(str(signals_path))
    finally:
        os.chdir(cwd)

    assert "strategy" in stats and "buy_and_hold" in stats
    assert stats["strategy"]["total_return"] != 0 or stats["buy_and_hold"]["total_return"] != 0
