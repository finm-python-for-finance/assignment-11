import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


def load_features_config(config_path: str = "features_config.json") -> Dict:
    """Load feature configuration describing which columns to keep and label name."""
    with open(config_path, "r", encoding="utf-8") as fp:
        return json.load(fp)


def load_market_data(
    market_data_path: str = "market_data_ml.csv", tickers_path: str = "tickers.csv"
) -> pd.DataFrame:
    """Load OHLCV data and filter to the provided tickers file."""
    market_path = Path(market_data_path)
    tickers_path = Path(tickers_path)
    if not market_path.exists():
        raise FileNotFoundError(f"Market data not found at {market_path}")
    if not tickers_path.exists():
        raise FileNotFoundError(f"Tickers file not found at {tickers_path}")

    tickers_df = pd.read_csv(tickers_path)
    if "symbol" in tickers_df.columns:
        tickers = tickers_df["symbol"].astype(str).tolist()
    elif "ticker" in tickers_df.columns:
        tickers = tickers_df["ticker"].astype(str).tolist()
    else:
        raise ValueError("Tickers file must include a 'symbol' or 'ticker' column")

    df = pd.read_csv(market_data_path, parse_dates=["date"])
    df = df[df["ticker"].isin(tickers)].copy()
    df.sort_values(["ticker", "date"], inplace=True)
    return df


def _compute_rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Compute RSI using exponential moving averages of gains and losses."""
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(alpha=1 / window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi


def _compute_macd(close: pd.Series) -> pd.Series:
    """Compute MACD line (12/26 EMA difference)."""
    ema_fast = close.ewm(span=12, adjust=False).mean()
    ema_slow = close.ewm(span=26, adjust=False).mean()
    return ema_fast - ema_slow


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Add return, lag, and technical indicator features per ticker."""
    def _apply(group: pd.DataFrame) -> pd.DataFrame:
        group = group.sort_values("date").copy()
        group["return_1d"] = group["close"].pct_change()
        group["log_return"] = np.log(group["close"]).diff()
        group["return_3d"] = group["close"].pct_change(periods=3)
        group["return_5d"] = group["close"].pct_change(periods=5)
        group["sma_5"] = group["close"].rolling(window=5).mean()
        group["sma_10"] = group["close"].rolling(window=10).mean()
        group["rsi_14"] = _compute_rsi(group["close"], window=14)
        group["macd"] = _compute_macd(group["close"])

        group["future_return"] = group["close"].pct_change().shift(-1)
        group["direction"] = (group["future_return"] > 0).astype(int)
        return group

    frames = []
    for _, group in df.groupby("ticker", sort=False):
        frames.append(_apply(group))
    return pd.concat(frames, ignore_index=True)


def prepare_feature_data(
    market_data_path: str = "market_data_ml.csv",
    tickers_path: str = "tickers.csv",
    features_config_path: str = "features_config.json",
) -> Tuple[pd.DataFrame, List[str], str]:
    """
    Load data, compute indicators, and return a modeling dataframe.

    Returns a tuple of (model_df, feature_columns, label_column).
    The returned dataframe also carries metadata columns useful for evaluation.
    """
    config = load_features_config(features_config_path)
    label_col = config.get("label", "direction")
    feature_cols = config.get("features", [])

    raw = load_market_data(market_data_path, tickers_path)
    enriched = add_indicators(raw)

    required_cols = feature_cols + [label_col, "future_return", "date", "ticker"]
    missing = [col for col in required_cols if col not in enriched.columns]
    if missing:
        raise ValueError(f"Missing expected columns: {missing}")

    model_df = enriched.dropna(subset=feature_cols + [label_col]).copy()
    model_df.reset_index(drop=True, inplace=True)
    return model_df, feature_cols, label_col


if __name__ == "__main__":
    df, features, label = prepare_feature_data()
    print("Prepared rows:", len(df))
    print("Feature columns:", features)
    print("Label column:", label)
