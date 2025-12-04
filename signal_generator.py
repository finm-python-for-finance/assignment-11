from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


def _get_outputs_dir() -> Path:
    out = Path("outputs")
    out.mkdir(exist_ok=True)
    return out


def load_predictions(predictions_path: str) -> pd.DataFrame:
    path = Path(predictions_path)
    if not path.exists():
        raise FileNotFoundError(f"Predictions not found at {path}")
    return pd.read_csv(path, parse_dates=["date"])


def generate_signals(
    predictions_path: str,
    threshold: float = 0.55,
    allow_short: bool = False,
    output_path: Optional[str] = None,
) -> pd.DataFrame:
    """
    Convert model predictions into trading signals.

    - For classification: use y_proba if available; otherwise y_pred.
    - For regression: go long when predicted return exceeds threshold.
    """
    df = load_predictions(predictions_path)
    if "future_return" not in df.columns:
        raise ValueError("Predictions must include a 'future_return' column for backtesting.")

    score_col = "y_proba" if "y_proba" in df.columns else "y_pred"
    scores = df[score_col]

    if scores.dtype.kind in "biu" and not allow_short:
        df["signal"] = scores
    else:
        if allow_short:
            df["signal"] = np.where(scores >= threshold, 1, np.where(scores <= -threshold, -1, 0))
        else:
            cutoff = threshold
            df["signal"] = (scores >= cutoff).astype(int)

    df["strategy_return"] = df["signal"] * df["future_return"]

    out_dir = _get_outputs_dir()
    if output_path is None:
        model_tag = Path(predictions_path).stem.replace("predictions_", "")
        output_path = out_dir / f"signals_{model_tag}.csv"
    else:
        output_path = Path(output_path)

    df.to_csv(output_path, index=False)
    return df


if __name__ == "__main__":
    example_predictions = next(Path("outputs").glob("predictions_*.csv"), None)
    if example_predictions:
        result = generate_signals(str(example_predictions))
        print(f"Generated signals at {example_predictions}")
        print(result.head())
    else:
        print("No prediction file found in outputs/. Run train_model.py first.")
