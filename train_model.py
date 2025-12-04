import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    make_scorer,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import TimeSeriesSplit, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from feature_engineering import prepare_feature_data


def _get_outputs_dir() -> Path:
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)
    return out_dir


def _detect_task_type(y: pd.Series) -> str:
    unique_vals = y.dropna().unique()
    if y.dtype.kind in "biu" and len(unique_vals) <= 20:
        return "classification"
    if set(unique_vals).issubset({0, 1}):
        return "classification"
    return "regression"


def _build_models(model_params: Dict, task_type: str) -> Dict[str, object]:
    models: Dict[str, object] = {}

    if task_type == "classification":
        lr_params = model_params.get("LogisticRegression", {})
        lr = Pipeline(
            [("scaler", StandardScaler()), ("model", LogisticRegression(**lr_params))]
        )
        models["LogisticRegression"] = lr

        rf_params = model_params.get("RandomForestClassifier", {})
        rf = RandomForestClassifier(random_state=42, **rf_params)
        models["RandomForestClassifier"] = rf

        try:
            from xgboost import XGBClassifier  # type: ignore
        except Exception:
            XGBClassifier = None  # type: ignore

        if XGBClassifier is not None and "XGBClassifier" in model_params:
            xgb_params = model_params.get("XGBClassifier", {})
            models["XGBClassifier"] = XGBClassifier(
                random_state=42,
                use_label_encoder=False,
                eval_metric="logloss",
                **xgb_params,
            )
    else:
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.linear_model import LinearRegression

        lin = Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])
        models["LinearRegression"] = lin

        rf_params = model_params.get("RandomForestRegressor", {"n_estimators": 200})
        rf = RandomForestRegressor(random_state=42, **rf_params)
        models["RandomForestRegressor"] = rf

    return models


def _get_timeseries_split(n_samples: int) -> TimeSeriesSplit:
    n_splits = min(5, max(2, n_samples // 100)) if n_samples > 50 else 2
    return TimeSeriesSplit(n_splits=n_splits)


def _classification_scorers():
    return {
        "accuracy": "accuracy",
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score, zero_division=0),
    }


def _regression_scorers():
    return {"neg_mse": "neg_mean_squared_error", "r2": "r2"}


def _save_confusion_matrix(cm: np.ndarray, labels: List[str], title: str, path: Path):
    plt.figure(figsize=(4, 3))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def _save_feature_importance(model_name: str, model, feature_names: List[str], path: Path):
    if model_name.startswith("RandomForest") and hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "named_steps") and "model" in model.named_steps:
        inner = model.named_steps["model"]
        if hasattr(inner, "coef_"):
            importances = np.abs(inner.coef_).flatten()
        else:
            return
    else:
        return

    order = np.argsort(importances)[::-1]
    plt.figure(figsize=(6, 4))
    sns.barplot(
        x=np.array(feature_names)[order],
        y=np.array(importances)[order],
        color="steelblue",
    )
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("Importance")
    plt.title(f"{model_name} Feature Importance")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def _evaluate_model(
    model_name: str,
    model,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    meta_test: pd.DataFrame,
    task_type: str,
    outputs_dir: Path,
    feature_names: List[str],
) -> Dict:
    cv = _get_timeseries_split(len(X_train))
    scorers = _classification_scorers() if task_type == "classification" else _regression_scorers()
    cv_results = cross_validate(
        model, X_train, y_train, cv=cv, scoring=scorers, error_score="raise"
    )
    averaged_cv = {
        metric: float(np.mean(values))
        for metric, values in cv_results.items()
        if metric.startswith("test_")
    }

    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    results: Dict[str, float] = {}
    extra: Dict[str, object] = {}
    if task_type == "classification":
        probas = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None
        results["test_accuracy"] = float(accuracy_score(y_test, preds))
        results["test_precision"] = float(precision_score(y_test, preds, zero_division=0))
        results["test_recall"] = float(recall_score(y_test, preds, zero_division=0))
        cm = confusion_matrix(y_test, preds)
        cm_path = outputs_dir / f"confusion_{model_name}.png"
        _save_confusion_matrix(cm, ["Down", "Up"], f"{model_name} Confusion", cm_path)
        extra["confusion_matrix_path"] = str(cm_path)
    else:
        results["test_mse"] = float(mean_squared_error(y_test, preds))
        results["test_r2"] = float(r2_score(y_test, preds))
        probas = None

    pred_df = meta_test.copy()
    pred_df["y_true"] = y_test.values
    pred_df["y_pred"] = preds
    if probas is not None:
        pred_df["y_proba"] = probas

    pred_path = outputs_dir / f"predictions_{model_name}.csv"
    pred_df.to_csv(pred_path, index=False)
    _save_feature_importance(
        model_name,
        model if not hasattr(model, "named_steps") else model.named_steps.get("model", model),
        feature_names,
        outputs_dir / f"feature_importance_{model_name}.png",
    )

    return {
        "cv_metrics": averaged_cv,
        "test_metrics": results,
        "predictions_path": str(pred_path),
        **extra,
    }


def train_and_evaluate(
    market_data_path: str = "market_data_ml.csv",
    tickers_path: str = "tickers.csv",
    features_config_path: str = "features_config.json",
    model_params_path: str = "model_params.json",
) -> Dict:
    outputs_dir = _get_outputs_dir()

    model_df, feature_cols, label_col = prepare_feature_data(
        market_data_path, tickers_path, features_config_path
    )
    y = model_df[label_col]
    task_type = _detect_task_type(y)

    model_params = json.loads(Path(model_params_path).read_text(encoding="utf-8"))
    models = _build_models(model_params, task_type)
    if not models:
        raise ValueError("No models were constructed; check configuration.")

    split_idx = int(len(model_df) * 0.8)
    train_df = model_df.iloc[:split_idx]
    test_df = model_df.iloc[split_idx:]

    X_train, y_train = train_df[feature_cols], train_df[label_col]
    X_test, y_test = test_df[feature_cols], test_df[label_col]

    meta_cols = [col for col in ["date", "ticker", "future_return", "close"] if col in model_df.columns]
    meta_test = test_df[meta_cols].copy()

    all_results: Dict[str, Dict] = {}
    for name, model in models.items():
        all_results[name] = _evaluate_model(
            name, model, X_train, y_train, X_test, y_test, meta_test, task_type, outputs_dir, feature_cols
        )

    if task_type == "classification":
        metric_name = "test_accuracy"
        best_model = max(
            all_results.items(), key=lambda kv: kv[1]["test_metrics"].get(metric_name, 0)
        )[0]
    else:
        metric_name = "test_mse"
        best_model = min(
            all_results.items(), key=lambda kv: kv[1]["test_metrics"].get(metric_name, np.inf)
        )[0]

    summary = {
        "task_type": task_type,
        "label": label_col,
        "feature_columns": feature_cols,
        "best_model": best_model,
        "results": all_results,
    }
    metrics_path = outputs_dir / "metrics.json"
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    summary = train_and_evaluate()
    print(json.dumps(summary, indent=2))
