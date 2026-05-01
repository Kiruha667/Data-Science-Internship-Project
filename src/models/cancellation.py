"""Cancellation analysis: descriptive EDA + binary LightGBM classifier.

Target: ``is_cancelled = (status == "CANCELLED")``.
Class balance: ~10.8% positive — class_weight="balanced" is used.

Leakage caveat: the `segment` feature comes from the RFM module which
was fit on the full history (including the orders we now predict on).
A production-grade pipeline would compute RFM at each order's time;
for a 1-week internship project we accept this and rely on the
time-based train/test split + reporting both PR-AUC and ROC-AUC.
"""

from __future__ import annotations

import datetime as dt
import logging
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)

log = logging.getLogger(__name__)


CATEGORICAL_FEATURES = [
    "delivery_mode", "payment_mode", "addr_city_top", "segment",
]
NUMERIC_FEATURES = [
    "is_kaspi_delivery_int", "pre_order_int",
    "credit_term_filled", "log_price", "log_delivery_cost",
    "has_addr", "dow", "hour",
]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TOP_CITIES = 30


def _hour_of(t) -> int:
    if pd.isna(t):
        return 12
    if isinstance(t, dt.time):
        return t.hour
    try:
        return t.hour
    except AttributeError:
        return 12


def prepare_features(
    orders: pd.DataFrame,
    rfm: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build a feature matrix + target from orders (+ optional RFM)."""
    df = orders.copy()
    if rfm is not None and "segment" in rfm.columns:
        df = df.merge(rfm[["customer_id", "segment"]], on="customer_id", how="left")
    if "segment" not in df.columns:
        df["segment"] = "Unknown"
    df["segment"] = df["segment"].fillna("Unknown").astype("category")
    df["delivery_mode"] = df["delivery_mode"].fillna("Unknown").astype("category")
    df["payment_mode"] = df["payment_mode"].fillna("Unknown").astype("category")

    # City: top-N + "Other" + "No-City" for pickup orders.
    top_cities = df["addr_city"].value_counts().head(TOP_CITIES).index
    city_top = df["addr_city"].where(df["addr_city"].isin(top_cities), other="Other")
    df["addr_city_top"] = city_top.fillna("No-City").astype("category")

    df["dow"] = pd.to_datetime(df["creation_date"]).dt.dayofweek.astype("int8")
    df["hour"] = df["creation_time"].apply(_hour_of).astype("int8")

    df["log_price"] = np.log1p(df["total_price"].astype(float).clip(lower=0))
    df["log_delivery_cost"] = np.log1p(df["delivery_cost"].astype(float).clip(lower=0))
    df["has_addr"] = df["addr_city"].notna().astype("int8")
    df["credit_term_filled"] = df["credit_term"].fillna(0).astype("int16")
    # boolean -> int8 to keep LightGBM happy across pandas/numpy versions
    df["is_kaspi_delivery_int"] = df["is_kaspi_delivery"].fillna(False).astype(bool).astype("int8")
    df["pre_order_int"] = df["pre_order"].fillna(False).astype(bool).astype("int8")

    df["is_cancelled"] = (df["status"] == "CANCELLED").astype("int8")
    return df


# ---------------------------------------------------------------------------
# Descriptive EDA helpers
# ---------------------------------------------------------------------------

def cancel_rate_by(df: pd.DataFrame, col: str, min_n: int = 50) -> pd.DataFrame:
    g = (
        df.groupby(col, observed=True)
        .agg(n=("is_cancelled", "size"),
             n_cancelled=("is_cancelled", "sum"))
        .reset_index()
    )
    g["rate"] = g["n_cancelled"] / g["n"]
    return g[g["n"] >= min_n].sort_values("rate", ascending=False)


def price_bucket(df: pd.DataFrame, q: int = 5) -> pd.DataFrame:
    df = df.copy()
    df["price_bucket"] = pd.qcut(df["total_price"].astype(float),
                                 q=q, duplicates="drop").astype(str)
    return cancel_rate_by(df, "price_bucket", min_n=200).sort_values("price_bucket")


# ---------------------------------------------------------------------------
# Classifier
# ---------------------------------------------------------------------------

@dataclass
class CancellationModel:
    model: lgb.LGBMClassifier
    feature_cols: list[str]
    cat_features: list[str]
    test_index: pd.Index
    y_test: pd.Series
    y_proba: np.ndarray
    y_pred: np.ndarray
    metrics: dict[str, float]
    confusion: np.ndarray
    report_text: str


def train_classifier(
    df: pd.DataFrame,
    train_share: float = 0.8,
    threshold: float = 0.5,
    random_state: int = 42,
) -> CancellationModel:
    df = df.sort_values("creation_date").reset_index(drop=True)
    n = len(df)
    split = int(train_share * n)
    train_df = df.iloc[:split]
    test_df = df.iloc[split:]
    log.info(
        "Train rows: %d (cancel rate %.1f%%)  |  test rows: %d (cancel rate %.1f%%)",
        len(train_df), 100 * train_df["is_cancelled"].mean(),
        len(test_df),  100 * test_df["is_cancelled"].mean(),
    )

    X_train = train_df[ALL_FEATURES]
    y_train = train_df["is_cancelled"]
    X_test = test_df[ALL_FEATURES]
    y_test = test_df["is_cancelled"]

    model = lgb.LGBMClassifier(
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=30,
        feature_fraction=0.85,
        bagging_fraction=0.85,
        bagging_freq=5,
        class_weight="balanced",
        random_state=random_state,
        verbose=-1,
    )
    model.fit(X_train, y_train, categorical_feature=CATEGORICAL_FEATURES)

    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)

    metrics = {
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
        "pr_auc":  float(average_precision_score(y_test, y_proba)),
        "f1":        float(f1_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall":    float(recall_score(y_test, y_pred, zero_division=0)),
        "threshold": float(threshold),
        "positive_rate_test": float(y_test.mean()),
    }
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=["completed_or_other", "cancelled"], zero_division=0)
    log.info("Metrics: %s", {k: round(v, 3) for k, v in metrics.items()})

    return CancellationModel(
        model=model, feature_cols=ALL_FEATURES, cat_features=CATEGORICAL_FEATURES,
        test_index=test_df.index, y_test=y_test, y_proba=y_proba, y_pred=y_pred,
        metrics=metrics, confusion=cm, report_text=report,
    )


def feature_importance(model: lgb.LGBMClassifier, feature_cols: list[str]) -> pd.DataFrame:
    return (pd.DataFrame({"feature": feature_cols,
                          "importance": model.feature_importances_})
            .sort_values("importance", ascending=False)
            .reset_index(drop=True))


def shap_mean_abs(
    model: lgb.LGBMClassifier,
    X_sample: pd.DataFrame,
) -> pd.DataFrame:
    """Mean |SHAP value| per feature on a sample. Returns a sorted DataFrame.

    Uses TreeExplainer which is fast on LightGBM.
    """
    import shap  # local import — heavy
    explainer = shap.TreeExplainer(model)
    raw = explainer.shap_values(X_sample)
    # LightGBM binary classifier may return either a (n, p) array or a list
    # [class0, class1] depending on shap/lgbm versions. Pick the positive class.
    if isinstance(raw, list):
        sv = raw[1]
    elif raw.ndim == 3:
        sv = raw[..., 1]
    else:
        sv = raw
    mean_abs = np.abs(sv).mean(axis=0)
    return (pd.DataFrame({"feature": X_sample.columns, "mean_abs_shap": mean_abs})
            .sort_values("mean_abs_shap", ascending=False).reset_index(drop=True))
