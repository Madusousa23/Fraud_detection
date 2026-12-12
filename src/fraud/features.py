"""Engenharia de variáveis e pré-processamento."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

NUMERIC = [
    "amount", "amount_ratio", "log_amount", "is_night", "hour", "day_of_week",
    "is_international", "card_present", "distance_from_home_km",
    "tx_last_24h", "account_age_days", "new_device",
]
CATEGORICAL = ["merchant_category"]
RAW_COLUMNS = [
    "amount", "avg_amount_30d", "hour", "day_of_week", "merchant_category",
    "is_international", "card_present", "distance_from_home_km",
    "tx_last_24h", "account_age_days", "new_device",
]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["amount_ratio"] = out["amount"] / out["avg_amount_30d"].clip(lower=1.0)
    out["log_amount"] = np.log1p(out["amount"])
    out["is_night"] = ((out["hour"] <= 5) | (out["hour"] >= 23)).astype(int)
    return out


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("num", "passthrough", NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ]
    )
