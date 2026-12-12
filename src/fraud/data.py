"""Gerador de dados sintéticos de transações.

Os dados são 100% sintéticos: não há informação real de clientes ou bancos.
A fraude é rara (~1,5%) e depende de sinais plausíveis (valor muito acima do
habitual, madrugada, compra internacional, dispositivo novo, etc.).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CATEGORIES = ["mercado", "restaurante", "transporte", "eletronicos", "viagem", "saude", "servicos_digitais"]


def generate_transactions(n: int = 100_000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    avg_amount_30d = rng.lognormal(mean=4.2, sigma=0.5, size=n)  # ticket médio do cliente
    amount = avg_amount_30d * rng.lognormal(mean=0.0, sigma=0.7, size=n)
    hour = np.clip(rng.normal(14, 5, size=n), 0, 23).astype(int)
    day_of_week = rng.integers(0, 7, size=n)
    category = rng.choice(CATEGORIES, size=n, p=[0.28, 0.2, 0.15, 0.1, 0.05, 0.07, 0.15])
    is_international = rng.random(n) < 0.06
    card_present = rng.random(n) < 0.55
    distance_from_home_km = np.where(is_international, rng.uniform(500, 9000, n), rng.exponential(8, n))
    tx_last_24h = rng.poisson(1.5, size=n)
    account_age_days = rng.integers(10, 3650, size=n)
    new_device = rng.random(n) < 0.08

    ratio = amount / avg_amount_30d
    logit = 1.35 * (
        -7.0
        + 1.6 * np.log(np.clip(ratio, 0.2, None))
        + 2.6 * is_international
        + 2.4 * new_device
        + 1.6 * (~card_present)
        + 2.2 * ((hour <= 5) | (hour >= 23))
        + 0.45 * np.clip(tx_last_24h - 2, 0, None)
        + 0.0004 * distance_from_home_km
        + 1.2 * np.isin(category, ["eletronicos", "viagem", "servicos_digitais"])
        - 0.0006 * account_age_days
        + 1.5 * (new_device & (~card_present))  # interação típica de fraude online
    )
    prob = 1 / (1 + np.exp(-logit))
    is_fraud = (rng.random(n) < prob).astype(int)

    return pd.DataFrame(
        {
            "amount": amount.round(2),
            "avg_amount_30d": avg_amount_30d.round(2),
            "hour": hour,
            "day_of_week": day_of_week,
            "merchant_category": category,
            "is_international": is_international.astype(int),
            "card_present": card_present.astype(int),
            "distance_from_home_km": distance_from_home_km.round(1),
            "tx_last_24h": tx_last_24h,
            "account_age_days": account_age_days,
            "new_device": new_device.astype(int),
            "is_fraud": is_fraud,
        }
    )
