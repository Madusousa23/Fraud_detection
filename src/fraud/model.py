"""Treino, escolha de limiar por custo de negócio e explicação por transação."""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve

from .features import add_features, build_preprocessor

# Custos usados para escolher o limiar de decisão (valores ilustrativos, em R$).
COST_FALSE_POSITIVE = 15.0  # atrito: cliente legítimo bloqueado / ligação de confirmação

FRIENDLY = {
    "amount": "valor da compra",
    "amount_ratio": "valor muito acima do habitual do cliente",
    "log_amount": "valor da compra",
    "is_night": "horário de madrugada",
    "hour": "horário da transação",
    "day_of_week": "dia da semana",
    "is_international": "compra internacional",
    "card_present": "cartão não presente (compra online/digitada)",
    "distance_from_home_km": "distância da residência do cliente",
    "tx_last_24h": "muitas transações nas últimas 24h",
    "account_age_days": "conta recente",
    "new_device": "dispositivo novo",
}


def train_model(df: pd.DataFrame, seed: int = 42, n_estimators: int = 150):
    X = add_features(df.drop(columns=["is_fraud"]))
    y = df["is_fraud"].values
    pre = build_preprocessor()
    Xt = pre.fit_transform(X)
    clf = RandomForestClassifier(
        n_estimators=n_estimators, max_depth=12, min_samples_leaf=5,
        class_weight="balanced_subsample", n_jobs=-1, random_state=seed,
    )
    clf.fit(Xt, y)
    return {"pre": pre, "clf": clf, "feature_names": list(pre.get_feature_names_out())}


def predict_proba(bundle, df: pd.DataFrame) -> np.ndarray:
    Xt = bundle["pre"].transform(add_features(df))
    return bundle["clf"].predict_proba(Xt)[:, 1]


def choose_threshold(y_true, scores, amounts) -> float:
    """Escolhe o limiar que minimiza o custo total: fraude perdida (valor da
    transação) + falsos positivos (custo fixo de atrito)."""
    y_true, scores, amounts = map(np.asarray, (y_true, scores, amounts))
    best_t, best_cost = 0.5, np.inf
    for t in np.linspace(0.05, 0.95, 91):
        flagged = scores >= t
        missed = (~flagged) & (y_true == 1)
        false_pos = flagged & (y_true == 0)
        cost = amounts[missed].sum() + COST_FALSE_POSITIVE * false_pos.sum()
        if cost < best_cost:
            best_t, best_cost = float(t), float(cost)
    return best_t


def metrics_at(y_true, scores, amounts, threshold) -> dict:
    y_true, scores, amounts = map(np.asarray, (y_true, scores, amounts))
    flagged = scores >= threshold
    tp = int((flagged & (y_true == 1)).sum())
    fp = int((flagged & (y_true == 0)).sum())
    fn = int((~flagged & (y_true == 1)).sum())
    tn = int((~flagged & (y_true == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    fraud_total = amounts[y_true == 1].sum()
    return {
        "threshold": round(float(threshold), 3),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "fraud_value_caught_pct": round(float(amounts[flagged & (y_true == 1)].sum() / fraud_total), 4) if fraud_total else 0.0,
        "legit_customers_flagged_pct": round(fp / (fp + tn), 4) if fp + tn else 0.0,
        "pr_auc": round(float(average_precision_score(y_true, scores)), 4),
    }


def pr_curve(y_true, scores):
    return precision_recall_curve(y_true, scores)


def explain_one(bundle, row: pd.DataFrame, top_k: int = 3) -> list[dict]:
    """Explica uma transação com SHAP: quais variáveis mais empurraram para fraude."""
    Xt = bundle["pre"].transform(add_features(row))
    explainer = shap.TreeExplainer(bundle["clf"])
    sv = explainer.shap_values(Xt)
    if isinstance(sv, list):          # versões antigas do shap
        contrib = np.asarray(sv[1])[0]
    else:
        sv = np.asarray(sv)
        contrib = sv[0, :, 1] if sv.ndim == 3 else sv[0]
    names = bundle["feature_names"]
    pairs = sorted(zip(names, contrib), key=lambda p: p[1], reverse=True)
    reasons, seen = [], set()
    for name, value in pairs:
        if value <= 0:
            break
        name = name.split("__", 1)[-1] if name.startswith("num__") else name
        label = FRIENDLY.get(name, name.replace("cat__merchant_category_", "categoria: "))
        if label in seen:
            continue
        seen.add(label)
        reasons.append({"factor": label, "impact": round(float(value), 4)})
        if len(reasons) == top_k:
            break
    return reasons


def save(bundle, path: str) -> None:
    joblib.dump(bundle, path)


def load(path: str):
    return joblib.load(path)
