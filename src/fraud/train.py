"""Pipeline de treino: gera dados, treina, escolhe limiar e salva relatórios.

Uso: python -m src.fraud.train
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from .data import generate_transactions
from .features import add_features
from .model import choose_threshold, metrics_at, pr_curve, predict_proba, save, train_model

ROOT = Path(__file__).resolve().parents[2]


def run(n: int = 100_000, model_path: str | None = None, reports_dir: str | None = None, n_estimators: int = 150) -> dict:
    model_path = Path(model_path or os.getenv("FRAUD_MODEL_PATH", ROOT / "models" / "fraud_model.joblib"))
    reports = Path(reports_dir or ROOT / "reports")
    (reports / "figures").mkdir(parents=True, exist_ok=True)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    df = generate_transactions(n)
    train_df, test_df = train_test_split(df, test_size=0.25, stratify=df["is_fraud"], random_state=42)
    # validação separada para escolher o limiar sem "olhar" o teste
    fit_df, val_df = train_test_split(train_df, test_size=0.25, stratify=train_df["is_fraud"], random_state=1)

    bundle = train_model(fit_df, n_estimators=n_estimators)
    val_scores = predict_proba(bundle, val_df.drop(columns=["is_fraud"]))
    threshold = choose_threshold(val_df["is_fraud"], val_scores, val_df["amount"])

    test_X = test_df.drop(columns=["is_fraud"])
    test_scores = predict_proba(bundle, test_X)
    model_metrics = metrics_at(test_df["is_fraud"], test_scores, test_df["amount"], threshold)

    # baseline ingênuo: "nunca é fraude" -> mostra por que acurácia engana
    dummy = DummyClassifier(strategy="most_frequent").fit(fit_df.drop(columns=["is_fraud"]), fit_df["is_fraud"])
    baseline_acc = accuracy_score(test_df["is_fraud"], dummy.predict(test_X))
    model_acc = accuracy_score(test_df["is_fraud"], test_scores >= threshold)

    # importância global
    importances = sorted(zip([n.replace("num__", "").replace("cat__merchant_category_", "categoria_") for n in bundle["feature_names"]], bundle["clf"].feature_importances_), key=lambda p: p[1], reverse=True)[:10]

    result = {
        "n_transactions": n,
        "fraud_rate": round(float(df["is_fraud"].mean()), 4),
        "baseline_accuracy_never_fraud": round(float(baseline_acc), 4),
        "model_accuracy": round(float(model_acc), 4),
        "model": model_metrics,
        "top_features": [{"feature": f, "importance": round(float(v), 4)} for f, v in importances],
    }

    # gráficos
    p, r, _ = pr_curve(test_df["is_fraud"], test_scores)
    plt.figure(figsize=(6, 4))
    plt.plot(r, p)
    plt.xlabel("Recall"); plt.ylabel("Precisão")
    plt.title(f"Curva Precisão x Recall (PR-AUC = {model_metrics['pr_auc']})")
    plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(reports / "figures" / "pr_curve.png", dpi=120); plt.close()

    plt.figure(figsize=(6, 4))
    names, vals = zip(*importances[::-1])
    plt.barh(names, vals)
    plt.title("Importância das variáveis (top 10)")
    plt.tight_layout()
    plt.savefig(reports / "figures" / "feature_importance.png", dpi=120); plt.close()

    bundle["threshold"] = threshold
    save(bundle, str(model_path))
    (reports / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    return result


if __name__ == "__main__":
    out = run()
    print(json.dumps(out, indent=2, ensure_ascii=False))
