"""Painel de análise de risco. Uso: streamlit run dashboard/app.py"""
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.fraud.data import CATEGORIES  # noqa: E402
from src.fraud.model import explain_one, load, predict_proba  # noqa: E402

st.set_page_config(page_title="Detector de Fraude", layout="wide")
st.title("Detector de fraude em transações")
st.caption("Projeto de portfólio com dados 100% sintéticos.")

metrics_path = ROOT / "reports" / "metrics.json"
model_path = ROOT / "models" / "fraud_model.joblib"
if not metrics_path.exists() or not model_path.exists():
    st.error("Rode primeiro: python -m src.fraud.train")
    st.stop()

m = json.loads(metrics_path.read_text())
mm = m["model"]

st.subheader("Desempenho no conjunto de teste")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Recall (fraudes pegas)", f"{mm['recall']:.1%}")
c2.metric("Precisão", f"{mm['precision']:.1%}")
c3.metric("Clientes legítimos sinalizados", f"{mm['legit_customers_flagged_pct']:.1%}")
c4.metric("Valor fraudado capturado", f"{mm['fraud_value_caught_pct']:.1%}")
st.info(
    f"Um modelo que diz 'nunca é fraude' teria {m['baseline_accuracy_never_fraud']:.1%} de acurácia e pegaria 0% das fraudes. "
    "Por isso o projeto usa precisão, recall e PR-AUC."
)

g1, g2 = st.columns(2)
g1.image(str(ROOT / "reports" / "figures" / "pr_curve.png"))
g2.image(str(ROOT / "reports" / "figures" / "feature_importance.png"))

st.subheader("Simulador de transação")
bundle = load(str(model_path))
a, b, c = st.columns(3)
amount = a.number_input("Valor (R$)", 1.0, 50000.0, 900.0)
avg = a.number_input("Ticket médio 30d (R$)", 1.0, 10000.0, 70.0)
hour = a.slider("Hora", 0, 23, 3)
cat = b.selectbox("Categoria", CATEGORIES, index=3)
intl = b.checkbox("Internacional", True)
present = b.checkbox("Cartão presente", False)
dist = b.number_input("Distância de casa (km)", 0.0, 12000.0, 4500.0)
n24 = c.number_input("Transações nas últimas 24h", 0, 50, 4)
age = c.number_input("Idade da conta (dias)", 0, 5000, 40)
dev = c.checkbox("Dispositivo novo", True)

row = pd.DataFrame([{
    "amount": amount, "avg_amount_30d": avg, "hour": hour, "day_of_week": 2,
    "merchant_category": cat, "is_international": int(intl), "card_present": int(present),
    "distance_from_home_km": dist, "tx_last_24h": int(n24), "account_age_days": int(age), "new_device": int(dev),
}])
prob = float(predict_proba(bundle, row)[0])
flagged = prob >= bundle["threshold"]
st.metric("Probabilidade de fraude", f"{prob:.1%}", "REVISAR" if flagged else "APROVAR", delta_color="inverse")
if flagged:
    st.write("**Principais motivos:**")
    for r in explain_one(bundle, row):
        st.write(f"- {r['factor']} (impacto {r['impact']:.3f})")
