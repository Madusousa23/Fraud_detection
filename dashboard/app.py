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

st.set_page_config(
    page_title="Sentinel | Inteligência antifraude",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="auto",
)

METRICS_PATH = ROOT / "reports" / "metrics.json"
MODEL_PATH = ROOT / "models" / "fraud_model.joblib"
PR_CURVE_PATH = ROOT / "reports" / "figures" / "pr_curve.png"
FEATURES_PATH = ROOT / "reports" / "figures" / "feature_importance.png"

st.markdown(
    """
    <style>
    :root {
        --ink: #e8eef8;
        --muted: #8d9bb2;
        --line: rgba(148, 163, 184, .14);
        --surface: #111a29;
        --accent: #55d6be;
    }
    html, body, [class*="css"] { font-family: 'Segoe UI', sans-serif; }
    .stApp { background: #0b1220; color: var(--ink); }
    [data-testid="stHeader"] { background: rgba(11, 18, 32, .85); }
    [data-testid="stSidebar"] {
        background: #0e1726;
        border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] > div:first-child { padding-top: 1.5rem; }
    .block-container { max-width: 1440px; padding-top: 2rem; padding-bottom: 3rem; }
    h1, h2, h3 { font-family: 'Segoe UI', sans-serif; letter-spacing: -.035em; }
    h1 { font-size: clamp(2rem, 3vw, 2.8rem) !important; }
    h2 { font-size: 1.45rem !important; }
    [data-testid="stMetric"] {
        background: linear-gradient(145deg, rgba(20, 32, 49, .96), rgba(15, 25, 40, .96));
        border: 1px solid var(--line);
        border-radius: 16px;
        padding: 18px 20px;
    }
    [data-testid="stMetricLabel"] p { color: var(--muted); font-size: .82rem; }
    [data-testid="stMetricValue"] { color: var(--ink); font-family: 'Space Grotesk', sans-serif; }
    [data-testid="stMetricDelta"] { font-size: .78rem; }
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(17, 26, 41, .72);
        border-color: var(--line);
        border-radius: 18px;
    }
    [data-testid="stTabs"] button { font-weight: 600; }
    [data-testid="stTabs"] button[aria-selected="true"] { color: var(--accent); }
    [data-testid="stTabs"] [data-baseweb="tab-highlight"] { background-color: var(--accent); }
    .hero {
        display: flex; justify-content: space-between; align-items: flex-start;
        gap: 24px; padding: 8px 0 25px;
    }
    .eyebrow {
        color: var(--accent); font-size: .73rem; font-weight: 700;
        letter-spacing: .14em; text-transform: uppercase; margin-bottom: 9px;
    }
    .hero-title {
        color: var(--ink); font: 700 clamp(2rem, 3vw, 2.8rem)/1.12 'Segoe UI', sans-serif;
        letter-spacing: -.045em; margin: 0;
    }
    .hero-copy { color: var(--muted); font-size: 1rem; margin-top: 11px; }
    .live-pill {
        white-space: nowrap; border: 1px solid rgba(85, 214, 190, .28);
        border-radius: 99px; padding: 8px 12px; color: #8be8d5;
        background: rgba(85, 214, 190, .08); font-size: .78rem; font-weight: 600;
        margin-top: 4px;
    }
    .sidebar-brand { color: var(--ink); font: 700 1.2rem 'Segoe UI', sans-serif; }
    .sidebar-brand span { color: var(--accent); }
    .sidebar-caption { color: var(--muted); font-size: .78rem; margin: 4px 0 20px; }
    .section-note { color: var(--muted); font-size: .88rem; margin-top: -8px; }
    .result-number { font: 700 2.5rem 'Space Grotesk', sans-serif; }
    .decision-badge {
        display: inline-block; border-radius: 10px; padding: 8px 12px;
        font: 700 1.05rem 'Segoe UI', sans-serif; letter-spacing: .04em;
    }
    .decision-review {
        color: #ffb4a9; border: 1px solid rgba(255, 119, 102, .3);
        background: rgba(255, 119, 102, .1);
    }
    .decision-approve {
        color: #8be8d5; border: 1px solid rgba(85, 214, 190, .3);
        background: rgba(85, 214, 190, .1);
    }
    .small-muted { color: var(--muted); font-size: .82rem; }
    @media (max-width: 768px) {
        .block-container {
            padding: 1.25rem 1rem 2rem;
        }
        .stHorizontalBlock {
            flex-wrap: wrap !important;
            gap: 1rem;
        }
        .stHorizontalBlock > [data-testid="stColumn"] {
            flex: 1 1 220px !important;
            min-width: min(100%, 220px) !important;
            width: auto !important;
        }
        [data-testid="stMetric"] {
            padding: 14px 16px;
        }
        .hero {
            flex-direction: column;
            gap: 12px;
            padding-bottom: 20px;
        }
        .live-pill {
            display: inline-block;
        }
    }
    @media (max-width: 480px) {
        .block-container {
            padding: 1rem .75rem 1.5rem;
        }
        .hero-title {
            font-size: 1.8rem;
        }
        .hero-copy {
            font-size: .9rem;
        }
        .eyebrow {
            font-size: .65rem;
            letter-spacing: .1em;
        }
        [data-testid="stMetricValue"] {
            font-size: 1.35rem;
        }
        [data-testid="stTabs"] button {
            padding: .5rem .4rem;
            font-size: .76rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

if not METRICS_PATH.exists() or not MODEL_PATH.exists():
    st.error("Modelo ou métricas não encontrados. Execute `python -m src.fraud.train` primeiro.")
    st.stop()

metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
model_metrics = metrics["model"]


@st.cache_resource
def load_model(model_path: str, modified_at: float):
    return load(model_path)


bundle = load_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime)

with st.sidebar:
    st.markdown('<div class="sidebar-brand"><span>◈</span> SENTINEL</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-caption">INTELIGÊNCIA ANTIFRAUDE</div>', unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("**Visão do modelo**")
    st.metric("Transações avaliadas", f"{metrics['n_transactions']:,}".replace(",", "."))
    st.metric("Limiar de revisão", f"{model_metrics['threshold']:.0%}")
    st.markdown("---")
    st.caption("Ambiente demonstrativo · Dados 100% sintéticos")
    st.caption("Modelo treinado para priorizar a captura de fraude sem ignorar o atrito de falsos alertas.")

st.markdown(
    """
    <div class="hero">
      <div>
        <div class="eyebrow">Centro de operações · risco transacional</div>
        <div class="hero-title">Inteligência para cada transação.</div>
        <div class="hero-copy">Acompanhe o desempenho do modelo e investigue sinais de fraude em tempo real.</div>
      </div>
      <div class="live-pill">● &nbsp; Modelo operacional</div>
    </div>
    """,
    unsafe_allow_html=True,
)

overview_tab, analyze_tab, model_tab = st.tabs(
    ["Visão geral", "Analisar transação", "Sobre o modelo"]
)

with overview_tab:
    st.subheader("Desempenho do modelo")
    st.markdown(
        '<div class="section-note">Resultados no conjunto de teste · valores demonstrativos</div>',
        unsafe_allow_html=True,
    )
    metric_columns = st.columns(4)
    metric_columns[0].metric("Fraudes detectadas", f"{model_metrics['recall']:.1%}", "Recall")
    metric_columns[1].metric("Alertas confirmados", f"{model_metrics['precision']:.1%}", "Precisão")
    metric_columns[2].metric("Valor fraudado capturado", f"{model_metrics['fraud_value_caught_pct']:.1%}")
    metric_columns[3].metric("PR-AUC", f"{model_metrics['pr_auc']:.3f}")

    st.write("")
    with st.container(border=True):
        st.markdown("#### Qualidade e impacto")
        impact_columns = st.columns([1.2, 1, 1])
        impact_columns[0].markdown("**Equilíbrio entre precisão e recall**")
        impact_columns[0].markdown(
            '<div class="small-muted">Acurácia isolada pode esconder o problema: como fraude é rara, '
            'um modelo que nunca alerta ainda teria alta acurácia.</div>',
            unsafe_allow_html=True,
        )
        impact_columns[1].metric("Legítimos sinalizados", f"{model_metrics['legit_customers_flagged_pct']:.1%}")
        impact_columns[2].metric("Acurácia do baseline", f"{metrics['baseline_accuracy_never_fraud']:.1%}", "Sem detectar fraudes")

    chart_columns = st.columns(2)
    with chart_columns[0]:
        with st.container(border=True):
            st.markdown("#### Curva precisão × recall")
            st.markdown('<div class="small-muted">Compromisso entre alertas corretos e fraudes encontradas.</div>', unsafe_allow_html=True)
            if PR_CURVE_PATH.exists():
                st.image(str(PR_CURVE_PATH), use_container_width=True)
            else:
                st.warning("Gráfico não encontrado. Execute o treinamento para gerá-lo.")
    with chart_columns[1]:
        with st.container(border=True):
            st.markdown("#### Sinais mais relevantes")
            st.markdown('<div class="small-muted">Importância global das variáveis para as decisões.</div>', unsafe_allow_html=True)
            if FEATURES_PATH.exists():
                st.image(str(FEATURES_PATH), use_container_width=True)
            else:
                st.warning("Gráfico não encontrado. Execute o treinamento para gerá-lo.")

with analyze_tab:
    st.subheader("Analisar uma transação")
    st.markdown(
        '<div class="section-note">Preencha os dados para estimar o risco e conhecer os fatores que influenciaram a decisão.</div>',
        unsafe_allow_html=True,
    )
    with st.container(border=True):
        with st.form("transaction_form"):
            st.markdown("#### Dados da compra")
            purchase_columns = st.columns(3)
            amount = purchase_columns[0].number_input(
                "Valor da transação (R$)", min_value=1.0, max_value=50000.0,
                value=900.0, step=50.0, help="Valor total da compra.",
            )
            average = purchase_columns[1].number_input(
                "Ticket médio em 30 dias (R$)", min_value=1.0, max_value=10000.0,
                value=700.0, step=25.0, help="Valor médio gasto pelo cliente no último mês.",
            )
            category = purchase_columns[2].selectbox(
                "Categoria do estabelecimento",
                CATEGORIES,
                format_func=lambda value: value.replace("_", " ").capitalize(),
                index=3,
            )

            st.markdown("#### Contexto e comportamento")
            context_columns = st.columns(3)
            hour = context_columns[0].slider("Hora da compra", 0, 23, 14, format="%d h")
            weekdays = ["Segunda", "Terça", "Quarta", "Quinta", "Sexta", "Sábado", "Domingo"]
            weekday = context_columns[1].selectbox("Dia da semana", weekdays, index=2)
            distance = context_columns[2].number_input(
                "Distância de casa (km)", min_value=0.0, max_value=12000.0,
                value=5.0, step=1.0,
            )

            behavior_columns = st.columns(3)
            transactions_24h = behavior_columns[0].number_input(
                "Transações nas últimas 24h", min_value=0, max_value=50, value=1,
            )
            account_age = behavior_columns[1].number_input(
                "Idade da conta (dias)", min_value=0, max_value=5000, value=900,
            )
            new_device = behavior_columns[2].checkbox("Dispositivo novo")

            payment_columns = st.columns(2)
            international = payment_columns[0].checkbox("Compra internacional")
            card_present = payment_columns[1].checkbox("Cartão presente na compra", value=True)

            submitted = st.form_submit_button(
                "Analisar risco  →", type="primary", use_container_width=True,
            )

    if submitted:
        row = pd.DataFrame([{
            "amount": amount,
            "avg_amount_30d": average,
            "hour": hour,
            "day_of_week": weekdays.index(weekday),
            "merchant_category": category,
            "is_international": int(international),
            "card_present": int(card_present),
            "distance_from_home_km": distance,
            "tx_last_24h": int(transactions_24h),
            "account_age_days": int(account_age),
            "new_device": int(new_device),
        }])
        probability = float(predict_proba(bundle, row)[0])
        flagged = probability >= bundle["threshold"]
        st.session_state["last_prediction"] = {
            "probability": probability,
            "flagged": flagged,
            "reasons": explain_one(bundle, row) if flagged else [],
            "threshold": float(bundle["threshold"]),
        }

    prediction = st.session_state.get("last_prediction")
    if prediction:
        st.write("")
        with st.container(border=True):
            result_columns = st.columns([1, 1, 1.3])
            result_columns[0].metric(
                "Probabilidade de fraude",
                f"{prediction['probability']:.1%}",
            )
            decision = "REVISAR" if prediction["flagged"] else "APROVAR"
            decision_class = "decision-review" if prediction["flagged"] else "decision-approve"
            result_columns[1].markdown("**Decisão recomendada**")
            result_columns[1].markdown(
                f'<div class="decision-badge {decision_class}">{decision}</div>',
                unsafe_allow_html=True,
            )
            result_columns[1].caption(f"Limiar de revisão: {prediction['threshold']:.0%}")
            result_columns[2].markdown("#### Por que esta decisão?")
            if prediction["flagged"] and prediction["reasons"]:
                for reason in prediction["reasons"]:
                    st.markdown(
                        f"- **{reason['factor'].capitalize()}** · impacto {reason['impact']:.3f}"
                    )
            elif prediction["flagged"]:
                st.info("A transação ultrapassou o limiar e deve ser revisada.")
            else:
                st.success("Os sinais avaliados estão abaixo do limiar de revisão.")
            st.caption("A recomendação apoia a análise; não substitui uma decisão operacional.")

with model_tab:
    st.subheader("Como funciona")
    st.markdown(
        '<div class="section-note">Um fluxo de machine learning explicável, avaliado com métricas adequadas a classes desbalanceadas.</div>',
        unsafe_allow_html=True,
    )
    stages = [
        ("01", "Dados sintéticos", "Transações geradas sem informações reais de clientes ou instituições."),
        ("02", "Engenharia de variáveis", "Sinais como valor relativo ao ticket médio, compras de madrugada e comportamento recente."),
        ("03", "Random Forest", "Classificador treinado com balanceamento para lidar com a baixa frequência de fraude."),
        ("04", "Limiar por custo", "Ponto de corte ajustado considerando fraude perdida e atrito de falsos alertas."),
        ("05", "Explicabilidade", "SHAP apresenta os principais fatores que elevaram o risco de uma transação."),
    ]
    for number, title, description in stages:
        with st.container(border=True):
            stage_columns = st.columns([0.15, 0.85])
            stage_columns[0].markdown(f"### `{number}`")
            stage_columns[1].markdown(f"**{title}**  \n{description}")

    st.info(
        f"O limiar atual é **{model_metrics['threshold']:.0%}**. "
        "Como os dados são sintéticos, os resultados ilustram a metodologia e não representam desempenho em produção."
    )
