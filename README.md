# Detector de Fraude em Transações (ML + API + Painel)

Sistema que pontua transações financeiras, decide entre **aprovar** ou **revisar** e explica os principais motivos de cada alerta. Feito com dados 100% sintéticos e ferramentas gratuitas e open source.

> Foco do projeto: tratar fraude como um problema de **negócio** (dados desbalanceados, custo de erro, explicabilidade), não só de acurácia.

## Resultados (conjunto de teste, 25 mil transações, ~2% de fraude)

| Métrica | Valor |
|---|---|
| Recall (fraudes detectadas) | **86,2%** |
| Valor fraudado capturado | **87,1%** |
| Precisão | 31,4% |
| Clientes legítimos sinalizados | 3,9% |
| PR-AUC | 0,55 |

**Por que não usar acurácia?** Um modelo que responde "nunca é fraude" teria **97,98%** de acurácia e detectaria **0%** das fraudes. Por isso o projeto avalia precisão, recall e PR-AUC.

![Curva Precisão x Recall](reports/figures/pr_curve.png)
![Importância das variáveis](reports/figures/feature_importance.png)

## Como funciona

1. **Dados** (`src/fraud/data.py`): gerador sintético com fraude rara e sinais plausíveis (valor muito acima do habitual, madrugada, compra internacional, dispositivo novo, cartão não presente).
2. **Variáveis** (`src/fraud/features.py`): razão valor/ticket médio, log do valor, indicador de madrugada.
3. **Modelo** (`src/fraud/model.py`): Random Forest com `class_weight="balanced_subsample"` para lidar com o desbalanceamento.
4. **Limiar por custo**: o ponto de corte é escolhido em um conjunto de validação separado, minimizando *valor de fraude perdida + custo de atrito por falso positivo* (R$ 15, ilustrativo).
5. **Explicabilidade**: SHAP indica os 3 fatores que mais pesaram em cada alerta.
6. **API** (`api/main.py`): FastAPI com validação de entrada (Pydantic) e documentação automática.
7. **Painel** (`dashboard/app.py`): métricas, gráficos e simulador de transações (Streamlit).

## Como rodar

```bash
# Linux/macOS
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python -m src.fraud.train
pytest -q
uvicorn api.main:app --reload
streamlit run dashboard/app.py
```

No Windows PowerShell, use o Python do ambiente virtual para instalar as dependências e executar os comandos:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

.\.venv\Scripts\python.exe -m src.fraud.train
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m uvicorn api.main:app --reload
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py
```

Com Docker (opcional, gratuito): `docker build -t fraud-api . && docker run -p 8000:8000 fraud-api`

### Exemplo de chamada

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "amount": 1500, "avg_amount_30d": 60, "hour": 3, "day_of_week": 2,
  "merchant_category": "eletronicos", "is_international": 1, "card_present": 0,
  "distance_from_home_km": 6000, "tx_last_24h": 5, "account_age_days": 20, "new_device": 1
}'
```

Resposta:

```json
{
  "fraud_probability": 0.9327,
  "decision": "revisar",
  "threshold": 0.37,
  "reasons": [
    {"factor": "compra internacional", "impact": 0.1041},
    {"factor": "dispositivo novo", "impact": 0.1003},
    {"factor": "distância da residência do cliente", "impact": 0.0898}
  ]
}
```

## Estrutura

```
src/fraud/    dados, variáveis, modelo, treino
api/          API FastAPI
dashboard/    painel Streamlit
tests/        testes de dados e da API (pytest)
reports/      métricas e gráficos gerados
.github/      CI com GitHub Actions (gratuito em repositórios públicos)
```

## Limitações e próximos passos

- Os dados são sintéticos: os números mostram a metodologia, não o desempenho em produção.
- Os custos usados no limiar são ilustrativos; em um banco real viriam da área de risco.
- Em produção seria preciso monitorar *drift*, retreinar periodicamente e tratar atraso na confirmação dos rótulos.
- Próximos passos: comparar com Gradient Boosting, adicionar features de histórico por cliente e detecção de anomalias em séries temporais (mesma ideia da manutenção preditiva).

## Autora

Maria Eduarda Sousa dos Santos · [GitHub](https://github.com/Madusousa23) · [LinkedIn](https://linkedin.com/in/maria-eduarda-santos-tecnologia)

Licença MIT.
