import pytest
from fastapi.testclient import TestClient

from src.fraud import train

SUSPICIOUS = {
    "amount": 1500, "avg_amount_30d": 60, "hour": 3, "day_of_week": 2,
    "merchant_category": "eletronicos", "is_international": 1, "card_present": 0,
    "distance_from_home_km": 6000, "tx_last_24h": 5, "account_age_days": 20, "new_device": 1,
}
NORMAL = {
    "amount": 55, "avg_amount_30d": 60, "hour": 13, "day_of_week": 2,
    "merchant_category": "mercado", "is_international": 0, "card_present": 1,
    "distance_from_home_km": 3, "tx_last_24h": 1, "account_age_days": 2000, "new_device": 0,
}


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    import os
    tmp = tmp_path_factory.mktemp("m")
    os.environ["FRAUD_MODEL_PATH"] = str(tmp / "model.joblib")
    train.run(n=20_000, model_path=str(tmp / "model.joblib"), reports_dir=str(tmp / "reports"), n_estimators=40)
    from api import main
    main.get_bundle.cache_clear()
    return TestClient(main.app)


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_suspicious_scores_higher_than_normal(client):
    s = client.post("/predict", json=SUSPICIOUS).json()
    n = client.post("/predict", json=NORMAL).json()
    assert s["fraud_probability"] > n["fraud_probability"]
    assert s["decision"] == "revisar" and len(s["reasons"]) > 0
    assert n["decision"] == "aprovar"


def test_validation_error(client):
    bad = {**NORMAL, "hour": 99}
    assert client.post("/predict", json=bad).status_code == 422
