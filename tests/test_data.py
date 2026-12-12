from src.fraud.data import generate_transactions
from src.fraud.features import add_features


def test_generation_is_deterministic_and_imbalanced():
    a = generate_transactions(5000, seed=1)
    b = generate_transactions(5000, seed=1)
    assert a.equals(b)
    assert 0.003 < a["is_fraud"].mean() < 0.06  # fraude rara


def test_features_added():
    df = add_features(generate_transactions(100).drop(columns=["is_fraud"]))
    assert {"amount_ratio", "log_amount", "is_night"} <= set(df.columns)
    assert df["amount_ratio"].notna().all()
