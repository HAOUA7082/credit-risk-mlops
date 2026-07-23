from fastapi.testclient import TestClient

from src.app import app

client = TestClient(app)

VALID_PAYLOAD = {
    "person_age": 27,
    "person_income": 55000,
    "person_home_ownership": "RENT",
    "person_emp_length": 4.0,
    "loan_intent": "EDUCATION",
    "loan_grade": "B",
    "loan_amnt": 8000,
    "loan_int_rate": 11.5,
    "loan_percent_income": 0.15,
    "cb_person_default_on_file": "N",
    "cb_person_cred_hist_length": 5,
}


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict_valid_payload():
    response = client.post("/predict", json=VALID_PAYLOAD)
    assert response.status_code == 200
    body = response.json()
    assert body["loan_status"] in (0, 1)
    assert 0.0 <= body["default_probability"] <= 1.0
    assert body["risk_level"] in ("faible", "modéré", "élevé")


def test_predict_high_risk_profile():
    payload = dict(VALID_PAYLOAD)
    payload.update(
        {
            "person_income": 15000,
            "loan_amnt": 20000,
            "loan_percent_income": 0.8,
            "loan_grade": "G",
            "cb_person_default_on_file": "Y",
        }
    )
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    assert response.json()["default_probability"] > 0.3


def test_predict_invalid_age():
    payload = dict(VALID_PAYLOAD)
    payload["person_age"] = 10  # sous la limite ge=18
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_invalid_home_ownership():
    payload = dict(VALID_PAYLOAD)
    payload["person_home_ownership"] = "PALACE"  # valeur non autorisée
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
