
from fastapi.testclient import TestClient

from src.predict import app


VALID_HOUSE_PAYLOAD = {
    "MedInc": 8.3252,
    "HouseAge": 41.0,
    "AveRooms": 6.9841,
    "AveBedrms": 1.0238,
    "Population": 322.0,
    "AveOccup": 2.5556,
    "Latitude": 37.88,
    "Longitude": -122.23
}


def test_health_endpoint():
    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200

    data = response.json()
    assert data["status"] == "healthy"
    assert data["model_loaded"] is True


def test_predict_valid_input():
    with TestClient(app) as client:
        response = client.post(
            "/predict",
            json=VALID_HOUSE_PAYLOAD
        )

    assert response.status_code == 200

    data = response.json()
    assert "predicted_house_value" in data
    assert "estimated_price_usd" in data
    assert data["currency_unit"] == "100k USD"

    assert 0.1 < data["predicted_house_value"] < 10.0


def test_predict_invalid_input():
    invalid_payload = VALID_HOUSE_PAYLOAD.copy()
    invalid_payload["MedInc"] = "banana"

    with TestClient(app) as client:
        response = client.post(
            "/predict",
            json=invalid_payload
        )

    assert response.status_code == 422
