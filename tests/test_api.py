"""Тесты эндпоинтов FastAPI."""

from fastapi.testclient import TestClient

from rent_pricing.api.app import create_app

SAMPLE_APARTMENT = {
    "district": "Центральный",
    "house_type": "монолитный",
    "year_built": 2018,
    "floors_total": 16,
    "floor": 9,
    "elevator": True,
    "rooms": 2,
    "total_area": 54.5,
    "living_area": 31.0,
    "kitchen_area": 11.5,
    "ceiling_height": 2.8,
    "balcony": 1,
    "renovation": "евроремонт",
    "furniture": "полностью",
    "appliances": True,
    "parking": "подземная",
    "pets_allowed": False,
    "metro_distance_m": 650,
    "distance_to_center_km": 3.2,
}


def test_health_and_model_info():
    with TestClient(create_app()) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["model_loaded"] is True

        info_resp = client.get("/model-info")
        assert info_resp.status_code == 200
        info = info_resp.json()
        assert info["test_metrics"]["R2"] > 0.85


def test_index_demo_page():
    with TestClient(create_app()) as client:
        resp = client.get("/")
        assert resp.status_code == 200
        assert "Оценка аренды квартиры" in resp.text


def test_predict_single_batch_and_boundary_values():
    with TestClient(create_app()) as client:
        resp = client.post("/predict", json=SAMPLE_APARTMENT)
        assert resp.status_code == 200
        data = resp.json()
        assert data["currency"] == "RUB"
        assert 15_000 <= data["predicted_rent_rub"] <= 150_000
        assert data["price_range_rub"][0] <= data["predicted_rent_rub"] <= data["price_range_rub"][1]

        # Граничные значения min из HTML-формы (total_area=8.0, living_area=5.0) должны проходить без 422
        tiny_studio = {
            **SAMPLE_APARTMENT,
            "district": "Южный",
            "rooms": 0,
            "total_area": 8.0,
            "living_area": 5.0,
            "kitchen_area": 0.0,
            "renovation": "косметический",
        }
        assert client.post("/predict", json=tiny_studio).status_code == 200

        batch_resp = client.post("/predict/batch", json={"items": [SAMPLE_APARTMENT, tiny_studio]})
        assert batch_resp.status_code == 200
        batch = batch_resp.json()
        assert batch["count"] == 2
        assert batch["predictions"][0]["predicted_rent_rub"] > batch["predictions"][1]["predicted_rent_rub"]


def test_predict_validation_errors():
    with TestClient(create_app()) as client:
        invalid_floor = {**SAMPLE_APARTMENT, "floor": 20, "floors_total": 10}
        assert client.post("/predict", json=invalid_floor).status_code == 422

        invalid_area = {**SAMPLE_APARTMENT, "total_area": -15.0}
        assert client.post("/predict", json=invalid_area).status_code == 422

        invalid_living = {**SAMPLE_APARTMENT, "living_area": 60.0, "total_area": 50.0}
        assert client.post("/predict", json=invalid_living).status_code == 422

        # Опечатка в имени поля должна отклоняться (extra="forbid"), а не молча игнорироваться
        unknown_field = {**SAMPLE_APARTMENT, "renovaton": "евроремонт"}
        assert client.post("/predict", json=unknown_field).status_code == 422
