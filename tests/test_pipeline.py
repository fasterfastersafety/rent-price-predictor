"""Тесты трансформеров предобработки, CLI-валидации и сервиса инференса."""

import numpy as np
import pandas as pd
import pytest

from rent_pricing import config
from rent_pricing.data_io import to_binary
from rent_pricing.inference import RentPricePredictor, _validate_cli_payload
from rent_pricing.transformers import RentCleaner, RentFeatureGenerator


def test_rent_cleaner_handles_typed_and_raw_csv_inputs():
    raw_df = pd.DataFrame([
        {
            "district": "центральный",
            "house_type": "Кирпичный дом",
            "year_built": "2 018",
            "floors_total": "16",
            "floor": "9",
            "elevator": "Да",
            "rooms": "2",
            "total_area": "54,5",
            "living_area": "31,0",
            "kitchen_area": "11,5",
            "ceiling_height": "2,8",
            "balcony": "1",
            "renovation": "Евроремонт",
            "furniture": "Полностью",
            "appliances": "1.0",
            "parking": "Подземная",
            "pets_allowed": "0.0",
            "metro_distance_m": "650",
            "distance_to_center_km": "3,2",
        },
        {
            "district": "Центральный",
            "house_type": "кирпичный",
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
            "metro_distance_m": 650.0,
            "distance_to_center_km": 3.2,
        },
    ])

    cleaned = RentCleaner().fit_transform(raw_df)
    pd.testing.assert_series_equal(cleaned.iloc[0], cleaned.iloc[1], check_names=False)
    assert cleaned.loc[0, "district"] == "Центральный"
    assert cleaned.loc[0, "house_type"] == "кирпичный"
    assert cleaned.loc[0, "seller_type"] == config.DEFAULT_SELLER_TYPE


def test_to_binary_handles_float_strings():
    s = pd.Series(["1.0", "0.0", "1,0", "0,0", "Да", "Нет", ""])
    res = to_binary(s)
    assert res.iloc[:6].tolist() == [1.0, 0.0, 1.0, 0.0, 1.0, 0.0]
    assert np.isnan(res.iloc[6])


def test_rent_cleaner_fixes_typos_without_corrupting_euro_layouts():
    df = pd.DataFrame([
        {
            # Настоящая опечатка x10: студия 240 -> 24 м²
            "rooms": 0,
            "total_area": 240.0,
            "living_area": 17.0,
            "kitchen_area": None,
            "floors_total": 12,
            "floor": 15,
            "elevator": True,
            "appliances": True,
            "pets_allowed": False,
            "metro_distance_m": 1000,
            "distance_to_center_km": 5.0,
            "house_type": "панельн.",
        },
        {
            # Реальная современная евро-планировка (75 м², спальни 22 м², кухня-гостиная 30 м²):
            # total/living = 3.41 > 3.0, но делить на 10 НЕЛЬЗЯ (7.5 < 22)
            "rooms": 2,
            "total_area": 75.0,
            "living_area": 22.0,
            "kitchen_area": 30.0,
            "floors_total": 20,
            "floor": 10,
            "elevator": True,
            "appliances": True,
            "pets_allowed": True,
            "metro_distance_m": 500,
            "distance_to_center_km": 3.0,
            "house_type": "монолитный",
        },
    ])
    cleaned = RentCleaner().fit_transform(df)
    assert cleaned.loc[0, "total_area"] == pytest.approx(24.0)
    assert cleaned.loc[0, "kitchen_area"] == pytest.approx(0.0)
    assert np.isnan(cleaned.loc[0, "floor"])
    assert cleaned.loc[0, "house_type"] == "панельный"

    # Евро-квартира должна сохранить исходные 75 м² и жилую 22 м²
    assert cleaned.loc[1, "total_area"] == pytest.approx(75.0)
    assert cleaned.loc[1, "living_area"] == pytest.approx(22.0)


def test_feature_generator_preserves_nan_on_missing_inputs():
    df = pd.DataFrame([
        {
            "district": "Ленинский",
            "house_type": "монолитный",
            "year_built": 2020,
            "floors_total": None,
            "floor": 5,
            "elevator": True,
            "rooms": None,
            "total_area": 40.0,
            "living_area": 20.0,
            "kitchen_area": 10.0,
            "ceiling_height": 2.7,
            "balcony": 1,
            "renovation": "евроремонт",
            "furniture": "полностью",
            "appliances": True,
            "parking": "открытая",
            "pets_allowed": False,
            "metro_distance_m": 500,
            "distance_to_center_km": 4.0,
        }
    ])
    cleaned = RentCleaner().fit_transform(df)
    featured = RentFeatureGenerator().fit_transform(cleaned)
    assert np.isnan(featured.loc[0, "is_last_floor"])
    assert np.isnan(featured.loc[0, "is_studio"])
    assert np.isnan(featured.loc[0, "is_highrise"])
    assert featured.loc[0, "living_share"] == pytest.approx(0.5)
    assert featured.loc[0, "log_total_area"] == pytest.approx(np.log1p(40.0))


def test_predictor_handles_empty_and_fixes_seller_type():
    predictor = RentPricePredictor()
    assert predictor.predict_batch([]) == []
    assert len(predictor.predict_dataframe(pd.DataFrame())) == 0

    sample = {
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
    price = predictor.predict_one(sample)
    assert 15_000 <= price <= 150_000

    price_with_agency = predictor.predict_one({**sample, "seller_type": "агентство"})
    assert price == pytest.approx(price_with_agency)


def test_cli_single_payload_validation_catches_typos():
    with pytest.raises(SystemExit):
        _validate_cli_payload({"totl_area": 55.0})
