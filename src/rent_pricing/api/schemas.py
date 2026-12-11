"""Pydantic-схемы запросов и ответов REST API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

DistrictType = Literal[
    "Железнодорожный",
    "Заречный",
    "Кировский",
    "Ленинский",
    "Лесной",
    "Октябрьский",
    "Первомайский",
    "Промышленный",
    "Северный",
    "Советский",
    "Центральный",
    "Южный",
]

HouseType = Literal[
    "панельный",
    "кирпичный",
    "монолитный",
    "блочный",
    "деревянный",
]

RenovationType = Literal[
    "без ремонта",
    "косметический",
    "евроремонт",
    "дизайнерский",
]

FurnitureType = Literal[
    "нет",
    "частично",
    "полностью",
]

ParkingType = Literal[
    "нет",
    "открытая",
    "подземная",
]


class ApartmentFeatures(BaseModel):
    """Характеристики квартиры для расчёта рыночной стоимости аренды."""

    district: DistrictType | None = Field(default=None, description="Административный район города")
    house_type: HouseType = Field(description="Материал стен дома")
    year_built: int | None = Field(default=None, ge=1900, le=2030, description="Год постройки дома")
    floors_total: int = Field(ge=1, le=100, description="Этажность дома")
    floor: int = Field(ge=1, le=100, description="Этаж квартиры")
    elevator: bool = Field(description="Наличие лифта в доме")

    rooms: int = Field(ge=0, le=10, description="Число комнат (0 — студия)")
    total_area: float = Field(ge=8.0, le=500.0, description="Общая площадь, м²")
    living_area: float | None = Field(default=None, ge=5.0, le=450.0, description="Жилая площадь, м²")
    kitchen_area: float | None = Field(default=None, ge=0.0, le=150.0, description="Площадь кухни, м²")
    ceiling_height: float | None = Field(default=None, ge=2.0, le=6.0, description="Высота потолков, м")
    balcony: int | None = Field(default=0, ge=0, le=5, description="Количество балконов / лоджий")

    renovation: RenovationType | None = Field(default=None, description="Состояние ремонта")
    furniture: FurnitureType | None = Field(default=None, description="Меблированность")
    appliances: bool = Field(description="Наличие бытовой техники")
    parking: ParkingType | None = Field(default=None, description="Тип парковки")
    pets_allowed: bool = Field(default=False, description="Можно ли с домашними животными")

    metro_distance_m: float = Field(ge=0.0, le=30_000.0, description="Расстояние до метро, м")
    distance_to_center_km: float = Field(ge=0.0, le=60.0, description="Расстояние до центра города, км")

    @model_validator(mode="after")
    def validate_physics(self) -> ApartmentFeatures:
        if self.floor > self.floors_total:
            raise ValueError("Этаж квартиры не может превышать этажность дома")
        if self.living_area is not None and self.living_area >= self.total_area:
            raise ValueError("Жилая площадь должна быть меньше общей площади")
        if self.kitchen_area is not None and self.kitchen_area >= self.total_area:
            raise ValueError("Площадь кухни должна быть меньше общей площади")
        return self

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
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
        },
    )


class PredictionResponse(BaseModel):
    """Результат прогноза для одной квартиры."""

    predicted_rent_rub: int = Field(description="Рекомендуемая стоимость аренды (округлено до 100 ₽)")
    predicted_rent_exact: float = Field(description="Точное значение прогноза модели, ₽")
    price_range_rub: list[int] = Field(description="Ориентировочный рыночный диапазон [мин, макс], ₽")
    currency: str = Field(default="RUB", description="Валюта расчёта")


class BatchPredictionRequest(BaseModel):
    """Запрос пакетного прогноза."""

    items: list[ApartmentFeatures] = Field(min_length=1, max_length=1000, description="Список квартир")


class BatchPredictionResponse(BaseModel):
    """Ответ пакетного прогноза."""

    count: int = Field(description="Количество обработанных объявлений")
    predictions: list[PredictionResponse] = Field(description="Список прогнозов в исходном порядке")


class HealthResponse(BaseModel):
    """Статус сервиса."""

    status: str
    model_loaded: bool
    version: str


class ModelInfoResponse(BaseModel):
    """Метаданные и метрики загруженной модели."""

    version: str
    model: str
    trained_at_utc: str | None = None
    trained_on_rows: int | None = None
    validation_metrics: dict[str, float] = Field(default_factory=dict)
    test_metrics: dict[str, float] = Field(default_factory=dict)
    environment: dict[str, Any] = Field(default_factory=dict)
