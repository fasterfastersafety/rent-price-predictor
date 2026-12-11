"""FastAPI-приложение для оценки стоимости аренды квартир."""

from __future__ import annotations

from contextlib import asynccontextmanager
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from rent_pricing import __version__, config
from rent_pricing.api.schemas import (
    ApartmentFeatures,
    BatchPredictionRequest,
    BatchPredictionResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictionResponse,
)
from rent_pricing.inference import RentPricePredictor

STATIC_DIR = Path(__file__).resolve().parent / "static"


def _resolve_model_path() -> Path:
    env_path = os.getenv("MODEL_PATH")
    return Path(env_path) if env_path else config.DEFAULT_MODEL_PATH


def _resolve_info_path() -> Path:
    env_path = os.getenv("MODEL_INFO_PATH")
    return Path(env_path) if env_path else config.MODEL_INFO_PATH


def create_app() -> FastAPI:
    """Фабрика FastAPI-приложения с загрузкой модели в lifespan."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        model_path = _resolve_model_path()
        info_path = _resolve_info_path()
        app.state.predictor = RentPricePredictor(model_path=model_path, info_path=info_path)
        yield
        app.state.predictor = None

    app = FastAPI(
        title="Rent Price Predictor API",
        description="REST API для оценки рыночной стоимости месячной аренды квартир в рублях.",
        version=__version__,
        lifespan=lifespan,
    )

    def _get_predictor() -> RentPricePredictor:
        predictor: RentPricePredictor | None = getattr(app.state, "predictor", None)
        if predictor is None:
            raise HTTPException(status_code=503, detail="Модель не загружена")
        return predictor

    def _format_prediction(predictor: RentPricePredictor, exact_price: float) -> PredictionResponse:
        rounded = int(round(exact_price / 100.0) * 100)
        low, high = predictor.estimate_range(exact_price)
        return PredictionResponse(
            predicted_rent_rub=rounded,
            predicted_rent_exact=exact_price,
            price_range_rub=[low, high],
        )

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def index() -> HTMLResponse:
        html_path = STATIC_DIR / "index.html"
        if not html_path.exists():
            raise HTTPException(status_code=404, detail="Демо-страница не найдена")
        return HTMLResponse(content=html_path.read_text(encoding="utf-8"))

    @app.get("/health", response_model=HealthResponse, tags=["Сервис"])
    async def health() -> HealthResponse:
        loaded = getattr(app.state, "predictor", None) is not None
        return HealthResponse(status="ok" if loaded else "degraded", model_loaded=loaded, version=__version__)

    @app.get("/model-info", response_model=ModelInfoResponse, tags=["Сервис"])
    async def model_info() -> ModelInfoResponse:
        predictor = _get_predictor()
        info = predictor.info
        return ModelInfoResponse(
            version=str(info.get("version", __version__)),
            model=str(info.get("model", "Ridge Pipeline")),
            trained_at_utc=info.get("trained_at_utc"),
            trained_on_rows=info.get("trained_on_rows"),
            validation_metrics=info.get("validation_metrics", {}),
            test_metrics=info.get("test_metrics", {}),
            environment=info.get("environment", {}),
        )

    @app.post("/predict", response_model=PredictionResponse, tags=["Прогноз"])
    async def predict(apartment: ApartmentFeatures) -> PredictionResponse:
        predictor = _get_predictor()
        exact = predictor.predict_one(apartment.model_dump())
        return _format_prediction(predictor, exact)

    @app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Прогноз"])
    async def predict_batch(payload: BatchPredictionRequest) -> BatchPredictionResponse:
        predictor = _get_predictor()
        records = [item.model_dump() for item in payload.items]
        exact_prices = predictor.predict_batch(records)
        results = [_format_prediction(predictor, p) for p in exact_prices]
        return BatchPredictionResponse(count=len(results), predictions=results)

    return app


app = create_app()
