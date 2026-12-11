# Rent Price Predictor

Пет-проект по классическому ML: воспроизводимый пайплайн оценки рыночной стоимости месячной аренды квартир (`scikit-learn`), обёрнутый в REST API на FastAPI и Docker.

## Возможности
- **Воспроизводимый ML-пайплайн** (`scikit-learn`): детерминированная очистка, генерация доменных признаков, винзоризация выбросов, масштабирование, One-Hot Encoding и `Ridge`-регрессия на логарифмированной цене (`TransformedTargetRegressor`).
- **Обучение одной командой** (`train.py`): чтение сырого датасета, удаление дублей и ценовых аномалий, оценка на `valid` и отложенном `test`, экспорт модели и метаданных.
- **Инференс на новых данных** (`inference.py`): одиночный прогноз по JSON и пакетный прогноз по CSV без колонки `rent_rub`.
- **REST API на FastAPI** с валидацией через Pydantic, автодокументацией Swagger (`/docs`) и встроенной веб-формой для демо (`/`).
- **Упаковка в Docker** (`Dockerfile` + `docker-compose.yml`).

> На этапе обучения модель учитывает признак `seller_type` (`собственник` / `агентство`), чтобы отделить агентскую наценку, а при инференсе новых объявлений значение фиксируется на `"собственник"` и не требует ввода от пользователя.

---

## Качество модели

Обучена на `10 169` объявлениях (`train + validation` без ценовых аномалий `≥ 300 000 ₽`) на 20 признаках.

| Выборка | R² | MAE, ₽ | RMSE, ₽ | MedAE, ₽ | MAPE |
|---|:---:|:---:|:---:|:---:|:---:|
| Validation | 0.8905 | 3 652.51 | 5 497.25 | 2 374.44 | 13.53% |
| **Test (отложенный)** | **0.8878** | **3 729.50** | **5 706.84** | **2 463.99** | **13.52%** |

---

## Структура проекта

```text
rent-price-predictor/
├── Dockerfile                 # Контейнер сервиса на python:3.12-slim
├── docker-compose.yml         # Запуск API одной командой
├── pyproject.toml             # Конфигурация пакета и pytest
├── requirements.txt           # Зависимости продакшна (Docker / API)
├── requirements-dev.txt       # Зависимости для разработки, тестов и ноутбуков
├── data/                      # Локальные данные для обучения (исключены из Git)
│   └── raw/rent_v02.csv
├── models/
│   ├── best_model.joblib      # Обученный sklearn-пайплайн
│   └── model_info.json        # Метаданные и метрики модели
├── notebooks/
│   ├── 01_eda.ipynb           # Аудит данных и EDA
│   ├── 02_features.ipynb      # Предобработка и инженерия признаков
│   └── 03_modeling.ipynb      # Сравнение моделей и анализ остатков
├── src/rent_pricing/
│   ├── config.py              # Константы, пути и списки признаков
│   ├── data_io.py             # Чтение CSV и парсинг форматов
│   ├── metrics.py             # Метрики регрессии
│   ├── plots.py               # Визуализация и сегментный анализ для ноутбуков
│   ├── transformers.py        # RentCleaner, RentFeatureGenerator, QuantileClipper
│   ├── pipeline.py            # Сборка пайплайна
│   ├── train.py               # CLI обучения модели
│   ├── inference.py           # CLI инференса (single / batch)
│   └── api/
│       ├── app.py             # FastAPI-приложение
│       ├── schemas.py         # Pydantic-схемы и валидация
│       └── static/index.html  # Демо-форма оценки аренды
└── tests/
    ├── test_pipeline.py       # Тесты предобработки и инференса
    └── test_api.py            # Тесты REST API
```

---

## Быстрый старт в Docker

```bash
docker compose up --build
```

После запуска доступны:
- Веб-форма для демо: `http://localhost:8000/`
- Swagger UI: `http://localhost:8000/docs`
- Healthcheck: `http://localhost:8000/health`

---

## Локальный запуск (Python 3.12)

### 1. Установка зависимостей
```bash
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements-dev.txt
pip install --no-deps -e .
```

### 2. Обучение модели
```bash
python -m rent_pricing.train
```

### 3. Запуск REST API
```bash
uvicorn rent_pricing.api.app:app --reload --port 8000
```

### 4. CLI-инференс на новых данных

Одиночный прогноз из JSON:
```bash
python -m rent_pricing.inference single --json "{\"district\": \"Центральный\", \"house_type\": \"монолитный\", \"year_built\": 2018, \"floors_total\": 16, \"floor\": 9, \"elevator\": true, \"rooms\": 2, \"total_area\": 54.5, \"living_area\": 31.0, \"kitchen_area\": 11.5, \"ceiling_height\": 2.8, \"balcony\": 1, \"renovation\": \"евроремонт\", \"furniture\": \"полностью\", \"appliances\": true, \"parking\": \"подземная\", \"pets_allowed\": false, \"metro_distance_m\": 650, \"distance_to_center_km\": 3.2}"
```

Пакетный прогноз по новому CSV-файлу:
```bash
python -m rent_pricing.inference batch --input new_apartments.csv --output predictions.csv
```

### 5. Запуск автотестов
```bash
pytest -v
```

---

## Основные эндпоинты API

| Метод | Путь | Описание |
|---|---|---|
| `GET` | `/` | Веб-форма для интерактивного расчёта стоимости |
| `GET` | `/health` | Проверка статуса сервиса и загрузки модели |
| `GET` | `/model-info` | Метаданные и метрики обученной модели |
| `POST` | `/predict` | Расчёт стоимости аренды для одной квартиры |
| `POST` | `/predict/batch` | Пакетный расчёт для списка квартир (до 1000 шт.) |

Пример запроса к `POST /predict`:
```json
{
  "district": "Центральный",
  "house_type": "монолитный",
  "year_built": 2018,
  "floors_total": 16,
  "floor": 9,
  "elevator": true,
  "rooms": 2,
  "total_area": 54.5,
  "living_area": 31.0,
  "kitchen_area": 11.5,
  "ceiling_height": 2.8,
  "balcony": 1,
  "renovation": "евроремонт",
  "furniture": "полностью",
  "appliances": true,
  "parking": "подземная",
  "pets_allowed": false,
  "metro_distance_m": 650,
  "distance_to_center_km": 3.2
}
```
