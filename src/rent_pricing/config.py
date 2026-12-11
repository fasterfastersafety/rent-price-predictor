"""Константы, пути и описания признаков проекта."""

from pathlib import Path

RANDOM_STATE = 42

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
MODELS_DIR = ROOT / "models"

RAW_FILE = RAW_DIR / "rent_v02.csv"
DEFAULT_MODEL_PATH = MODELS_DIR / "best_model.joblib"
MODEL_INFO_PATH = MODELS_DIR / "model_info.json"

TEST_FRACTION = 0.15
VALID_FRACTION = 0.15

RIDGE_ALPHA = 0.1
RENT_ANOMALY_LIMIT = 300_000

TARGET = "rent_rub"
PREDICT_COL = "predicted_rent_rub"
ID_COL = "listing_id"
DEFAULT_SELLER_TYPE = "собственник"

NUMERIC_RAW = [
    "year_built",
    "floors_total",
    "floor",
    "rooms",
    "total_area",
    "living_area",
    "kitchen_area",
    "ceiling_height",
    "balcony",
    "metro_distance_m",
    "distance_to_center_km",
]

BINARY_RAW = [
    "elevator",
    "appliances",
    "pets_allowed",
]

CATEGORICAL_RAW = [
    "district",
    "house_type",
    "renovation",
    "furniture",
    "parking",
    "seller_type",
]

FEATURE_COLUMNS = NUMERIC_RAW + BINARY_RAW + CATEGORICAL_RAW

DISTRICTS = [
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

HOUSE_TYPES = [
    "панельный",
    "кирпичный",
    "монолитный",
    "блочный",
    "деревянный",
]

RENOVATION_TYPES = [
    "без ремонта",
    "косметический",
    "евроремонт",
    "дизайнерский",
]

FURNITURE_TYPES = [
    "нет",
    "частично",
    "полностью",
]

PARKING_TYPES = [
    "нет",
    "открытая",
    "подземная",
]

SELLER_TYPES = [
    "собственник",
    "агентство",
]

HOUSE_TYPE_MAP = {
    "панел": "панельный",
    "кирпич": "кирпичный",
    "монолит": "монолитный",
    "блочн": "блочный",
    "дерев": "деревянный",
}

DISTRICT_CANONICAL_MAP = {name.lower(): name for name in DISTRICTS}
