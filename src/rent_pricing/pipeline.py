"""Сборка единого sklearn-пайплайна предобработки и модели."""

import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from rent_pricing import config
from rent_pricing.transformers import QuantileClipper, RentCleaner, RentFeatureGenerator

BASE_NUMERIC = config.NUMERIC_RAW + config.BINARY_RAW
RATIO_NUMERIC = [
    "floor_rel",
    "is_first_floor",
    "is_last_floor",
    "living_share",
    "kitchen_share",
    "area_per_room",
    "is_studio",
    "is_highrise",
]
LOG_NUMERIC = ["log_total_area", "log_metro", "log_center"]


def numeric_columns(features: RentFeatureGenerator) -> list[str]:
    """Возвращает итоговый список числовых колонок для ColumnTransformer."""
    cols = list(BASE_NUMERIC)
    if features.add_ratios:
        cols += RATIO_NUMERIC
    if features.add_logs:
        cols += LOG_NUMERIC
    return cols


def build_preprocessor(
    features: RentFeatureGenerator | None = None,
    clip: bool = True,
    clip_q: tuple[float, float] = (0.001, 0.999),
    scale: bool = True,
    cleaner: RentCleaner | None = None,
) -> Pipeline:
    """Собирает пайплайн предобработки: очистка -> генерация фичей -> ColumnTransformer."""
    features = features or RentFeatureGenerator()
    num_cols = numeric_columns(features)
    cat_cols = list(config.CATEGORICAL_RAW)

    num_steps = []
    if clip:
        num_steps.append(("clipper", QuantileClipper(q_low=clip_q[0], q_high=clip_q[1])))
    num_steps.append(("imputer", SimpleImputer(strategy="median", add_indicator=True)))
    if scale:
        num_steps.append(("scaler", StandardScaler()))

    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), num_cols),
            ("cat", categorical_pipe, cat_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )

    return Pipeline([
        ("clean", cleaner if cleaner is not None else RentCleaner()),
        ("features", features),
        ("prep", column_transformer),
    ]).set_output(transform="pandas")


def build_model(
    regressor=None,
    preprocessor: Pipeline | None = None,
    log_target: bool = True,
):
    """Собирает полный пайплайн. При log_target=True обучается на ln(rent), прогноз возвращает в рублях."""
    pipe = Pipeline([
        ("preprocess", preprocessor if preprocessor is not None else build_preprocessor()),
        ("model", regressor if regressor is not None else Ridge(alpha=config.RIDGE_ALPHA)),
    ])
    if log_target:
        return TransformedTargetRegressor(
            regressor=pipe,
            func=np.log,
            inverse_func=np.exp,
            check_inverse=False,
        )
    return pipe
