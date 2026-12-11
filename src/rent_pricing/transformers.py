"""Трансформеры предобработки и генерации признаков."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from rent_pricing import config
from rent_pricing.data_io import to_binary, to_number


def _to_object_nan(series: pd.Series) -> pd.Series:
    return series.astype(object).where(series.notna(), np.nan)


def _normalize_text(series: pd.Series) -> pd.Series:
    s = series.astype("string").str.strip().str.lower()
    return _to_object_nan(s.mask(s == ""))


def _normalize_district(series: pd.Series) -> pd.Series:
    s = series.astype("string").str.strip()
    s = s.mask(s == "")
    mapped = s.str.lower().map(config.DISTRICT_CANONICAL_MAP)
    return _to_object_nan(mapped.fillna(s))


def _normalize_house_type(series: pd.Series) -> pd.Series:
    s = _normalize_text(series)
    out = pd.Series(np.nan, index=s.index, dtype=object)
    starts = s.fillna("").astype(str)
    for stem, canonical in config.HOUSE_TYPE_MAP.items():
        out[starts.str.startswith(stem)] = canonical
    return out


class RentCleaner(TransformerMixin, BaseEstimator):
    """Приводит входные данные (сырой CSV или типизированный DataFrame) к единой схеме.

    Выполняет только детерминированную очистку и исправление физических противоречий:
      - парсинг чисел, бинарных флагов и категорий;
      - подстановка значения seller_type по умолчанию, если колонка отсутствует или пуста;
      - исправление опечатки разрядности total_area (×10) с проверкой физической правдоподобности;
      - кухня у студии (rooms=0) -> 0, скрытый пропуск (kitchen_area=0 при rooms>0) -> NaN;
      - обнуление в NaN физически невозможных значений (floor > floors_total, living >= total).
    """

    def __init__(
        self,
        area_ratio_limit: float | None = 3.0,
        area_per_room_limit: float | None = 100.0,
        min_typo_raw_area: float = 180.0,
    ):
        self.area_ratio_limit = area_ratio_limit
        self.area_per_room_limit = area_per_room_limit
        self.min_typo_raw_area = min_typo_raw_area

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        self.feature_names_out_ = np.asarray(self._output_columns(), dtype=object)
        return self

    @staticmethod
    def _output_columns() -> list[str]:
        return config.NUMERIC_RAW + config.BINARY_RAW + config.CATEGORICAL_RAW

    def transform(self, X) -> pd.DataFrame:
        check_is_fitted(self)
        X = pd.DataFrame(X)
        out = pd.DataFrame(index=X.index)

        for col in config.NUMERIC_RAW:
            if col in X.columns:
                out[col] = to_number(X[col])
            else:
                out[col] = np.nan

        for col in ("total_area", "living_area", "floors_total", "floor", "ceiling_height", "year_built"):
            out.loc[out[col] <= 0, col] = np.nan

        for col in ("rooms", "balcony", "kitchen_area", "metro_distance_m", "distance_to_center_km"):
            out.loc[out[col] < 0, col] = np.nan

        for col in config.BINARY_RAW:
            if col in X.columns:
                out[col] = to_binary(X[col])
            else:
                out[col] = np.nan

        for col in config.CATEGORICAL_RAW:
            if col not in X.columns:
                if col == "seller_type":
                    out[col] = pd.Series(config.DEFAULT_SELLER_TYPE, index=X.index, dtype=object)
                else:
                    out[col] = pd.Series(np.nan, index=X.index, dtype=object)
                continue

            if col == "house_type":
                out[col] = _normalize_house_type(X[col])
            elif col == "district":
                out[col] = _normalize_district(X[col])
            else:
                out[col] = _normalize_text(X[col])

        if "seller_type" in out.columns:
            out["seller_type"] = out["seller_type"].fillna(config.DEFAULT_SELLER_TYPE)

        # Исправление опечатки ×10 в общей площади (только если total_area / 10 остаётся физически валидной)
        typo = pd.Series(False, index=out.index)
        if self.area_ratio_limit is not None:
            valid_living = out["living_area"] > 0
            typo |= valid_living & ((out["total_area"] / out["living_area"]) > self.area_ratio_limit)
        if self.area_per_room_limit is not None:
            typo |= (out["total_area"] / out["rooms"].clip(lower=1)) > self.area_per_room_limit

        scaled_area = out["total_area"] / 10.0
        plausible_scaled = (
            (out["total_area"] >= self.min_typo_raw_area)
            & (out["living_area"].isna() | (scaled_area > out["living_area"]))
            & (out["kitchen_area"].isna() | (scaled_area > out["kitchen_area"]))
        )
        typo &= plausible_scaled
        out.loc[typo, "total_area"] = scaled_area.loc[typo]

        # Согласованность кухни, этажности и площадей
        studio = out["rooms"] == 0
        non_studio = out["rooms"] > 0
        out.loc[studio & out["kitchen_area"].isna(), "kitchen_area"] = 0.0
        out.loc[non_studio & (out["kitchen_area"] == 0), "kitchen_area"] = np.nan

        out.loc[out["floor"] > out["floors_total"], "floor"] = np.nan
        out.loc[out["living_area"] >= out["total_area"], "living_area"] = np.nan
        return out

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self)
        return self.feature_names_out_


class RentFeatureGenerator(TransformerMixin, BaseEstimator):
    """Генерирует доменные отношения, флаги и логарифмы площади и расстояний."""

    def __init__(self, add_ratios: bool = True, add_logs: bool = True):
        self.add_ratios = add_ratios
        self.add_logs = add_logs

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def new_columns(self) -> list[str]:
        cols: list[str] = []
        if self.add_ratios:
            cols += [
                "floor_rel",
                "is_first_floor",
                "is_last_floor",
                "living_share",
                "kitchen_share",
                "area_per_room",
                "is_studio",
                "is_highrise",
            ]
        if self.add_logs:
            cols += ["log_total_area", "log_metro", "log_center"]
        return cols

    def transform(self, X) -> pd.DataFrame:
        check_is_fitted(self)
        X = pd.DataFrame(X).copy()
        if self.add_ratios:
            both_floors_known = X["floor"].notna() & X["floors_total"].notna()
            X["floor_rel"] = X["floor"] / X["floors_total"]
            X["is_first_floor"] = (X["floor"] == 1).astype(float).where(X["floor"].notna())
            X["is_last_floor"] = (X["floor"] == X["floors_total"]).astype(float).where(both_floors_known)
            X["living_share"] = X["living_area"] / X["total_area"]
            X["kitchen_share"] = X["kitchen_area"] / X["total_area"]
            X["area_per_room"] = X["total_area"] / X["rooms"].clip(lower=1)
            X["is_studio"] = (X["rooms"] == 0).astype(float).where(X["rooms"].notna())
            X["is_highrise"] = (X["floors_total"] >= 10).astype(float).where(X["floors_total"].notna())
        if self.add_logs:
            X["log_total_area"] = np.log1p(X["total_area"])
            X["log_metro"] = np.log1p(X["metro_distance_m"])
            X["log_center"] = np.log1p(X["distance_to_center_km"])
        return X

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self)
        return np.asarray(list(self.feature_names_in_) + self.new_columns(), dtype=object)


class QuantileClipper(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Винзоризация числовых признаков по квантилям обучающей выборки."""

    def __init__(self, q_low: float = 0.001, q_high: float = 0.999):
        self.q_low = q_low
        self.q_high = q_high

    def fit(self, X, y=None):
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        arr = np.asarray(X, dtype=float)
        self.lower_ = np.nanquantile(arr, self.q_low, axis=0)
        self.upper_ = np.nanquantile(arr, self.q_high, axis=0)
        self.n_features_in_ = arr.shape[1]
        return self

    def transform(self, X):
        check_is_fitted(self)
        return np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)
