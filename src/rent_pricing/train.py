"""Обучение финальной модели аренды квартир и сохранение артефактов."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split

from rent_pricing import __version__, config
from rent_pricing.data_io import read_raw, to_number
from rent_pricing.metrics import regression_report
from rent_pricing.pipeline import build_model, build_preprocessor


def load_clean_dataset(data_path: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Читает сырой CSV, удаляет точные дубли и строки без целевой переменной."""
    raw = read_raw(data_path)
    df = raw.drop_duplicates().reset_index(drop=True)
    y = to_number(df[config.TARGET])
    valid_target = y.notna()
    df = df.loc[valid_target].reset_index(drop=True)
    y = y.loc[valid_target].reset_index(drop=True)
    X = df[config.FEATURE_COLUMNS].copy()
    return X, y


def train_and_save(
    data_path: Path = config.RAW_FILE,
    output_dir: Path = config.MODELS_DIR,
    alpha: float = config.RIDGE_ALPHA,
) -> dict:
    """Обучает модель, оценивает качество на valid и test и сохраняет модель + метаданные."""
    X, y = load_clean_dataset(data_path)

    X_rest, X_test, y_rest, y_test = train_test_split(
        X, y, test_size=config.TEST_FRACTION, random_state=config.RANDOM_STATE
    )
    valid_share = config.VALID_FRACTION / (1.0 - config.TEST_FRACTION)
    X_train, X_valid, y_train, y_valid = train_test_split(
        X_rest, y_rest, test_size=valid_share, random_state=config.RANDOM_STATE
    )

    # Оценка на validation (обучение только на train без аномальных цен)
    train_mask = (y_train < config.RENT_ANOMALY_LIMIT).to_numpy()
    valid_mask = (y_valid < config.RENT_ANOMALY_LIMIT).to_numpy()

    val_model = build_model(Ridge(alpha=alpha), build_preprocessor())
    val_model.fit(X_train.loc[train_mask].reset_index(drop=True), y_train.loc[train_mask].reset_index(drop=True))
    val_pred = val_model.predict(X_valid)
    valid_metrics = regression_report(y_valid.loc[valid_mask], val_pred[valid_mask])

    # Финальное обучение на train + valid без аномалий и проверка на отложенном test
    full_mask = (y_rest < config.RENT_ANOMALY_LIMIT).to_numpy()
    test_mask = (y_test < config.RENT_ANOMALY_LIMIT).to_numpy()

    final_model = build_model(Ridge(alpha=alpha), build_preprocessor())
    final_model.fit(X_rest.loc[full_mask].reset_index(drop=True), y_rest.loc[full_mask].reset_index(drop=True))
    test_pred = final_model.predict(X_test)
    test_metrics = regression_report(y_test.loc[test_mask], test_pred[test_mask])

    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "best_model.joblib"
    info_path = output_dir / "model_info.json"

    joblib.dump(final_model, model_path)

    info = {
        "version": __version__,
        "trained_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": "TransformedTargetRegressor(log/exp) + Pipeline(RentCleaner -> RentFeatureGenerator -> ColumnTransformer -> Ridge)",
        "ridge_alpha": alpha,
        "random_state": config.RANDOM_STATE,
        "features": config.FEATURE_COLUMNS,
        "default_seller_type": config.DEFAULT_SELLER_TYPE,
        "rent_anomaly_limit": config.RENT_ANOMALY_LIMIT,
        "dataset_rows_total": int(len(X)),
        "trained_on_rows": int(full_mask.sum()),
        "test_rows_evaluated": int(test_mask.sum()),
        "validation_metrics": {k: round(v, 4) for k, v in valid_metrics.items()},
        "test_metrics": {k: round(v, 4) for k, v in test_metrics.items()},
        "environment": {
            "python": platform.python_version(),
            "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
    }
    info_path.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description="Обучение модели предсказания аренды квартир")
    parser.add_argument("--data-path", type=Path, default=config.RAW_FILE, help="Путь к исходному CSV")
    parser.add_argument("--output-dir", type=Path, default=config.MODELS_DIR, help="Папка для артефактов модели")
    parser.add_argument("--alpha", type=float, default=config.RIDGE_ALPHA, help="Коэффициент L2-регуляризации Ridge")
    args = parser.parse_args()

    info = train_and_save(data_path=args.data_path, output_dir=args.output_dir, alpha=args.alpha)
    v = info["validation_metrics"]
    t = info["test_metrics"]
    print(f"Модель обучена на {info['trained_on_rows']} объявлениях и сохранена в {args.output_dir / 'best_model.joblib'}")
    print(f"Validation: R2={v['R2']:.4f} | MAE={v['MAE']:.2f} ₽ | RMSE={v['RMSE']:.2f} ₽ | MAPE={v['MAPE_%']:.2f}%")
    print(f"Test:       R2={t['R2']:.4f} | MAE={t['MAE']:.2f} ₽ | RMSE={t['RMSE']:.2f} ₽ | MAPE={t['MAPE_%']:.2f}%")


if __name__ == "__main__":
    main()
