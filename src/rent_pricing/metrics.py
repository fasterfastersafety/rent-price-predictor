"""Метрики качества регрессии."""

import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error


def regression_report(y_true, y_pred) -> dict[str, float]:
    """Возвращает словарь основных метрик регрессии."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    nonzero = y_true != 0
    mape = float(np.mean(np.abs(y_true[nonzero] - y_pred[nonzero]) / np.abs(y_true[nonzero])) * 100) if np.any(nonzero) else float("nan")
    return {
        "R2": float(r2_score(y_true, y_pred)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(root_mean_squared_error(y_true, y_pred)),
        "MedAE": float(np.median(np.abs(y_true - y_pred))),
        "MAPE_%": mape,
    }
