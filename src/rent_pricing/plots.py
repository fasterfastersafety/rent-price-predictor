"""Вспомогательные функции визуализации и анализа ошибок по сегментам для ноутбуков."""

from __future__ import annotations

import numpy as np
import pandas as pd

GREEN = "#16a34a"
BLUE = "#2563eb"
PURPLE = "#7c3aed"
RED = "#dc2626"
GRAY = "#64748b"


def setup_style() -> None:
    """Устанавливает единый стиль графиков matplotlib / seaborn."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    sns.set_theme(style="whitegrid", context="notebook", palette=[BLUE, GREEN, PURPLE, RED, GRAY])
    plt.rcParams.update({
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "axes.titlesize": 11,
        "figure.dpi": 100,
    })


def plot_residual_overview(y_true, y_pred, title: str = "") -> None:
    """Строит 4 диагностических графика остатков (факт - прогноз)."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    res = y_true - y_pred

    fig, ax = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")

    sns.histplot(res, bins=60, color=GREEN, ax=ax[0, 0])
    ax[0, 0].axvline(0, color=RED, ls="--", label="0")
    ax[0, 0].axvline(res.mean(), color=BLUE, ls=":", label=f"среднее ({res.mean():+.0f} ₽)")
    ax[0, 0].legend(fontsize=8)
    ax[0, 0].set(title="Распределение остатков", xlabel="Остаток (факт − прогноз), ₽", ylabel="Объявлений")

    ax[0, 1].scatter(y_pred, res, s=7, alpha=0.35, color=BLUE)
    ax[0, 1].axhline(0, color=RED, ls="--")
    ax[0, 1].set(title="Остатки против прогноза", xlabel="Прогноз, ₽", ylabel="Остаток, ₽")

    lim = max(float(y_true.max()), float(y_pred.max()))
    ax[1, 0].scatter(y_pred, y_true, s=7, alpha=0.35, color=GREEN)
    ax[1, 0].plot([0, lim], [0, lim], color=RED, ls="--")
    ax[1, 0].set(title="Факт против прогноза", xlabel="Прогноз, ₽", ylabel="Факт, ₽")

    ax[1, 1].scatter(y_pred, 100.0 * res / y_true, s=7, alpha=0.35, color=PURPLE)
    ax[1, 1].axhline(0, color=RED, ls="--")
    ax[1, 1].set(title="Относительная ошибка против прогноза", xlabel="Прогноз, ₽", ylabel="(факт − прогноз) / факт, %")

    if title:
        fig.suptitle(title, fontsize=12, fontweight="bold")
    plt.show()


def error_by_group(y_true, y_pred, groups, title: str = "", min_n: int = 1) -> pd.DataFrame:
    """Возвращает таблицу ошибок (n, MAE, смещение bias, MAPE_%) по сегментам."""
    d = pd.DataFrame({
        "y": np.asarray(y_true, dtype=float),
        "p": np.asarray(y_pred, dtype=float),
        "g": np.asarray(groups),
    })
    d["err"] = d["y"] - d["p"]
    d["ape"] = d["err"].abs() / d["y"] * 100.0
    table = d.groupby("g", observed=True).agg(
        n=("err", "size"),
        MAE=("err", lambda s: s.abs().mean()),
        bias=("err", "mean"),
        MAPE=("ape", "mean"),
    )
    table = table[table["n"] >= min_n].round(1)
    table.index.name = title
    return table
