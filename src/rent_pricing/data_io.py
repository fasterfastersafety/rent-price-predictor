"""Чтение CSV-файлов и разбор форматов значений."""

import csv
from pathlib import Path

import numpy as np
import pandas as pd

_TRUE_VALUES = {"да", "true", "1", "1.0", "1,0", "yes", "y", "t"}
_FALSE_VALUES = {"нет", "false", "0", "0.0", "0,0", "no", "n", "f"}


def sniff_format(path: Path | str) -> tuple[str, str]:
    """Определяет кодировку (utf-8-sig / cp1251) и разделитель CSV по заголовку."""
    raw = Path(path).read_bytes()
    encoding = "utf-8-sig"
    text = ""
    for candidate in ("utf-8-sig", "cp1251"):
        try:
            text = raw.decode(candidate)
            encoding = candidate
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError(f"Не удалось определить кодировку файла: {path}")

    lines = text.splitlines()
    header = lines[0] if lines else ""
    try:
        sep = csv.Sniffer().sniff(header, delimiters=",;|\t").delimiter
    except csv.Error:
        sep = ","
    return encoding, sep


def read_raw(path: Path | str) -> pd.DataFrame:
    """Читает CSV в сыром виде (все колонки как строки, пустые значения как '')."""
    encoding, sep = sniff_format(path)
    return pd.read_csv(path, sep=sep, encoding=encoding, dtype=str, keep_default_na=False)


def to_number(series: pd.Series) -> pd.Series:
    """Приводит колонку к float, поддерживая числа, None и строки вида '38 500' или '51,7'."""
    if pd.api.types.is_bool_dtype(series):
        return series.astype(float)
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float)

    cleaned = (
        series.astype("string")
        .str.replace(r"[\s\u00a0]", "", regex=True)
        .str.replace("\u2212", "-", regex=False)
        .str.replace(",", ".", regex=False)
    )
    return pd.to_numeric(cleaned, errors="coerce").astype(float)


def to_binary(series: pd.Series) -> pd.Series:
    """Приводит колонку к 1.0 / 0.0 / NaN, поддерживая bool, 0/1 и строки ('Да'/'Нет')."""
    if pd.api.types.is_bool_dtype(series):
        return series.astype(float)

    def _parse(val: object) -> float:
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return np.nan
        if pd.isna(val):
            return np.nan
        if isinstance(val, (bool, np.bool_)):
            return 1.0 if val else 0.0
        if isinstance(val, (int, float, np.integer, np.floating)):
            if val == 1:
                return 1.0
            if val == 0:
                return 0.0
            return np.nan

        text = str(val).strip().lower()
        if text in _TRUE_VALUES:
            return 1.0
        if text in _FALSE_VALUES:
            return 0.0
        return np.nan

    return pd.Series([_parse(v) for v in series], index=series.index, dtype=float)
