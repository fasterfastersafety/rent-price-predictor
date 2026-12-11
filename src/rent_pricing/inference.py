"""Инференс модели аренды: сервис предсказаний и CLI (одиночный и пакетный режимы)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from pydantic import ValidationError

from rent_pricing import config
from rent_pricing.api.schemas import ApartmentFeatures
from rent_pricing.data_io import read_raw, sniff_format


class RentPricePredictor:
    """Обёртка над сохранённым sklearn-пайплайном для прогноза на новых данных."""

    def __init__(
        self,
        model_path: Path | str = config.DEFAULT_MODEL_PATH,
        info_path: Path | str | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        if info_path is not None:
            self.info_path = Path(info_path)
        else:
            sibling = self.model_path.with_name("model_info.json")
            self.info_path = sibling if sibling.exists() else config.MODEL_INFO_PATH

        self.model = joblib.load(self.model_path)
        self.info: dict[str, Any] = {}
        if self.info_path.exists():
            self.info = json.loads(self.info_path.read_text(encoding="utf-8"))

    def _prepare_dataframe(
        self,
        records: list[dict[str, Any]] | pd.DataFrame,
        fix_seller_type: bool = True,
    ) -> pd.DataFrame:
        df = records.copy() if isinstance(records, pd.DataFrame) else pd.DataFrame(records)
        drop_cols = [c for c in (config.TARGET, config.PREDICT_COL, config.ID_COL) if c in df.columns]
        if drop_cols:
            df = df.drop(columns=drop_cols)

        if fix_seller_type or "seller_type" not in df.columns:
            df["seller_type"] = config.DEFAULT_SELLER_TYPE
        return df

    def predict_dataframe(self, df: pd.DataFrame, fix_seller_type: bool = True) -> np.ndarray:
        """Возвращает массив прогнозов аренды в рублях для DataFrame."""
        if df.empty:
            return np.array([], dtype=float)
        prepared = self._prepare_dataframe(df, fix_seller_type=fix_seller_type)
        preds = np.asarray(self.model.predict(prepared), dtype=float)
        return np.maximum(preds, 0.0)

    def predict_batch(self, items: list[dict[str, Any]]) -> list[float]:
        """Прогноз для списка словарей с характеристиками квартир."""
        if not items:
            return []
        preds = self.predict_dataframe(pd.DataFrame(items), fix_seller_type=True)
        return [round(float(val), 2) for val in preds]

    def predict_one(self, item: dict[str, Any]) -> float:
        """Прогноз для одной квартиры (словарь с параметрами)."""
        return self.predict_batch([item])[0]

    def estimate_range(self, price: float) -> tuple[int, int]:
        """Оценивает ориентировочный рыночный диапазон на основе MAPE модели."""
        mape = float(self.info.get("test_metrics", {}).get("MAPE_%", 13.5)) / 100.0
        low = max(0, int(round(price * (1.0 - mape) / 100.0) * 100))
        high = max(low, int(round(price * (1.0 + mape) / 100.0) * 100))
        return low, high


def _validate_cli_payload(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise SystemExit("Ожидался JSON-объект (словарь) с параметрами одной квартиры")
    ignored = {config.TARGET, config.PREDICT_COL, config.ID_COL, "seller_type"}
    cleaned = {k: v for k, v in payload.items() if k not in ignored}
    try:
        validated = ApartmentFeatures.model_validate(cleaned)
    except ValidationError as exc:
        details = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
        raise SystemExit(f"Ошибка валидации входного JSON: {details}") from exc
    return validated.model_dump()


def _run_single(args: argparse.Namespace) -> None:
    if args.json_file:
        payload = json.loads(Path(args.json_file).read_text(encoding="utf-8"))
    elif args.json:
        payload = json.loads(args.json)
    else:
        raise SystemExit("Укажите --json '<строка JSON>' или --json-file <путь к JSON>")

    validated_payload = _validate_cli_payload(payload)
    predictor = RentPricePredictor(model_path=args.model_path)
    exact_price = predictor.predict_one(validated_payload)
    rounded_price = int(round(exact_price / 100.0) * 100)
    low, high = predictor.estimate_range(exact_price)

    result = {
        "predicted_rent_rub": rounded_price,
        "predicted_rent_exact": exact_price,
        "price_range_rub": [low, high],
        "currency": "RUB",
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


def _run_batch(args: argparse.Namespace) -> None:
    input_path = Path(args.input).resolve()
    output_path = Path(args.output).resolve() if args.output else input_path.with_name(f"{input_path.stem}_predictions.csv")

    predictor = RentPricePredictor(model_path=args.model_path)
    df = read_raw(input_path)
    expected_cols = set(config.FEATURE_COLUMNS) - {"seller_type"}
    if not ( set(df.columns) & expected_cols ):
        raise SystemExit(
            f"Во входном файле {input_path.name} не найдено ни одной колонки с признаками квартиры."
        )

    preds = predictor.predict_dataframe(df, fix_seller_type=not args.keep_seller_type)

    out_df = df.copy()
    out_df[config.PREDICT_COL] = np.round(preds, 2)

    encoding, sep = sniff_format(input_path)
    out_encoding = args.encoding or encoding
    out_sep = args.sep or sep
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_path, sep=out_sep, encoding=out_encoding, index=False)
    print(f"Обработано строк: {len(out_df)}. Прогнозы сохранены в {output_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Инференс модели оценки аренды квартир на новых данных")
    parser.add_argument(
        "--model-path",
        type=Path,
        default=config.DEFAULT_MODEL_PATH,
        help="Путь к файлу модели (.joblib)",
    )
    subparsers = parser.add_subparsers(dest="mode", required=True)

    single_p = subparsers.add_parser("single", help="Прогноз для одной квартиры из JSON")
    single_p.add_argument("--json", type=str, help="JSON-строка с параметрами квартиры")
    single_p.add_argument("--json-file", type=Path, help="Путь к JSON-файлу с параметрами квартиры")
    single_p.set_defaults(func=_run_single)

    batch_p = subparsers.add_parser("batch", help="Пакетный прогноз по новому CSV-файлу")
    batch_p.add_argument("--input", "-i", type=Path, required=True, help="Путь к входному CSV с новыми объявлениями")
    batch_p.add_argument("--output", "-o", type=Path, default=None, help="Путь к выходному CSV (по умолчанию рядом)")
    batch_p.add_argument("--encoding", type=str, default=None, help="Кодировка выходного CSV (по умолчанию как во входном)")
    batch_p.add_argument("--sep", type=str, default=None, help="Разделитель выходного CSV (по умолчанию как во входном)")
    batch_p.add_argument(
        "--keep-seller-type",
        action="store_true",
        help="Использовать колонку seller_type из CSV вместо фиксации значения 'собственник'",
    )
    batch_p.set_defaults(func=_run_batch)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
