#!/usr/bin/env python3
"""Train a leakage-safe Taipei house-price model from the 591 CSV."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
warnings.filterwarnings("ignore", message="Could not find the number of physical cores.*")
warnings.filterwarnings("ignore", category=UserWarning, module=r"joblib\.externals\.loky\.backend\.context")

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import median_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder


RAW_CSV = Path("/Users/deo/Desktop/Housing/591_house_price.csv")
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "outputs" / "taipei_house_price_model"

TARGET = "總價元"

LEAKAGE_COLUMNS = [
    TARGET,
    "單價元平方公尺",
    "單價元/坪",
    "貸款可負擔性",
    "車位總價元",
]

DROP_COLUMNS = [
    "土地位置建物門牌",
    "備註",
    "交易年月日",
    "建築完成年月",
    "年_民國",
    "移轉層次",
    "總樓層數",
]

CHINESE_NUMERAL_CHARS = "零〇○一二兩三四五六七八九十拾百佰廿卅0123456789"
CHINESE_DIGITS = {
    "零": 0,
    "〇": 0,
    "○": 0,
    "一": 1,
    "二": 2,
    "兩": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}
CHINESE_UNITS = {"十": 10, "拾": 10, "百": 100, "佰": 100}


@dataclass
class TrainingSummary:
    input_path: str
    city_filter: str
    initial_rows: int
    rows_after_city_filter: int
    duplicate_rows_removed: int
    special_rows_removed: int
    invalid_rows_removed: int
    outlier_rows_removed: int
    final_rows: int
    train_rows: int
    test_rows: int
    train_date_min: str | None
    train_date_max: str | None
    test_date_min: str | None
    test_date_max: str | None
    target: str
    numeric_feature_count: int
    categorical_feature_count: int
    dropped_leakage_columns: list[str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Preprocess the 591 Taipei housing CSV and train a price model."
    )
    parser.add_argument("--input", type=Path, default=RAW_CSV, help="Raw 591 CSV path.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for cleaned splits, metrics, and trained model.",
    )
    parser.add_argument(
        "--city",
        default="台北市",
        help='City to train on. Use "ALL" to keep all cities.',
    )
    parser.add_argument(
        "--keep-special-transactions",
        action="store_true",
        help="Keep rows marked as special transactions instead of removing them.",
    )
    parser.add_argument(
        "--outlier-quantile",
        type=float,
        default=0.005,
        help="Two-sided quantile filter for target, area, and computed unit price. Use 0 to disable.",
    )
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--max-iter", type=int, default=450)
    parser.add_argument(
        "--no-save-splits",
        action="store_true",
        help="Do not write train/test feature CSV files.",
    )
    parser.add_argument(
        "--print-json",
        action="store_true",
        help="Also print the full metrics JSON after the human-readable accuracy summary.",
    )
    return parser.parse_args()


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(col).replace("\ufeff", "").strip() for col in df.columns]
    return df


def get_column(df: pd.DataFrame, column: str, dtype: str = "object") -> pd.Series:
    if column in df.columns:
        return df[column]
    return pd.Series(pd.NA, index=df.index, dtype=dtype)


def numeric_column(df: pd.DataFrame, column: str) -> pd.Series:
    return pd.to_numeric(get_column(df, column), errors="coerce")


def datetime_column(df: pd.DataFrame, column: str) -> pd.Series:
    return pd.to_datetime(get_column(df, column), errors="coerce")


def chinese_to_int(token: Any) -> float:
    if token is None or (isinstance(token, float) and math.isnan(token)):
        return np.nan
    text = str(token).strip()
    if not text:
        return np.nan
    if text.isdigit():
        return float(int(text))
    if text.startswith("廿"):
        rest = chinese_to_int(text[1:])
        return float(20 + (0 if math.isnan(rest) else rest))
    if text.startswith("卅"):
        rest = chinese_to_int(text[1:])
        return float(30 + (0 if math.isnan(rest) else rest))

    total = 0
    current = 0
    saw_any = False
    for char in text:
        if char.isdigit():
            current = current * 10 + int(char)
            saw_any = True
        elif char in CHINESE_DIGITS:
            current = CHINESE_DIGITS[char]
            saw_any = True
        elif char in CHINESE_UNITS:
            unit = CHINESE_UNITS[char]
            total += (current or 1) * unit
            current = 0
            saw_any = True
    if not saw_any:
        return np.nan
    return float(total + current)


def parse_floor(value: Any, allow_basement: bool = True) -> float:
    if pd.isna(value):
        return np.nan
    text = str(value).strip()
    if not text:
        return np.nan

    basement = bool(re.search(r"(地下|地下一|地下二|地下三|地下四|地下五|B\d*)", text, re.I))
    if allow_basement:
        b_match = re.search(r"(?:地下|B)\s*([一二兩三四五六七八九十拾百佰廿卅\d]+)?", text, re.I)
        if b_match and (basement or "地下" in text):
            token = b_match.group(1)
            number = chinese_to_int(token) if token else 1.0
            return -abs(number) if not math.isnan(number) else -1.0

    match = re.search(rf"([{CHINESE_NUMERAL_CHARS}]+)\s*[層樓]", text)
    if not match:
        match = re.search(rf"([{CHINESE_NUMERAL_CHARS}]+)", text)
    if not match:
        return np.nan
    number = chinese_to_int(match.group(1))
    if math.isnan(number):
        return np.nan
    if allow_basement and basement:
        return -abs(number)
    return number


def safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    denominator = denominator.replace(0, np.nan)
    return numerator / denominator


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    transaction_date = datetime_column(df, "交易年月日")
    build_date = datetime_column(df, "建築完成年月")

    df["交易年_模型"] = transaction_date.dt.year
    df["交易月_模型"] = transaction_date.dt.month
    df["交易季度_模型"] = transaction_date.dt.quarter
    df["交易月份序號_模型"] = transaction_date.dt.year * 12 + transaction_date.dt.month
    df["建築年_模型"] = build_date.dt.year
    df["建築月_模型"] = build_date.dt.month

    computed_age = (transaction_date - build_date).dt.days / 365.25
    existing_age = numeric_column(df, "房齡")
    df["房齡_模型"] = existing_age.where(existing_age.notna(), computed_age)

    floor = get_column(df, "移轉層次").map(parse_floor)
    total_floor = get_column(df, "總樓層數").map(lambda value: parse_floor(value, allow_basement=False))
    df["移轉層次_數值"] = floor
    df["總樓層數_數值"] = total_floor
    df["樓層比例"] = safe_divide(floor, total_floor)
    df["是否一樓"] = (floor == 1).astype("int8")
    df["是否頂樓"] = ((floor > 0) & (floor == total_floor)).astype("int8")
    df["是否地下"] = (floor < 0).astype("int8")

    building_area = numeric_column(df, "建物移轉總面積平方公尺")
    land_area = numeric_column(df, "土地移轉總面積平方公尺")
    main_area = numeric_column(df, "主建物面積")
    aux_area = numeric_column(df, "附屬建物面積")
    balcony_area = numeric_column(df, "陽台面積")
    parking_area = numeric_column(df, "車位移轉總面積平方公尺")

    df["土地建物面積比"] = safe_divide(land_area, building_area)
    df["主建物面積占比"] = safe_divide(main_area, building_area)
    df["附屬建物面積占比"] = safe_divide(aux_area, building_area)
    df["陽台面積占比"] = safe_divide(balcony_area, building_area)
    df["車位面積占比"] = safe_divide(parking_area, building_area)

    transaction_type = get_column(df, "交易標的").astype(str)
    df["是否含車位"] = (
        transaction_type.str.contains("車位", na=False) | (parking_area.fillna(0) > 0)
    ).astype("int8")

    return df


def filter_training_rows(
    df: pd.DataFrame,
    city: str,
    keep_special_transactions: bool,
    outlier_quantile: float,
) -> tuple[pd.DataFrame, dict[str, int]]:
    stats: dict[str, int] = {
        "initial_rows": len(df),
        "rows_after_city_filter": len(df),
        "duplicate_rows_removed": 0,
        "special_rows_removed": 0,
        "invalid_rows_removed": 0,
        "outlier_rows_removed": 0,
    }

    if city.upper() != "ALL" and "縣市" in df.columns:
        df = df.loc[df["縣市"].eq(city)].copy()
    stats["rows_after_city_filter"] = len(df)

    before = len(df)
    df = df.drop_duplicates()
    stats["duplicate_rows_removed"] = before - len(df)

    if not keep_special_transactions and "特殊交易" in df.columns:
        before = len(df)
        special = pd.to_numeric(df["特殊交易"], errors="coerce").fillna(0).ne(0)
        df = df.loc[~special].copy()
        stats["special_rows_removed"] = before - len(df)

    before = len(df)
    target = pd.to_numeric(df[TARGET], errors="coerce")
    building_area = pd.to_numeric(df.get("建物移轉總面積平方公尺"), errors="coerce")
    valid = target.gt(0) & building_area.gt(0)
    df = df.loc[valid].copy()
    stats["invalid_rows_removed"] = before - len(df)

    if outlier_quantile > 0 and len(df) > 0:
        before = len(df)
        target = pd.to_numeric(df[TARGET], errors="coerce")
        area = pd.to_numeric(df["建物移轉總面積平方公尺"], errors="coerce")
        unit_price = target / area.replace(0, np.nan)
        mask = pd.Series(True, index=df.index)
        for series in [target, area, unit_price]:
            low, high = series.quantile([outlier_quantile, 1 - outlier_quantile])
            mask &= series.between(low, high)
        df = df.loc[mask].copy()
        stats["outlier_rows_removed"] = before - len(df)

    return df, stats


def make_feature_table(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    df = add_engineered_features(df)
    if TARGET in df.columns:
        y = pd.to_numeric(df[TARGET], errors="coerce")
    else:
        y = pd.Series(np.nan, index=df.index, name=TARGET)
    transaction_date = datetime_column(df, "交易年月日")

    feature_df = df.drop(columns=[col for col in LEAKAGE_COLUMNS + DROP_COLUMNS if col in df.columns])
    for col in feature_df.select_dtypes(include=["bool"]).columns:
        feature_df[col] = feature_df[col].astype("int8")

    # Keep moderate-cardinality text features; drop anything that accidentally remains address-like.
    for col in feature_df.select_dtypes(include=["object"]).columns:
        feature_df[col] = feature_df[col].astype("string").str.strip()

    return feature_df, y, transaction_date


def temporal_split(
    X: pd.DataFrame, y: pd.Series, dates: pd.Series, test_size: float, random_state: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series, pd.Series]:
    valid_dates = dates.notna()
    if valid_dates.mean() >= 0.95:
        order = dates.sort_values(kind="mergesort").index
    else:
        order = X.sample(frac=1.0, random_state=random_state).index

    split_at = max(1, min(len(order) - 1, int(len(order) * (1 - test_size))))
    train_idx = order[:split_at]
    test_idx = order[split_at:]
    return (
        X.loc[train_idx],
        X.loc[test_idx],
        y.loc[train_idx],
        y.loc[test_idx],
        dates.loc[train_idx],
        dates.loc[test_idx],
    )


def build_model(numeric_features: list[str], categorical_features: list[str], max_iter: int, random_state: int) -> Pipeline:
    numeric_pipeline = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median"))]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
            (
                "encoder",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    encoded_missing_value=-1,
                    min_frequency=20,
                    max_categories=200,
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    categorical_mask = [False] * len(numeric_features) + [True] * len(categorical_features)
    regressor = HistGradientBoostingRegressor(
        loss="squared_error",
        learning_rate=0.05,
        max_iter=max_iter,
        max_leaf_nodes=63,
        min_samples_leaf=25,
        l2_regularization=0.05,
        categorical_features=categorical_mask,
        early_stopping=True,
        validation_fraction=0.12,
        n_iter_no_change=25,
        random_state=random_state,
    )

    return Pipeline(steps=[("preprocess", preprocessor), ("model", regressor)])


def regression_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    y_pred = np.maximum(y_pred, 0)
    errors = y_pred - y_true.to_numpy()
    absolute_percentage_error = np.abs(errors) / np.maximum(y_true.to_numpy(), 1)
    return {
        "mae_twd": float(np.mean(np.abs(errors))),
        "median_ae_twd": float(median_absolute_error(y_true, y_pred)),
        "rmse_twd": float(np.sqrt(np.mean(errors**2))),
        "mape_percent": float(np.mean(absolute_percentage_error) * 100),
        "median_ape_percent": float(np.median(absolute_percentage_error) * 100),
        "rmsle": float(np.sqrt(np.mean((np.log1p(y_pred) - np.log1p(y_true)) ** 2))),
        "r2": float(r2_score(y_true, y_pred)),
    }


def date_min_max(dates: pd.Series) -> tuple[str | None, str | None]:
    valid = dates.dropna()
    if valid.empty:
        return None, None
    return valid.min().date().isoformat(), valid.max().date().isoformat()


def write_report(
    output_dir: Path,
    summary: TrainingSummary,
    metrics: dict[str, Any],
    numeric_features: list[str],
    categorical_features: list[str],
) -> None:
    lines = [
        "# Taipei House Price Model Report",
        "",
        "## Training Data",
        f"- Input CSV: `{summary.input_path}`",
        f"- City filter: `{summary.city_filter}`",
        f"- Final training-ready rows: `{summary.final_rows:,}`",
        f"- Train/test split: `{summary.train_rows:,}` / `{summary.test_rows:,}` rows",
        f"- Train dates: `{summary.train_date_min}` to `{summary.train_date_max}`",
        f"- Test dates: `{summary.test_date_min}` to `{summary.test_date_max}`",
        "",
        "## Cleaning Choices",
        f"- Removed exact duplicates: `{summary.duplicate_rows_removed:,}`",
        f"- Removed special transactions: `{summary.special_rows_removed:,}`",
        f"- Removed invalid target/area rows: `{summary.invalid_rows_removed:,}`",
        f"- Removed extreme outlier rows: `{summary.outlier_rows_removed:,}`",
        "- Dropped leakage columns: "
        + ", ".join(f"`{col}`" for col in summary.dropped_leakage_columns),
        "",
        "## Holdout Metrics",
        "| Metric | Model | Median baseline |",
        "|---|---:|---:|",
    ]

    for key, label in [
        ("mae_twd", "MAE (TWD)"),
        ("median_ae_twd", "Median AE (TWD)"),
        ("rmse_twd", "RMSE (TWD)"),
        ("mape_percent", "MAPE (%)"),
        ("median_ape_percent", "Median APE (%)"),
        ("rmsle", "RMSLE"),
        ("r2", "R2"),
    ]:
        model_value = metrics["model"][key]
        baseline_value = metrics["median_baseline"][key]
        lines.append(f"| {label} | {model_value:,.4f} | {baseline_value:,.4f} |")

    lines.extend(
        [
            "",
            "## Feature Sets",
            f"- Numeric features ({len(numeric_features)}): "
            + ", ".join(f"`{col}`" for col in numeric_features),
            f"- Categorical features ({len(categorical_features)}): "
            + ", ".join(f"`{col}`" for col in categorical_features),
            "",
            "## Files",
            "- `house_price_model.joblib`: trained preprocessing + model bundle",
            "- `train_features.csv`: leakage-safe training split",
            "- `test_features.csv`: leakage-safe temporal holdout split",
            "- `metrics.json`: machine-readable metrics and metadata",
        ]
    )
    (output_dir / "model_report.md").write_text("\n".join(lines), encoding="utf-8")


def print_accuracy_summary(summary: TrainingSummary, metrics: dict[str, Any], output_dir: Path) -> None:
    model_metrics = metrics["model"]
    baseline_metrics = metrics["median_baseline"]
    approximate_accuracy = max(0.0, 100.0 - model_metrics["mape_percent"])

    print("\nCurrent model accuracy")
    print("----------------------")
    print(f"Approx. price accuracy: {approximate_accuracy:.2f}% (100 - MAPE)")
    print(f"MAPE: {model_metrics['mape_percent']:.2f}%")
    print(f"Median percentage error: {model_metrics['median_ape_percent']:.2f}%")
    print(f"MAE: NT${model_metrics['mae_twd']:,.0f}")
    print(f"RMSE: NT${model_metrics['rmse_twd']:,.0f}")
    print(f"R2: {model_metrics['r2']:.4f}")
    print(f"Baseline MAPE: {baseline_metrics['mape_percent']:.2f}%")
    print(
        f"Rows used: {summary.final_rows:,} "
        f"({summary.train_rows:,} train / {summary.test_rows:,} test)"
    )
    print(f"Test dates: {summary.test_date_min} to {summary.test_date_max}")
    print(f"Saved model/report: {output_dir}")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(args.input, encoding="utf-8-sig", low_memory=False)
    raw = normalize_columns(raw)
    df, filter_stats = filter_training_rows(
        raw,
        city=args.city,
        keep_special_transactions=args.keep_special_transactions,
        outlier_quantile=args.outlier_quantile,
    )

    X, y, dates = make_feature_table(df)
    numeric_features = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()

    X_train, X_test, y_train, y_test, dates_train, dates_test = temporal_split(
        X, y, dates, test_size=args.test_size, random_state=args.random_state
    )

    model = build_model(numeric_features, categorical_features, args.max_iter, args.random_state)
    estimator = TransformedTargetRegressor(
        regressor=model,
        func=np.log1p,
        inverse_func=np.expm1,
        check_inverse=False,
    )
    estimator.fit(X_train, y_train)

    pred = estimator.predict(X_test)
    baseline = np.full(shape=len(y_test), fill_value=float(np.median(y_train)))
    metrics = {
        "model": regression_metrics(y_test, pred),
        "median_baseline": regression_metrics(y_test, baseline),
    }

    train_date_min, train_date_max = date_min_max(dates_train)
    test_date_min, test_date_max = date_min_max(dates_test)
    summary = TrainingSummary(
        input_path=str(args.input),
        city_filter=args.city,
        initial_rows=filter_stats["initial_rows"],
        rows_after_city_filter=filter_stats["rows_after_city_filter"],
        duplicate_rows_removed=filter_stats["duplicate_rows_removed"],
        special_rows_removed=filter_stats["special_rows_removed"],
        invalid_rows_removed=filter_stats["invalid_rows_removed"],
        outlier_rows_removed=filter_stats["outlier_rows_removed"],
        final_rows=len(X),
        train_rows=len(X_train),
        test_rows=len(X_test),
        train_date_min=train_date_min,
        train_date_max=train_date_max,
        test_date_min=test_date_min,
        test_date_max=test_date_max,
        target=TARGET,
        numeric_feature_count=len(numeric_features),
        categorical_feature_count=len(categorical_features),
        dropped_leakage_columns=[col for col in LEAKAGE_COLUMNS if col in raw.columns],
    )

    bundle = {
        "model": estimator,
        "summary": asdict(summary),
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "target": TARGET,
        "raw_input": str(args.input),
    }
    joblib.dump(bundle, args.output_dir / "house_price_model.joblib")

    if not args.no_save_splits:
        train_out = X_train.copy()
        train_out[TARGET] = y_train
        test_out = X_test.copy()
        test_out[TARGET] = y_test
        train_out.to_csv(args.output_dir / "train_features.csv", index=False, encoding="utf-8-sig")
        test_out.to_csv(args.output_dir / "test_features.csv", index=False, encoding="utf-8-sig")

    metrics_payload = {
        "summary": asdict(summary),
        "metrics": metrics,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
    }
    (args.output_dir / "metrics.json").write_text(
        json.dumps(metrics_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_report(args.output_dir, summary, metrics, numeric_features, categorical_features)

    print_accuracy_summary(summary, metrics, args.output_dir)
    if args.print_json:
        print(json.dumps(metrics_payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
