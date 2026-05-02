#!/usr/bin/env python3
"""Predict house prices for raw 591-style rows with the trained model."""

from __future__ import annotations

import argparse
import os
import warnings
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
warnings.filterwarnings("ignore", message="Could not find the number of physical cores.*")
warnings.filterwarnings("ignore", category=UserWarning, module=r"joblib\.externals\.loky\.backend\.context")

import joblib
import numpy as np
import pandas as pd

from train_house_price_model import DEFAULT_OUTPUT_DIR, make_feature_table, normalize_columns


DEFAULT_MODEL = DEFAULT_OUTPUT_DIR / "house_price_model.joblib"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict Taipei house prices from raw rows.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--input", type=Path, required=True, help="Raw 591-style CSV to score.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Prediction CSV path. Defaults to <input stem>_predictions.csv in the model folder.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_path = args.output or args.model.parent / f"{args.input.stem}_predictions.csv"

    bundle = joblib.load(args.model)
    model = bundle["model"]
    required_features = bundle["numeric_features"] + bundle["categorical_features"]

    raw = pd.read_csv(args.input, encoding="utf-8-sig", low_memory=False)
    raw = normalize_columns(raw)
    X, _, _ = make_feature_table(raw)
    for column in required_features:
        if column not in X.columns:
            X[column] = np.nan

    predictions = np.maximum(model.predict(X[required_features]), 0)
    scored = raw.copy()
    scored["預測總價元"] = np.rint(predictions).astype("int64")
    scored["預測總價萬元"] = np.round(predictions / 10_000, 2)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"Saved predictions to {output_path}")


if __name__ == "__main__":
    main()
