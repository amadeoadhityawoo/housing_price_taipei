#!/usr/bin/env python3
"""Local web form for one-at-a-time Taipei house price predictions."""

from __future__ import annotations

import argparse
import html
import json
import os
import warnings
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
warnings.filterwarnings("ignore", message="Could not find the number of physical cores.*")
warnings.filterwarnings("ignore", category=UserWarning, module=r"joblib\.externals\.loky\.backend\.context")

import joblib
import numpy as np
import pandas as pd

from train_house_price_model import DEFAULT_OUTPUT_DIR, make_feature_table


DEFAULT_MODEL = DEFAULT_OUTPUT_DIR / "house_price_model.joblib"


FIELD_DEFAULTS: dict[str, str] = {
    "transaction_date": "2024-07-01",
    "district": "大安區",
    "transaction_target": "房地(土地+建物)",
    "land_area": "25",
    "building_area": "100",
    "zoning": "住",
    "usage": "住家用",
    "material": "鋼筋混凝土造",
    "build_date": "2005-01-01",
    "parking_type": "無車位",
    "parking_area": "0",
    "main_area": "70",
    "aux_area": "5",
    "balcony_area": "5",
    "latitude": "25.033",
    "longitude": "121.565",
    "floor": "6",
    "total_floors": "12",
    "rooms": "3",
    "halls": "2",
    "baths": "2",
    "building_type": "住宅大樓",
    "mrt_500": "1",
    "mrt_1000": "5",
    "bus_500": "30",
    "park_500": "2",
    "school_500": "1",
    "nuisance_500": "0",
}


class PredictorState:
    def __init__(self, model_path: Path) -> None:
        self.model_path = model_path
        self.bundle = joblib.load(model_path)
        self.model = self.bundle["model"]
        self.numeric_features = list(self.bundle["numeric_features"])
        self.categorical_features = list(self.bundle["categorical_features"])
        self.required_features = self.numeric_features + self.categorical_features
        self.feature_defaults, self.options = self._load_training_defaults(model_path.parent)
        self.metrics = self._load_metrics(model_path.parent)

    def _load_training_defaults(self, model_dir: Path) -> tuple[dict[str, Any], dict[str, list[str]]]:
        train_path = model_dir / "train_features.csv"
        defaults: dict[str, Any] = {}
        options: dict[str, list[str]] = {}

        if not train_path.exists():
            for column in self.required_features:
                defaults[column] = np.nan
            return defaults, options

        train = pd.read_csv(train_path, encoding="utf-8-sig", low_memory=False)
        for column in self.numeric_features:
            if column in train.columns:
                defaults[column] = pd.to_numeric(train[column], errors="coerce").median()
            else:
                defaults[column] = np.nan

        for column in self.categorical_features:
            if column in train.columns:
                series = train[column].dropna().astype(str)
                defaults[column] = series.mode().iloc[0] if not series.empty else ""
                values = sorted(value for value in series.unique().tolist() if value and value != "nan")
                options[column] = values[:250]
            else:
                defaults[column] = ""

        return defaults, options

    def _load_metrics(self, model_dir: Path) -> dict[str, Any]:
        metrics_path = model_dir / "metrics.json"
        if not metrics_path.exists():
            return {}
        return json.loads(metrics_path.read_text(encoding="utf-8"))

    def predict(self, form: dict[str, str]) -> dict[str, Any]:
        raw = pd.DataFrame([raw_row_from_form(form)])
        X, _, _ = make_feature_table(raw)

        feature_row = pd.DataFrame([{column: self.feature_defaults.get(column, np.nan) for column in self.required_features}])
        for column in self.required_features:
            if column not in X.columns:
                continue
            value = X.iloc[0][column]
            if is_present(value):
                feature_row.at[0, column] = value

        prediction = float(np.maximum(self.model.predict(feature_row[self.required_features]), 0)[0])
        building_area = to_float(form.get("building_area"))
        ping = building_area / 3.305785 if building_area and building_area > 0 else None
        unit_price = prediction / ping if ping else None

        return {
            "price_twd": round(prediction),
            "price_wan": prediction / 10_000,
            "unit_price_per_ping": unit_price,
            "form": normalize_form(form),
        }


def is_present(value: Any) -> bool:
    if value is pd.NA:
        return False
    if isinstance(value, str):
        return value.strip() != ""
    try:
        return not pd.isna(value)
    except TypeError:
        return True


def to_float(value: Any) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def to_int(value: Any, default: int = 0) -> int:
    parsed = to_float(value)
    return default if parsed is None else int(round(parsed))


def normalize_form(form: dict[str, str] | None) -> dict[str, str]:
    values = FIELD_DEFAULTS.copy()
    if form:
        for key, value in form.items():
            values[key] = str(value).strip()
    return values


def date_parts(date_text: str) -> tuple[int | None, int | None]:
    parsed = pd.to_datetime(date_text, errors="coerce")
    if pd.isna(parsed):
        return None, None
    return int(parsed.year), int(parsed.month)


def floor_label(value: str) -> str:
    number = to_int(value, default=0)
    if number < 0:
        return f"地下{abs(number)}層"
    if number == 0:
        return ""
    return f"{number}層"


def raw_row_from_form(form: dict[str, str]) -> dict[str, Any]:
    values = normalize_form(form)
    year, month = date_parts(values["transaction_date"])
    parking_area = to_float(values["parking_area"]) or 0.0
    transaction_target = values["transaction_target"]
    if parking_area > 0 and "車位" not in transaction_target:
        transaction_target = "房地(土地+建物)+車位"

    return {
        "交易年月日": values["transaction_date"],
        "年_西元": year,
        "月": month,
        "縣市": "台北市",
        "鄉鎮市區": values["district"],
        "交易標的": transaction_target,
        "土地移轉總面積平方公尺": to_float(values["land_area"]),
        "都市土地使用分區": values["zoning"],
        "主要用途": values["usage"],
        "主要建材": values["material"],
        "建築完成年月": values["build_date"],
        "建物移轉總面積平方公尺": to_float(values["building_area"]),
        "車位類別": values["parking_type"],
        "車位移轉總面積平方公尺": parking_area,
        "主建物面積": to_float(values["main_area"]),
        "附屬建物面積": to_float(values["aux_area"]),
        "陽台面積": to_float(values["balcony_area"]),
        "新青安": 1,
        "疫情": 0,
        "特殊交易": 0,
        "緯度": to_float(values["latitude"]),
        "經度": to_float(values["longitude"]),
        "嫌惡設施_500內": to_int(values["nuisance_500"]),
        "嫌惡設施_500到1000": np.nan,
        "學校_500內": to_int(values["school_500"]),
        "學校_500到1000": np.nan,
        "公園_500內": to_int(values["park_500"]),
        "公園_500到1000": np.nan,
        "公車站_500內": to_int(values["bus_500"]),
        "公車站_500到1000": np.nan,
        "捷運站_500內": to_int(values["mrt_500"]),
        "捷運站_500到1000": to_int(values["mrt_1000"]),
        "移轉層次": floor_label(values["floor"]),
        "總樓層數": floor_label(values["total_floors"]),
        "建物現況格局-房": to_int(values["rooms"]),
        "建物現況格局-廳": to_int(values["halls"]),
        "建物現況格局-衛": to_int(values["baths"]),
        "建物型態": values["building_type"],
    }


def parse_post_body(handler: BaseHTTPRequestHandler) -> dict[str, str]:
    length = int(handler.headers.get("Content-Length", "0") or "0")
    body = handler.rfile.read(length).decode("utf-8")
    parsed = parse_qs(body, keep_blank_values=True)
    return {key: values[-1] if values else "" for key, values in parsed.items()}


def money(value: float | int | None) -> str:
    if value is None:
        return "-"
    return f"NT${value:,.0f}"


def selected(current: str, option: str) -> str:
    return " selected" if current == option else ""


def option_html(options: list[str], current: str) -> str:
    if current and current not in options:
        options = [current] + options
    return "\n".join(
        f'<option value="{html.escape(option)}"{selected(current, option)}>{html.escape(option)}</option>'
        for option in options
    )


def input_html(label: str, name: str, values: dict[str, str], input_type: str = "text", step: str | None = None) -> str:
    step_attr = f' step="{step}"' if step else ""
    return (
        f'<label><span>{html.escape(label)}</span>'
        f'<input name="{name}" type="{input_type}" value="{html.escape(values.get(name, ""))}"{step_attr}></label>'
    )


def select_html(label: str, name: str, values: dict[str, str], options: list[str]) -> str:
    current = values.get(name, "")
    return (
        f'<label><span>{html.escape(label)}</span>'
        f'<select name="{name}">{option_html(options, current)}</select></label>'
    )


def render_page(state: PredictorState, form: dict[str, str] | None = None, result: dict[str, Any] | None = None) -> str:
    values = normalize_form(form)
    district_options = state.options.get("鄉鎮市區", [])
    material_options = state.options.get("主要建材", [])
    usage_options = state.options.get("主要用途", [])
    zoning_options = state.options.get("都市土地使用分區", [])
    parking_options = ["無車位"] + [item for item in state.options.get("車位類別", []) if item != "無車位"]
    building_options = state.options.get("建物型態", [])
    target_options = state.options.get("交易標的", ["房地(土地+建物)", "房地(土地+建物)+車位"])

    metrics = state.metrics.get("metrics", {}).get("model", {})
    accuracy = 100 - metrics.get("mape_percent", 0) if metrics else None
    accuracy_chip = (
        f"<strong>{accuracy:.2f}%</strong><span>current accuracy</span>"
        if accuracy is not None
        else "<strong>-</strong><span>current accuracy</span>"
    )

    result_html = ""
    if result:
        unit = money(result["unit_price_per_ping"]) if result["unit_price_per_ping"] else "-"
        result_html = f"""
        <section class="result">
          <div>
            <span>Predicted Total</span>
            <strong>{money(result["price_twd"])}</strong>
          </div>
          <div>
            <span>In 萬元</span>
            <strong>{result["price_wan"]:,.2f}</strong>
          </div>
          <div>
            <span>Per 坪</span>
            <strong>{unit}</strong>
          </div>
        </section>
        """

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Taipei House Price Predictor</title>
  <style>
    :root {{
      color-scheme: light;
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: #f7f7f4;
      color: #1f2933;
    }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; min-height: 100vh; }}
    header {{
      display: flex; align-items: end; justify-content: space-between; gap: 20px;
      padding: 28px min(5vw, 56px) 18px; border-bottom: 1px solid #d8d6ce;
      background: #ffffff;
    }}
    h1 {{ margin: 0; font-size: clamp(24px, 3vw, 34px); font-weight: 760; letter-spacing: 0; }}
    .sub {{ margin: 7px 0 0; color: #64707d; }}
    .chip {{
      min-width: 170px; border: 1px solid #cbd5d1; background: #eef7f3; border-radius: 8px;
      padding: 12px 14px; text-align: right;
    }}
    .chip strong {{ display: block; font-size: 24px; color: #0f766e; }}
    .chip span {{ color: #51606d; font-size: 13px; }}
    main {{ padding: 24px min(5vw, 56px) 48px; }}
    form {{ max-width: 1160px; margin: 0 auto; }}
    .grid {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 14px; }}
    .band {{ margin: 22px 0 10px; font-size: 13px; font-weight: 760; color: #3d4752; text-transform: uppercase; }}
    label {{ display: grid; gap: 6px; min-width: 0; }}
    label span {{ font-size: 13px; color: #51606d; }}
    input, select {{
      width: 100%; min-height: 42px; border: 1px solid #cfd6dc; border-radius: 6px;
      padding: 9px 10px; color: #1f2933; background: #ffffff; font-size: 15px;
    }}
    input:focus, select:focus {{ outline: 3px solid #bfe7df; border-color: #0f766e; }}
    .actions {{ display: flex; justify-content: flex-end; margin-top: 22px; }}
    button {{
      min-height: 44px; border: 0; border-radius: 6px; padding: 0 20px;
      background: #0f766e; color: white; font-size: 15px; font-weight: 720; cursor: pointer;
    }}
    button:hover {{ background: #115e59; }}
    .result {{
      max-width: 1160px; margin: 0 auto 24px; display: grid; grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 14px;
    }}
    .result div {{
      border-left: 4px solid #0f766e; background: #ffffff; padding: 16px 18px; border-radius: 8px;
      box-shadow: 0 1px 2px rgba(31, 41, 51, .06);
    }}
    .result span {{ display: block; color: #64707d; font-size: 13px; margin-bottom: 5px; }}
    .result strong {{ font-size: clamp(22px, 3vw, 32px); color: #0b3b36; }}
    @media (max-width: 900px) {{
      header {{ align-items: start; flex-direction: column; }}
      .chip {{ text-align: left; }}
      .grid, .result {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    }}
    @media (max-width: 560px) {{
      .grid, .result {{ grid-template-columns: 1fr; }}
      main {{ padding-inline: 18px; }}
      header {{ padding-inline: 18px; }}
    }}
  </style>
</head>
<body>
  <header>
    <div>
      <h1>Taipei House Price Predictor</h1>
      <p class="sub">Manual single-property prediction from the pretrained model.</p>
    </div>
    <div class="chip">{accuracy_chip}</div>
  </header>
  <main>
    {result_html}
    <form method="post">
      <div class="band">Location</div>
      <div class="grid">
        {input_html("Transaction Date", "transaction_date", values, "date")}
        {select_html("District", "district", values, district_options)}
        {input_html("Latitude", "latitude", values, "number", "0.000001")}
        {input_html("Longitude", "longitude", values, "number", "0.000001")}
      </div>

      <div class="band">Property</div>
      <div class="grid">
        {select_html("Transaction Target", "transaction_target", values, target_options)}
        {select_html("Building Type", "building_type", values, building_options)}
        {select_html("Main Usage", "usage", values, usage_options)}
        {select_html("Material", "material", values, material_options)}
        {select_html("Zoning", "zoning", values, zoning_options)}
        {input_html("Build Date", "build_date", values, "date")}
        {input_html("Floor", "floor", values, "number", "1")}
        {input_html("Total Floors", "total_floors", values, "number", "1")}
      </div>

      <div class="band">Area</div>
      <div class="grid">
        {input_html("Building Area m²", "building_area", values, "number", "0.01")}
        {input_html("Land Area m²", "land_area", values, "number", "0.01")}
        {input_html("Main Area m²", "main_area", values, "number", "0.01")}
        {input_html("Aux Area m²", "aux_area", values, "number", "0.01")}
        {input_html("Balcony Area m²", "balcony_area", values, "number", "0.01")}
        {select_html("Parking Type", "parking_type", values, parking_options)}
        {input_html("Parking Area m²", "parking_area", values, "number", "0.01")}
      </div>

      <div class="band">Layout</div>
      <div class="grid">
        {input_html("Rooms", "rooms", values, "number", "1")}
        {input_html("Living Rooms", "halls", values, "number", "1")}
        {input_html("Bathrooms", "baths", values, "number", "1")}
      </div>

      <div class="band">Nearby Counts</div>
      <div class="grid">
        {input_html("MRT within 500m", "mrt_500", values, "number", "1")}
        {input_html("MRT 500-1000m", "mrt_1000", values, "number", "1")}
        {input_html("Bus within 500m", "bus_500", values, "number", "1")}
        {input_html("Parks within 500m", "park_500", values, "number", "1")}
        {input_html("Schools within 500m", "school_500", values, "number", "1")}
        {input_html("Nuisance within 500m", "nuisance_500", values, "number", "1")}
      </div>

      <div class="actions">
        <button type="submit">Predict Price</button>
      </div>
    </form>
  </main>
</body>
</html>"""


def make_handler(state: PredictorState) -> type[BaseHTTPRequestHandler]:
    class ManualPredictHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.respond(render_page(state))

        def do_POST(self) -> None:
            form = parse_post_body(self)
            result = state.predict(form)
            self.respond(render_page(state, form=form, result=result))

        def log_message(self, format: str, *args: Any) -> None:
            print(f"{self.address_string()} - {format % args}")

        def respond(self, body: str, status: int = 200) -> None:
            encoded = body.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    return ManualPredictHandler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a local manual Taipei house price prediction UI.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Print one demo prediction and exit instead of starting the web server.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    state = PredictorState(args.model)

    if args.demo:
        result = state.predict(FIELD_DEFAULTS)
        print(f"Demo prediction: {money(result['price_twd'])} ({result['price_wan']:,.2f} 萬元)")
        return

    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    host, port = server.server_address
    print(f"Manual prediction interface: http://{host}:{port}")
    print("Press Ctrl+C to stop.")
    server.serve_forever()


if __name__ == "__main__":
    main()
