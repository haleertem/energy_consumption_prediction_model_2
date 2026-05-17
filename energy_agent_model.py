"""
Energy Forecast Agent Model
- Trains two models: energy_consumption and renewable_share
- Saves trained model bundles as .joblib
- Runtime predicts on-demand for any requested future date/period.
"""
from __future__ import annotations

import math
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, Any, Literal

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

TARGET_ENERGY = "energy_consumption"
TARGET_RENEWABLE = "renewable_share"
TARGETS = [TARGET_ENERGY, TARGET_RENEWABLE]
LAGS = [1, 2, 3, 7, 14, 30, 60, 90, 180, 365]
ROLLS = [7, 30, 90]


def load_and_prepare_data(csv_path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["date"] = pd.to_datetime(df["date"])
    df = df[df["country"].astype(str).str.lower().eq("turkey")].copy()
    df = df.sort_values("date").drop_duplicates("date")

    full_idx = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
    df = df.set_index("date").reindex(full_idx)
    df.index.name = "date"
    df["country"] = "Turkey"

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    df[numeric_cols] = df[numeric_cols].interpolate(method="time").ffill().bfill()
    return df


def calendar_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    out = pd.DataFrame(index=index)
    out["dayofweek"] = index.dayofweek
    out["month"] = index.month
    out["dayofyear"] = index.dayofyear
    out["year"] = index.year
    out["is_weekend"] = (index.dayofweek >= 5).astype(int)

    day_num = (index - pd.Timestamp("2020-01-01")).days.values
    for period, name, ks in [(7, "week", [1, 2, 3]), (365.25, "year", [1, 2, 3, 4])]:
        for k in ks:
            out[f"{name}_sin_{k}"] = np.sin(2 * np.pi * k * day_num / period)
            out[f"{name}_cos_{k}"] = np.cos(2 * np.pi * k * day_num / period)
    return out


def make_supervised(series: pd.Series, all_index: pd.DatetimeIndex):
    features = calendar_features(all_index)
    s = series.reindex(all_index)

    for lag in LAGS:
        features[f"lag_{lag}"] = s.shift(lag)
    for window in ROLLS:
        features[f"roll_mean_{window}"] = s.shift(1).rolling(window).mean()
        features[f"roll_std_{window}"] = s.shift(1).rolling(window).std()

    data = features.copy()
    data["y"] = s
    data = data.dropna()
    return data.drop(columns="y"), data["y"]


def regression_metrics(y_true, y_pred) -> Dict[str, float]:
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(math.sqrt(mean_squared_error(y_true, y_pred))),
        "MAPE_percent": float(np.mean(np.abs((y_true - y_pred) / np.where(np.abs(y_true) < 1e-9, np.nan, y_true))) * 100),
        "R2": float(r2_score(y_true, y_pred)),
    }


def _one_step_features(history: pd.Series, prediction_date: pd.Timestamp, feature_names) -> pd.DataFrame:
    features = calendar_features(pd.DatetimeIndex([prediction_date]))

    for lag in LAGS:
        lag_date = prediction_date - pd.Timedelta(days=lag)
        features[f"lag_{lag}"] = history.loc[lag_date] if lag_date in history.index else np.nan

    for window in ROLLS:
        values = history.loc[:prediction_date - pd.Timedelta(days=1)].tail(window)
        features[f"roll_mean_{window}"] = values.mean()
        features[f"roll_std_{window}"] = values.std()

    return features[feature_names]


def recursive_forecast(model, history: pd.Series, future_index: pd.DatetimeIndex, target_name: str) -> pd.Series:
    hist = history.copy()
    predictions = []

    for prediction_date in future_index:
        x = _one_step_features(hist, prediction_date, model.feature_names_in_)
        pred = float(model.predict(x)[0])
        if target_name == TARGET_RENEWABLE:
            pred = max(0.0, min(100.0, pred))
        hist.loc[prediction_date] = pred
        predictions.append(pred)

    return pd.Series(predictions, index=future_index, name=target_name)


def train_and_save(csv_path: str | Path, model_dir: str | Path) -> Dict[str, Any]:
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    df = load_and_prepare_data(csv_path)

    train_end = pd.Timestamp("2023-12-31")
    test_start = pd.Timestamp("2024-01-01")
    test_end = pd.Timestamp("2024-12-31")

    candidate = Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=10.0)),
    ])

    metrics: Dict[str, Any] = {}
    residual_quantiles: Dict[str, Any] = {}

    for target in TARGETS:
        X, y = make_supervised(df[target], df.index)
        train_mask = X.index <= train_end
        test_mask = (X.index >= test_start) & (X.index <= test_end)

        model = clone(candidate)
        model.fit(X.loc[train_mask], y.loc[train_mask])
        holdout_pred = model.predict(X.loc[test_mask])
        metrics[target] = regression_metrics(y.loc[test_mask], holdout_pred)

        residuals = y.loc[test_mask] - holdout_pred
        residual_quantiles[target] = {
            "low80": float(residuals.quantile(0.10)),
            "high80": float(residuals.quantile(0.90)),
            "low95": float(residuals.quantile(0.025)),
            "high95": float(residuals.quantile(0.975)),
            "std": float(residuals.std(ddof=1)),
        }

        final_model = clone(candidate)
        final_model.fit(X, y)

        bundle = {
            "target": target,
            "model": final_model,
            "history": df[target].rename(target),
            "last_training_date": df.index.max(),
            "metrics": metrics[target],
            "residual_quantiles": residual_quantiles[target],
            "lags": LAGS,
            "rolls": ROLLS,
        }
        joblib.dump(bundle, model_dir / f"trained_{target}_model.pkl")

    summary = {
        "training_date_start": str(df.index.min().date()),
        "training_date_end": str(df.index.max().date()),
        "row_count": int(len(df)),
        "metrics": metrics,
        "model_files": [
            "trained_energy_consumption_model.pkl",
            "trained_renewable_share_model.pkl",
        ],
    }
    joblib.dump(summary, model_dir / "training_summary.pkl")
    pd.DataFrame([
        {"target": target, **values} for target, values in metrics.items()
    ]).to_csv(model_dir / "model_metrics.csv", index=False)
    return summary


@dataclass
class EnergyForecastAgent:
    model_dir: str | Path

    def __post_init__(self):
        self.model_dir = Path(self.model_dir)
        self.energy_bundle = joblib.load(self.model_dir / "trained_energy_consumption_model.pkl")
        self.renewable_bundle = joblib.load(self.model_dir / "trained_renewable_share_model.pkl")

    def _daily_forecast_until(self, target_date: str | pd.Timestamp) -> pd.DataFrame:
        target_date = pd.to_datetime(target_date)
        last_date = self.energy_bundle["last_training_date"]

        if target_date <= last_date:
            raise ValueError(f"Tahmin tarihi eğitim verisinden sonra olmalı. Son eğitim tarihi: {last_date.date()}")

        future_index = pd.date_range(last_date + pd.Timedelta(days=1), target_date, freq="D")

        energy_pred = recursive_forecast(
            self.energy_bundle["model"],
            self.energy_bundle["history"],
            future_index,
            TARGET_ENERGY,
        )
        renewable_share_pred = recursive_forecast(
            self.renewable_bundle["model"],
            self.renewable_bundle["history"],
            future_index,
            TARGET_RENEWABLE,
        )

        df = pd.DataFrame({
            "date": future_index,
            "predicted_energy_consumption": energy_pred.values,
            "predicted_renewable_share_percent": renewable_share_pred.values,
        })
        df["predicted_renewable_energy"] = (
            df["predicted_energy_consumption"] * df["predicted_renewable_share_percent"] / 100.0
        )
        df["predicted_nonrenewable_energy"] = (
            df["predicted_energy_consumption"] - df["predicted_renewable_energy"]
        )
        return df

    def predict_daily(self, target_date: str) -> Dict[str, Any]:
        df = self._daily_forecast_until(target_date)
        row = df.iloc[-1].to_dict()
        q_energy = self.energy_bundle["residual_quantiles"]
        q_share = self.renewable_bundle["residual_quantiles"]

        row["date"] = str(pd.to_datetime(row["date"]).date())
        row["energy_95_interval"] = [
            max(0.0, row["predicted_energy_consumption"] + q_energy["low95"]),
            row["predicted_energy_consumption"] + q_energy["high95"],
        ]
        row["renewable_share_95_interval"] = [
            max(0.0, min(100.0, row["predicted_renewable_share_percent"] + q_share["low95"])),
            max(0.0, min(100.0, row["predicted_renewable_share_percent"] + q_share["high95"])),
        ]
        row["model_metrics"] = {
            "energy_consumption": self.energy_bundle["metrics"],
            "renewable_share": self.renewable_bundle["metrics"],
        }
        return row

    def predict_period(self, start_date: str, end_date: str, level: Literal["daily", "weekly", "monthly"] = "daily") -> pd.DataFrame:
        end = pd.to_datetime(end_date)
        start = pd.to_datetime(start_date)
        daily = self._daily_forecast_until(end)
        daily = daily[(daily["date"] >= start) & (daily["date"] <= end)].copy()

        if level == "daily":
            return daily

        freq = "W-MON" if level == "weekly" else "MS"
        grouped = daily.set_index("date").resample(freq)
        out = grouped[["predicted_energy_consumption", "predicted_renewable_energy", "predicted_nonrenewable_energy"]].sum()
        out["predicted_renewable_share_percent"] = (
            out["predicted_renewable_energy"] / out["predicted_energy_consumption"] * 100.0
        )
        out = out.reset_index().rename(columns={"date": "period_start"})
        out.insert(0, "level", level)
        return out


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, help="Training CSV path")
    parser.add_argument("--model-dir", default="models", help="Folder to save/load models")
    parser.add_argument("--train", action="store_true", help="Train and save model files")
    parser.add_argument("--predict-date", help="Example: 2027-03-12")
    args = parser.parse_args()

    if args.train:
        print(train_and_save(args.csv, args.model_dir))

    if args.predict_date:
        agent = EnergyForecastAgent(args.model_dir)
        print(agent.predict_daily(args.predict_date))
