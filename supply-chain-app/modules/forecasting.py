"""
Demand Forecasting Module
Uses Random Forest to predict future demand based on historical data.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import json


def generate_synthetic_dataset():
    """Generate a synthetic demand dataset if user does not upload one."""
    np.random.seed(42)
    n = 120  # 10 years of monthly data
    dates = pd.date_range(start="2015-01-01", periods=n, freq="MS")
    trend = np.linspace(100, 250, n)
    seasonality = 30 * np.sin(2 * np.pi * np.arange(n) / 12)
    noise = np.random.normal(0, 10, n)
    demand = trend + seasonality + noise

    df = pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "demand": np.round(demand, 2),
        "region": np.random.choice(["North", "South", "East", "West"], n),
        "cost": np.round(np.random.uniform(50, 200, n), 2),
        "delivery_time": np.round(np.random.uniform(1, 10, n), 1)
    })
    return df


def engineer_features(df):
    """Create time-based features from the date column."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df["month"] = df["date"].dt.month
    df["year"] = df["date"].dt.year
    df["quarter"] = df["date"].dt.quarter
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    df["row_index"] = np.arange(len(df))
    # Lag features
    df["lag_1"] = df["demand"].shift(1)
    df["lag_3"] = df["demand"].shift(3)
    df["lag_12"] = df["demand"].shift(12)
    df["rolling_mean_3"] = df["demand"].shift(1).rolling(3).mean()
    df = df.dropna().reset_index(drop=True)
    return df


def run_forecast(df):
    """
    Train a Random Forest model and return forecast results.
    Returns a dict with actual values, predicted values, future forecast, and metrics.
    """
    df = engineer_features(df)

    feature_cols = [
        "month", "year", "quarter", "month_sin", "month_cos",
        "row_index", "lag_1", "lag_3", "lag_12", "rolling_mean_3"
    ]

    X = df[feature_cols].values
    y = df["demand"].values
    dates = df["date"].dt.strftime("%Y-%m-%d").tolist()

    # Train/test split (last 20% as test)
    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    # Metrics
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    mape = float(np.mean(np.abs((y_test - y_pred) / (y_test + 1e-9))) * 100)

    # Future forecast (next 12 months)
    last_row = df.iloc[-1]
    last_index = int(last_row["row_index"])
    future_dates = []
    future_preds = []

    recent_demand = list(df["demand"].values[-12:])
    for i in range(1, 13):
        future_date = pd.Timestamp(df["date"].iloc[-1]) + pd.DateOffset(months=i)
        m = future_date.month
        y_val = future_date.year
        q = (m - 1) // 3 + 1
        row_idx = last_index + i
        lag1 = recent_demand[-1]
        lag3 = recent_demand[-3] if len(recent_demand) >= 3 else recent_demand[0]
        lag12 = recent_demand[-12] if len(recent_demand) >= 12 else recent_demand[0]
        roll3 = np.mean(recent_demand[-3:]) if len(recent_demand) >= 3 else lag1

        features = [[
            m, y_val, q,
            np.sin(2 * np.pi * m / 12),
            np.cos(2 * np.pi * m / 12),
            row_idx, lag1, lag3, lag12, roll3
        ]]
        pred = float(model.predict(features)[0])
        recent_demand.append(pred)
        future_dates.append(future_date.strftime("%Y-%m-%d"))
        future_preds.append(round(pred, 2))

    return {
        "train_dates": dates[:split],
        "train_actual": y_train.tolist(),
        "test_dates": dates[split:],
        "test_actual": y_test.tolist(),
        "test_predicted": [round(v, 2) for v in y_pred.tolist()],
        "future_dates": future_dates,
        "future_predicted": future_preds,
        "metrics": {
            "rmse": round(rmse, 3),
            "mape": round(mape, 3)
        }
    }
