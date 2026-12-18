"""
Proof of Concept: weekly SKU-level demand forecasting with XGBoost.

IMPORTANT:
- The bundled CSV is synthetic demonstration data, not company sales data.
- This script uses a chronological split and lagged features.
- It evaluates one-step-ahead weekly forecasts on the held-out final 20% of weeks.
- The three versions are feature-set experiments, not three different algorithms.
"""

from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "sample" / "weekly_sales_sample.csv"
OUTPUT_DIR = ROOT / "outputs"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

TARGET = "Sales_Qty"
ID_COLS = ["Week_Start", "SKU", "Category"]

def wape(y_true, y_pred):
    denom = np.abs(y_true).sum()
    return float(np.abs(y_true - y_pred).sum() / denom * 100) if denom else float("nan")

def build_features(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()
    data["Week_Start"] = pd.to_datetime(data["Week_Start"])
    data = data.sort_values(["SKU", "Week_Start"]).reset_index(drop=True)

    # All target-derived features are shifted so the current week's target is not used.
    grouped = data.groupby("SKU", sort=False)[TARGET]
    data["Lag_1"] = grouped.shift(1)
    data["Lag_2"] = grouped.shift(2)
    data["Lag_4"] = grouped.shift(4)
    data["Rolling_Mean_4"] = grouped.transform(
        lambda s: s.shift(1).rolling(window=4, min_periods=4).mean()
    )
    data["Rolling_Mean_8"] = grouped.transform(
        lambda s: s.shift(1).rolling(window=8, min_periods=8).mean()
    )
    data["Week_Of_Year"] = data["Week_Start"].dt.isocalendar().week.astype(int)
    data["Month"] = data["Week_Start"].dt.month
    data["SKU_Code"] = data["SKU"].astype("category").cat.codes
    data["Category_Code"] = data["Category"].astype("category").cat.codes
    return data

def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    raw = pd.read_csv(DATA_PATH)
    required = ID_COLS + [TARGET, "Is_Promotion", "Is_Double_Day", "Is_Peak"]
    missing = [c for c in required if c not in raw.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    featured = build_features(raw).dropna().reset_index(drop=True)

    # Chronological split by unique week, not random row split.
    unique_weeks = sorted(featured["Week_Start"].unique())
    split_idx = int(len(unique_weeks) * 0.80)
    train_weeks = set(unique_weeks[:split_idx])
    test_weeks = set(unique_weeks[split_idx:])
    train = featured[featured["Week_Start"].isin(train_weeks)].copy()
    test = featured[featured["Week_Start"].isin(test_weeks)].copy()

    feature_sets = {
        "V1_lag_only": [
            "SKU_Code", "Category_Code", "Lag_1", "Lag_2", "Lag_4"
        ],
        "V2_lag_rolling": [
            "SKU_Code", "Category_Code", "Lag_1", "Lag_2", "Lag_4",
            "Rolling_Mean_4", "Rolling_Mean_8"
        ],
        "V3_lag_rolling_calendar_promo": [
            "SKU_Code", "Category_Code", "Lag_1", "Lag_2", "Lag_4",
            "Rolling_Mean_4", "Rolling_Mean_8", "Week_Of_Year", "Month",
            "Is_Promotion", "Is_Double_Day", "Is_Peak"
        ],
    }

    metrics = []
    all_predictions = []
    best_name, best_wape, best_model = None, float("inf"), None

    for version, features in feature_sets.items():
        model = XGBRegressor(
            n_estimators=250,
            max_depth=4,
            learning_rate=0.04,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=4
        )
        model.fit(train[features], train[TARGET])
        pred = np.maximum(0, model.predict(test[features]))
        y = test[TARGET].to_numpy()

        mae = float(mean_absolute_error(y, pred))
        rmse = float(np.sqrt(mean_squared_error(y, pred)))
        model_wape = wape(y, pred)

        metrics.append({
            "Model_Version": version,
            "MAE": mae,
            "RMSE": rmse,
            "WAPE_percent": model_wape,
            "Train_Rows": len(train),
            "Test_Rows": len(test),
            "Features": ", ".join(features)
        })

        pred_frame = test[ID_COLS + [TARGET, "Is_Peak"]].copy()
        pred_frame["Model_Version"] = version
        pred_frame["Predicted_Sales_Qty"] = pred
        all_predictions.append(pred_frame)

        if model_wape < best_wape:
            best_name, best_wape, best_model = version, model_wape, model
            joblib.dump(
                {"model": model, "features": features, "model_version": version},
                MODEL_DIR / "best_xgboost_model.joblib"
            )

    metrics_df = pd.DataFrame(metrics).sort_values("WAPE_percent")
    metrics_df.to_csv(OUTPUT_DIR / "model_metrics.csv", index=False)
    pd.concat(all_predictions, ignore_index=True).to_csv(
        OUTPUT_DIR / "test_predictions.csv", index=False
    )

    summary = {
        "best_version_by_test_wape": best_name,
        "best_test_wape_percent": best_wape,
        "note": "Results are from synthetic sample data and are for demonstration only."
    }
    (OUTPUT_DIR / "run_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("\nModel comparison (synthetic sample data):")
    print(metrics_df[["Model_Version", "MAE", "RMSE", "WAPE_percent"]].to_string(index=False))
    print(f"\nBest version by test WAPE: {best_name}")
    print(f"Outputs saved under: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
