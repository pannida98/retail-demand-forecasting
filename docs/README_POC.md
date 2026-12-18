# Retail Demand Forecasting – Proof of Concept

This folder contains a small, runnable XGBoost proof of concept for weekly SKU-level sales forecasting.

## Data notice
`data/sample/weekly_sales_sample.csv` is **synthetic demonstration data** generated for this academic prototype. It is not actual company sales data and must not be presented as real business results.

## Dataset
- 15 sample SKUs across High Value, Appliances, and FMCG
- 52 weekly observations per SKU (780 rows)
- Target: `Sales_Qty`
- Promotional indicators: `Is_Promotion`, `Is_Double_Day`, `Is_Peak`

The promotion flags are illustrative, not a verified historical promotion calendar.

## Setup
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Run
From the project root:
```bash
python src/train.py
```

## Outputs
The script creates:
- `outputs/model_metrics.csv`
- `outputs/test_predictions.csv`
- `outputs/run_summary.json`
- `models/best_xgboost_model.joblib`

## Experiment design
Three XGBoost feature configurations are compared:
1. V1: lag features
2. V2: lag + rolling mean features
3. V3: lag + rolling + calendar + promotion features

A chronological 80/20 split is used by week. Lag and rolling features are shifted to avoid using the current week's target as an input. This prototype evaluates one-step-ahead predictions on the held-out period; it is not yet a full multi-horizon TFT/LSTM comparison.

## Limitations
- Synthetic data is only for testing the pipeline.
- Metrics from this dataset are not evidence of real-world forecasting performance.
- Validate the weekly calendar, promotion definitions, and missing-week treatment against the approved real dataset before using this workflow for the IS.
