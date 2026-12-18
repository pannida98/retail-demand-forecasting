# AI-Based Weekly Retail Demand Forecasting System

**A Comparative Study of Machine Learning and Deep Learning Models for SKU-Level Sales Forecasting under Normal and Peak Demand Periods**

![Project Status](https://img.shields.io/badge/Project-POC%20Completed-blue)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Machine Learning](https://img.shields.io/badge/AI-Machine%20Learning-green)
![API](https://img.shields.io/badge/API-FastAPI-009688)

---

## 1. Project Overview

This project aims to develop an AI-based weekly retail demand forecasting system that predicts sales quantities at the Stock Keeping Unit (SKU) level.

The system focuses on understanding different demand patterns across retail product categories and evaluating forecasting performance during normal and peak demand periods, particularly during Double Day promotional events.

The research explores Machine Learning, Deep Learning, and statistical forecasting approaches to identify suitable forecasting methods for different product categories and demand patterns.

An initial Proof of Concept (POC) has been implemented using XGBoost and a synthetic weekly retail sales dataset. The POC demonstrates the end-to-end forecasting workflow, including feature engineering, model evaluation, explainability using SHAP, and prediction through a RESTful API.

This project is developed as part of an Independent Study (IS) in Data Engineering and Artificial Intelligence and the BD532 Term Project.

## 2. Research Objectives

The project has three main research objectives:

1. **Model Performance Comparison:** Compare the forecasting performance of Temporal Fusion Transformer (TFT), Long Short-Term Memory (LSTM), XGBoost, and Exponential Smoothing (ETS) for weekly SKU-level demand forecasting.

2. **Category and Demand Pattern Analysis:** Investigate forecasting performance across different retail product categories and examine model behavior under normal and peak demand conditions.

3. **Peak Demand Forecasting:** Evaluate the ability of forecasting models to predict demand during peak promotional periods, particularly Double Day events.

## 3. Project Scope

### 3.1 Product Categories

The research covers three retail product categories with five selected SKUs per category, resulting in 15 SKUs.

| Category | Brand | Selected SKUs |
|---|---|---:|
| High Value | YSL | 5 |
| Appliances | Signify | 5 |
| FMCG | Nivea | 5 |
| **Total** | **3 Categories** | **15** |

SKU selection is based on RFM (Recency, Frequency, Monetary) analysis.

### 3.2 Dataset Description

The intended research dataset consists of historical retail sales transaction data.

| Data Component | Description |
|---|---|
| Historical Period | 18–24 months, depending on category |
| Original Frequency | Daily sales transactions |
| Forecast Frequency | Weekly |
| Target Variable | Sales Quantity |
| Forecast Level | SKU-level |
| Product Categories | High Value, Appliances, FMCG |
| Promotional Events | Double Day and other promotional periods |

Daily sales transactions are aggregated into weekly sales quantities before model training.

**Important:** The current POC uses a synthetic dataset for demonstration and technical validation. It does not represent actual company sales data or real-world forecasting performance.

### 3.3 Forecasting Scenarios

Two demand scenarios are considered in the research design:

**Scenario A: Combined Model**
- Uses both normal and peak demand observations during model training.
- Evaluates forecasting performance separately for normal and peak periods.
- Examines whether a model trained on mixed demand patterns can generalize across different demand conditions.

**Scenario B: Peak-only Model**
- Uses peak demand observations for model training.
- Focuses on forecasting performance during promotional periods.
- Evaluates whether a specialized model can better capture peak demand patterns.

These scenarios are part of the planned comparative research study and are not yet fully implemented in the current POC.

## 4. Machine Learning Models

The research will compare the following forecasting models:

| Model | Model Type | Purpose |
|---|---|---|
| Temporal Fusion Transformer (TFT) | Deep Learning | Multi-horizon time series forecasting |
| LSTM | Deep Learning | Learning temporal dependencies |
| XGBoost | Machine Learning | Feature-based demand forecasting |
| ETS | Statistical Model | Baseline forecasting comparison |

**Current POC implementation:** XGBoost is the first model implemented to demonstrate the forecasting pipeline. The remaining models will be evaluated as part of the comparative research study.

### 4.1 XGBoost POC Experiments

Three feature configurations were evaluated to examine the contribution of historical sales, rolling statistics, calendar information, and promotional indicators.

| Version | Feature Configuration |
|---|---|
| V1: Lag Only | Lag_1, Lag_2, Lag_4 |
| V2: Lag + Rolling | Lag features and rolling mean features |
| V3: Lag + Rolling + Calendar + Promotion | Lag features, rolling statistics, calendar features, and promotional indicators |

The best-performing configuration was selected based on WAPE.

## 5. Model Evaluation

### 5.1 Evaluation Metrics

Forecasting performance is evaluated using:

- **MAE (Mean Absolute Error):** Measures the average absolute difference between actual and predicted sales quantities.
- **RMSE (Root Mean Squared Error):** Penalizes larger prediction errors more heavily.
- **WAPE (Weighted Absolute Percentage Error):** Measures total absolute forecasting error relative to total actual sales.
- **Quantile Loss:** Intended for evaluating probabilistic forecasting performance when applicable.

### 5.2 POC Experimental Results

The following results were obtained from the synthetic weekly retail sales dataset using a chronological training and testing split.

| Model Version | MAE | RMSE | WAPE |
|---|---:|---:|---:|
| V1: Lag Only | 11.23 | 21.89 | 21.86% |
| V2: Lag + Rolling | 10.98 | 21.96 | 21.38% |
| V3: Lag + Rolling + Calendar + Promotion | **6.19** | **10.68** | **12.06%** |

**POC Observation:**

V3 achieved the lowest MAE, RMSE, and WAPE among the three tested configurations on the synthetic dataset. This indicates that adding calendar and promotional features improved forecasting performance in this experimental setup.

These results are preliminary and should not be interpreted as evidence of real-world forecasting accuracy. Further validation using actual retail sales data is required.

### 5.3 Experiment Outputs

The experiment generates the following artifacts:

- `model_metrics.csv` – Evaluation metrics for each model version.
- `test_predictions.csv` – Actual and predicted sales quantities.
- `run_summary.json` – Experiment summary and selected model information.

## 6. Model Explainability with SHAP

SHAP (SHapley Additive exPlanations) is used to interpret the contribution of individual features to the XGBoost forecasting predictions.

The POC includes:

- Global feature importance analysis.
- SHAP summary visualization.
- Individual prediction explanations using waterfall plots.
- Case studies covering peak and normal demand observations.

The global SHAP analysis indicates that historical sales features, particularly Lag_1 and Rolling_Mean_8, have substantial influence on model predictions in the synthetic experiment.

Promotional indicators, including Is_Double_Day and Is_Promotion, also contribute to the model's predictions.

SHAP results are intended to support model interpretation and should be evaluated further using actual retail sales data.

## 7. System Architecture

The proposed system consists of the following components:

1. Historical Sales Data Collection
2. Data Preprocessing
3. Weekly Sales Aggregation
4. Feature Engineering
5. AI Forecasting Engine
6. Model Evaluation
7. Model Explainability
8. RESTful API
9. Web-based Forecast Dashboard

### 7.1 Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Deep Learning | PyTorch / TFT (Planned) |
| Explainability | SHAP |
| Data Storage | CSV, Parquet (Planned) |
| Backend API | FastAPI |
| Frontend Dashboard | Streamlit (Planned) |
| Development Environment | Google Colab |
| Version Control | Git, GitHub |

Technologies marked as planned represent potential components for future research development and are not part of the completed POC.

## 8. REST API Implementation

A RESTful API was developed using FastAPI to serve predictions from the trained XGBoost model.

### 8.1 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API welcome message |
| GET | `/health` | Checks API and model availability |
| POST | `/predict` | Generates weekly sales predictions |

### 8.2 Prediction Response

The prediction endpoint accepts the required model features and returns the predicted weekly sales quantity.

Example response:

```json
{
  "model_version": "V3_lag_rolling_calendar_promo",
  "predicted_sales_qty": 78.33,
  "unit": "units",
  "status": "success"
}
```

### 8.3 API Testing

The API was tested using Swagger UI and three prediction test cases.

| Test Case | SKU | Demand Scenario | Actual Sales | Predicted Sales | HTTP Status |
|---|---|---|---:|---:|---:|
| 1 | NIVEA_001 | Peak | 123 | 78.33 | 200 |
| 2 | NIVEA_005 | Normal | 106 | 147.27 | 200 |
| 3 | SIGNIFY_004 | Normal | 28 | 31.58 | 200 |

The test results demonstrate that the API can load the trained model and return prediction responses for the tested input cases.

The test cases are based on the synthetic dataset.

## 9. Project Structure

```text
retail-demand-forecasting/
│
├── data/
│   └── sample/
│       └── weekly_sales_sample.csv
│
├── notebooks/
│
├── src/
│   └── train.py
│
├── models/
│   └── best_xgboost_model.joblib
│
├── api/
│   └── main.py
│
├── outputs/
│   ├── model_metrics.csv
│   ├── test_predictions.csv
│   ├── run_summary.json
│   │
│   ├── shap/
│   │   ├── shap_global_importance.csv
│   │   ├── shap_global_importance.png
│   │   ├── shap_case_1.png
│   │   ├── shap_case_2.png
│   │   ├── shap_case_3.png
│   │   └── shap_test_cases.csv
│   │
│   └── api/
│       └── api_test_results.csv
│
├── dashboard/
├── tests/
│
├── docs/
│   ├── README_POC.md
│   └── data_dictionary.md
│
├── README.md
├── requirements.txt
└── .gitignore
```

## 10. Installation and Setup

### 10.1 Clone the Repository

```bash
git clone https://github.com/pannida98/retail-demand-forecasting.git

cd retail-demand-forecasting
```

### 10.2 Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows**

```bash
venv\Scripts\activate
```

**macOS / Linux**

```bash
source venv/bin/activate
```

### 10.3 Install Dependencies

```bash
pip install -r requirements.txt
```

## 11. How to Run

The following workflow describes the current POC and planned system development.

### 11.1 Train the XGBoost Model

Run the training script from the project root:

```bash
python src/train.py
```

The script generates model evaluation results, test predictions, a run summary, and the selected trained model.

### 11.2 Start the Forecasting API

From the project root:

```bash
uvicorn main:app --app-dir api --reload
```

Open the API documentation in a browser:

```text
http://127.0.0.1:8000/docs
```

**Note:** The API source code and model file must be available in the expected project paths before starting the service.

### 11.3 Future Dashboard Development

The interactive dashboard is planned for a future development phase.

## 12. Data Privacy and Usage

The original sales data may contain confidential business information.

Therefore:

- No confidential company data should be uploaded to a public repository.
- Synthetic, sample, or anonymized datasets should be used for demonstration.
- Sensitive business information and credentials must be excluded.
- Data access and usage must comply with applicable company policies.

## 13. Current Project Status

The project is currently at the Proof of Concept stage.

| Component | Status |
|---|---|
| Research Direction | Completed |
| RFM-based SKU Selection | Prepared |
| GitHub Repository | Completed |
| Project Structure | Completed |
| Synthetic Weekly Dataset | Completed |
| XGBoost V1–V3 Experiments | Completed |
| Model Evaluation | Completed |
| SHAP Explainability | Completed |
| FastAPI Development | Completed |
| API Prediction Testing | Completed |
| Real Retail Dataset Validation | Planned |
| TFT / LSTM / ETS Comparison | Planned |
| Category-level Model Comparison | Planned |
| Peak-only Model Evaluation | Planned |
| Interactive Dashboard | Planned |

## 14. Expected Outcomes

The expected outcomes of the overall research include:

- A structured weekly retail sales dataset.
- Comparative evaluation of Machine Learning and Deep Learning forecasting models.
- Analysis of demand patterns across three product categories.
- Evaluation of forecasting performance during normal and peak demand periods.
- An explainable AI-based demand forecasting system.
- A REST API for weekly sales prediction.
- An interactive forecasting dashboard.

## 15. Author and Academic Context

**Project:** AI-Based Weekly Retail Demand Forecasting System

**Academic Program:** Master of Science in Data Engineering and Artificial Intelligence

**Institution:** Dhurakij Pundit University (DPU)

**Related Coursework:** BD532 Term Project

**Repository:** retail-demand-forecasting

---

*This repository is an academic project developed for research and educational purposes. The current implementation is a Proof of Concept using synthetic data. Further experiments and validation using actual retail sales data will be conducted as part of the Independent Study.*

