# AI-Based Weekly Retail Demand Forecasting System

**A Comparative Study of Machine Learning and Deep Learning Models for SKU-Level Sales Forecasting under Normal and Peak Demand Periods**

![Status](https://img.shields.io/badge/Project-In%20Development-orange)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Machine Learning](https://img.shields.io/badge/AI-Machine%20Learning-green)

## 1. Project Overview

This project aims to develop an AI-based weekly retail demand forecasting system that predicts sales quantities at the Stock Keeping Unit (SKU) level.

The system focuses on understanding different demand patterns across retail product categories and evaluating forecasting performance during normal periods and peak demand periods, particularly during Double Day promotional events.

Machine Learning and Deep Learning models will be compared to identify suitable forecasting approaches for different product categories and demand patterns.

The project is developed as part of an Independent Study (IS) in Data Engineering and Artificial Intelligence and the BD532 Term Project.

## 2. Research Objectives

The project has three main research objectives:

1. **Model Performance Comparison:** Compare the forecasting performance of Temporal Fusion Transformer (TFT), Long Short-Term Memory (LSTM), XGBoost, and Exponential Smoothing (ETS) for weekly SKU-level demand forecasting.

2. **Category and Demand Pattern Analysis:** Investigate forecasting performance across different retail product categories and compare model behavior under combined normal and peak demand conditions.

3. **Peak Demand Forecasting:** Evaluate the ability of forecasting models to predict demand during peak promotional periods, particularly Double Day events.

## 3. Project Scope

### 3.1 Product Categories

The study covers three retail product categories with five selected SKUs per category, resulting in 15 SKUs.

| Category | Brand | Selected SKUs |
|---|---|---:|
| High Value | YSL | 5 |
| Appliances | Signify | 5 |
| FMCG | Nivea | 5 |
| **Total** | **3 Categories** | **15** |

SKU selection is based on RFM (Recency, Frequency, Monetary) analysis.

### 3.2 Dataset Description

The project uses historical retail sales transaction data.

| Data Component | Description |
|---|---|
| Historical Period | 18–24 months, depending on category |
| Original Frequency | Daily sales transactions |
| Forecast Frequency | Weekly |
| Target Variable | Sales Quantity |
| Forecast Level | SKU-level |
| Product Categories | High Value, Appliances, FMCG |
| Promotional Events | Double Day and other promotional periods |

The daily transaction data will be aggregated into weekly sales quantities before model training.

### 3.3 Forecasting Scenarios

Two demand scenarios will be investigated:

**Scenario A: Combined Model**
- Uses both normal and peak demand observations during model training.
- Evaluates forecasting performance separately for normal and peak periods.
- Examines whether a model trained on mixed demand patterns can generalize across different demand conditions.

**Scenario B: Peak-only Model**
- Uses peak demand observations for model training.
- Focuses on forecasting performance during promotional periods.
- Evaluates whether a specialized model can better capture peak demand patterns.

## 4. Machine Learning Models

The study will compare the following forecasting models:

| Model | Model Type | Purpose |
|---|---|---|
| Temporal Fusion Transformer (TFT) | Deep Learning | Multi-horizon time series forecasting |
| LSTM | Deep Learning | Learning temporal dependencies |
| XGBoost | Machine Learning | Feature-based demand forecasting |
| ETS | Statistical Model | Baseline forecasting comparison |

XGBoost will initially be used as the Proof of Concept model for system implementation.

The remaining models will be evaluated as part of the comparative research study.

## 5. Model Evaluation Metrics

Forecasting performance will be evaluated using:

- **MAE (Mean Absolute Error):** Measures average absolute prediction errors.
- **RMSE (Root Mean Squared Error):** Penalizes larger prediction errors.
- **WAPE (Weighted Absolute Percentage Error):** Measures total absolute forecasting error relative to total actual sales.
- **Quantile Loss:** Evaluates probabilistic forecasting performance when applicable.

Model performance will be analyzed by SKU, product category, demand scenario, and forecast horizon.

## 6. System Architecture

The proposed system consists of the following components:

1. Historical Sales Data Collection
2. Data Preprocessing
3. Weekly Sales Aggregation
4. Feature Engineering
5. AI Forecasting Engine
6. Model Evaluation
7. RESTful API
8. Web-based Forecast Dashboard

### Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Deep Learning | PyTorch / TFT |
| Explainability | SHAP |
| Experiment Tracking | MLflow |
| Data Storage | Parquet |
| Backend API | FastAPI |
| Frontend Dashboard | Streamlit |
| Development Environment | Google Colab, VS Code |
| Version Control | Git, GitHub |

## 7. Project Structure

```text
retail-demand-forecasting/
│
├── data/
│   └── sample/
│
├── notebooks/
│
├── src/
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── train.py
│   └── evaluate.py
│
├── models/
│
├── api/
│   └── main.py
│
├── dashboard/
│
├── tests/
│
├── docs/
│
├── README.md
├── requirements.txt
└── .gitignore
```

## 8. Installation and Setup

### 8.1 Clone the Repository

```bash
git clone https://github.com/pannida98/retail-demand-forecasting.git

cd retail-demand-forecasting
```

### 8.2 Create a Virtual Environment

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

### 8.3 Install Dependencies

```bash
pip install -r requirements.txt
```

## 9. How to Run

The following execution workflow is planned for the system implementation.

1. Prepare and validate historical sales data.
2. Run data preprocessing and weekly sales aggregation.
3. Generate forecasting features.
4. Train and validate forecasting models.
5. Evaluate model performance.
6. Generate SHAP explanations.
7. Start the forecasting API.
8. Launch the web dashboard.

Example commands (to be enabled as the corresponding modules are implemented):

```bash
python src/preprocessing.py

python src/feature_engineering.py

python src/train.py

python src/evaluate.py
```

Start the API:

```bash
uvicorn api.main:app --reload
```

Launch the dashboard:

```bash
streamlit run dashboard/app.py
```

## 10. Data Privacy and Usage

The original sales data may contain confidential business information.

Therefore:

- No confidential company data should be uploaded to a public repository.
- Sample or anonymized datasets will be used for demonstration.
- Sensitive business information and credentials must be excluded.
- Data access and usage must comply with applicable company policies.

## 11. Current Project Status

**Project Phase: Initial Development**

| Component | Status |
|---|---|
| Research Direction | Defined |
| RFM-based SKU Selection | Prepared |
| GitHub Repository | Created |
| Project Structure | Created |
| README Documentation | In Progress |
| Weekly Dataset Preparation | In Progress |
| Exploratory Data Analysis | Planned |
| Model Training | Planned |
| Model Comparison | Planned |
| SHAP Explainability | Planned |
| REST API Development | Planned |
| Dashboard Development | Planned |

## 12. Expected Outcomes

The expected outcomes include:

- A structured weekly retail sales dataset.
- Comparative evaluation of Machine Learning and Deep Learning forecasting models.
- Analysis of demand patterns across three product categories.
- Evaluation of forecasting performance during normal and peak demand periods.
- An AI-based demand forecasting Proof of Concept.
- A REST API and interactive forecasting dashboard.

## 13. Author and Academic Context

**Project:** AI-Based Weekly Retail Demand Forecasting System

**Academic Program:** Master of Science in Data Engineering and Artificial Intelligence

**Institution:** Dhurakij Pundit University (DPU)

**Related Coursework:** BD532 Term Project

**Repository:** retail-demand-forecasting

---

*This repository is an academic project developed for research and educational purposes. The implementation and results will be updated as the project progresses.*
