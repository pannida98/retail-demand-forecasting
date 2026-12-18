# Data Dictionary
## AI-Based Weekly Retail Demand Forecasting System

### 1. Dataset Overview

This dataset is designed for weekly SKU-level retail demand forecasting.

The original sales transactions are recorded daily and will be aggregated into weekly sales quantities for forecasting purposes.

The project covers three product categories:

- High Value: YSL
- Appliances: Signify
- FMCG: Nivea

A total of 15 SKUs are selected based on RFM analysis, with 5 SKUs per category.

### 2. Dataset Structure

| Column Name | Data Type | Description | Example |
|---|---|---|---|
| Week_Start | Date | Start date of the sales week | 2026-01-05 |
| SKU | String | Unique product identifier | SKU001 |
| Category | String | Product category | FMCG |
| Sales_Qty | Integer | Total units sold during the week | 120 |
| Is_Promotion | Integer | Promotion indicator (0 or 1) | 1 |
| Is_Double_Day | Integer | Double Day event indicator (0 or 1) | 1 |
| Is_Peak | Integer | Peak demand period indicator (0 or 1) | 1 |

### 3. Target Variable

**Sales_Qty**

The target variable represents the total number of units sold for each SKU during a specific week.

The forecasting task is to predict future weekly sales quantities using historical sales patterns and relevant explanatory variables.

### 4. Feature Description

- Week_Start: Identifies the beginning of each weekly observation.
- SKU: Identifies the individual product.
- Category: Represents the product category.
- Is_Promotion: Indicates whether a promotional event occurs during the relevant week.
- Is_Double_Day: Indicates whether the week contains a Double Day event.
- Is_Peak: Identifies whether the observation belongs to a defined peak demand period.

### 5. Data Validation Rules

1. Each SKU-week combination must be unique.
2. Sales_Qty must be a non-negative integer.
3. Week_Start must follow a consistent weekly calendar.
4. SKU must exist in the selected SKU master list.
5. Category must match the corresponding SKU.
6. Promotion indicators must contain either 0 or 1.
7. Missing sales weeks must be investigated and distinguished from missing source data before being filled with zero.

### 6. Data Processing

The data processing workflow consists of:

1. Collect daily sales transaction data.
2. Clean and validate the source data.
3. Map SKU and product category information.
4. Aggregate daily sales into weekly sales quantities.
5. Create a complete SKU-week calendar.
6. Generate calendar and promotion features.
7. Prepare the final dataset for model training.

### 7. Data Privacy

The original sales data may contain confidential business information.

Only anonymized or synthetic sample data should be stored in this repository. Original company sales data must remain in an authorized and secure storage environment.

### 8. Dataset Status

This data dictionary describes the planned weekly forecasting dataset. Column definitions and feature availability will be validated against the actual source data during implementation.
