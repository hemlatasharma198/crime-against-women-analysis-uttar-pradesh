# Crime Against Women — Uttar Pradesh

An interactive data analytics and machine learning application for
analyzing crime against women in Uttar Pradesh.

The project combines historical data analysis, district-level crime
profiling, and a test of machine learning-based next-year estimates
through a Streamlit dashboard.

---

## Key Findings (2001-2014)

- Average yearly reported cases rose **37%** between 2009-11 and 2012-14.
- Over the same periods, assault to outrage modesty rose 112% while insult to modesty fell 98%. A swing this large may reflect a change in how cases were recorded, so treat these two with caution.
- Lucknow, Kanpur Nagar and Agra have the highest cumulative counts.
- A Random Forest did **not** beat the baseline of repeating last year's total.

Counts are reported cases, not adjusted for population. They do not measure how safe a district is.

## Project Overview

This project analyzes historical crime data related to women in
Uttar Pradesh and provides an interactive interface to explore
patterns across years, districts, and crime categories.

The application has two major analytical layers:

1. **District Risk Profile**
   - Compares the historical crime burden of districts.
   - Identifies the top crime categories for a selected district.
   - Shows recent crime trends.
   - Provides preventive focus areas based on the identified categories.

2. **Next-Year Crime Forecast**
   - Uses previous-year district-level crime data.
   - Predicts next-year total crime using a Random Forest Regressor.

---

## Features

### Crime Analysis

Explore historical crime patterns using:

- Year-wise crime analysis
- Crime category distribution
- District-wise crime comparison
- Top districts by reported crime

### District Risk Profile

Select a district and view:

- Burden percentile in the latest year
- Historical Burden Band
- Overall crime trend
- Top 3 crime categories
- Relative crime indicators
- Preventive focus areas

> The burden percentile is a relative historical measure
> based on reported crime counts. It is not a probability of future
> crime occurrence.

### Crime Prediction

The application uses previous-year crime information to forecast
next-year total crime for a district.

### Model Performance

The dashboard provides:

- MAE
- RMSE
- R² Score
- Actual vs Predicted comparison
- Feature Importance

### Key Insights

The application summarizes important findings from:

- Crime categories
- Year-wise trends
- District-wise crime
- Machine learning analysis

---

## Crime Categories

The dataset contains the following crime categories:

- Rape
- Kidnapping / Abduction
- Dowry Deaths
- Assault to Outrage Modesty
- Insult to Modesty of Women
- Cruelty by Husband or Relatives
- Importation of Girls

---

## Machine Learning

### Model Used

**Random Forest Regressor**

The model predicts next-year total crime using previous-year
district-level crime information.

### Features

The model uses:

- Previous-year Rape
- Previous-year Kidnapping / Abduction
- Previous-year Dowry Deaths
- Previous-year Assault to Outrage Modesty
- Previous-year Insult to Modesty
- Previous-year Cruelty by Husband / Relatives
- Previous-year Importation of Girls
- Previous-year Total Crime

A time-based train-test split was used so that earlier years were
used for training and later years for evaluation.

### Model Performance (test years 2012-2014)

| Metric | Random Forest | Baseline: last year's total |
|---|---:|---:|
| MAE | 84.74 | 82.99 |
| RMSE | 141.98 | 133.89 |
| R² | 0.785 | 0.809 |

The baseline is slightly better on all three, so the model is a demonstration rather than a useful forecast.

---

## Rebuild the data and model

```bash
pip install -r requirements.txt
python build_data.py
```

Renamed districts (for example J.P. Nagar and Amroha) are merged in `districts.py`, giving 75 districts.

---

## Technology Stack

### Programming & Analysis
- Python
- Pandas
- NumPy
- Scikit-learn
- Jupyter Notebook

### Visualization
- Matplotlib
- Streamlit

### Machine Learning
- Random Forest Regressor
- Joblib

### Application
- Streamlit

---

## Project Structure

```text
crime_against_women/
│
├── app.py
├── crime_agaisnt_women_analysis.ipynb
│
├── build_data.py
├── districts.py
├── up_women_crime.csv
├── district_risk_profile.csv
│
├── crime_prediction_model.pkl
├── model_performance.csv
├── prediction_comparison.csv
├── feature_importance.csv
│
├── requirements.txt
├── .gitignore
└── README.md