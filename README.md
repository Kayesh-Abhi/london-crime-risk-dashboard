# London Crime Risk Forecasting Dashboard

This repository contains a Streamlit dashboard for an MSc Data Science dissertation project: **Spatio-Temporal Urban Crime Prediction and Hotspot Detection in London Using Interpretable Machine Learning**.
Dashboard link: https://london-crime-risk-dashboard.streamlit.app/

## Project overview

The project predicts monthly recorded crime risk across London Lower Layer Super Output Areas (LSOAs). It compares several machine learning models and presents the final Random Forest model through performance metrics, feature importance, hotspot tables, and December 2024 map outputs.

## Data sources used in the dissertation

- Metropolitan Police Service recorded crime data
- ONS population estimates
- Census 2021 economic activity data
- Index of Multiple Deprivation 2019
- Public Transport Accessibility Level data
- ONS geography lookup and boundary files

## Models compared

- Seasonal naive baseline
- Elastic Net
- Random Forest
- XGBoost
- LightGBM

## Final selected model

Random Forest was selected as the final model.

| Metric | 2024 holdout result |
|---|---:|
| MAE | 2.097 |
| RMSE | 3.702 |
| Mean Poisson Deviance | 1.034 |
| Precision@10 | 0.782 |

## Dashboard features

- Final model performance cards
- Model comparison chart
- Feature set comparison chart
- Monthly observed vs predicted crime-rate trend
- Feature importance and permutation importance charts
- December 2024 observed, predicted, and hotspot map outputs
- Hotspot table with borough filtering
- Ethics and limitations section

## How to run locally

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Skills demonstrated

Python, Pandas, machine learning, model evaluation, time-aware validation, geospatial analysis, dashboard development, explainable ML, and ethical interpretation of predictive analytics.

## Limitations

This dashboard predicts recorded crime risk, not true crime. Recorded crime can be influenced by reporting behaviour, police recording practices, and denominator issues in high-footfall areas such as central London and transport hubs.
