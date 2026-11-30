# Forecasting recorded crime across London neighbourhoods

How much does recent crime history improve a forecast for the following month? In the 2024 comparison, the Random Forest's mean absolute error was **2.097 recorded crimes per 1,000 residents**, compared with **2.883** for a forecast that repeated the same month of the previous year. That is a **27.3% reduction in error**.

This Streamlit dashboard accompanies Kayesh Abhisheka's MSc Data Science dissertation at the University of East London, *Spatio-Temporal Urban Crime Prediction and Hotspot Detection in London Using Interpretable Machine Learning*. The app reads saved predictions and evaluation tables. You can explore the results without fitting a model.

[Open the dashboard](https://london-crime-risk-dashboard.streamlit.app/) · [Compare the five models](data/final_table_1_model_comparison.csv) · [Inspect the forecasts](data/random_forest_final_test_predictions.csv)

## Study design

The analytical panel contained 230,736 neighbourhood-months across 4,807 London Lower Layer Super Output Areas (LSOAs), from January 2021 to December 2024. Recorded crime counts from the Metropolitan Police were divided by ONS resident population estimates. Census indicators, the 2019 Index of Multiple Deprivation and public transport accessibility were aligned to 2021 neighbourhood boundaries. Areas without reliable contextual matches were excluded.

The exploratory analysis examined monthly trends and the long upper tail of neighbourhood crime rates. High values in central London matter both to the error measures and to the interpretation of the maps.

Each forecast used earlier observations for the same neighbourhood, including the previous month, the same month a year earlier and three- and six-month rolling means shifted back one month. Four expanding training windows each preceded a three-month validation block in 2023. After tuning, the models were fitted using the development period through December 2023 and compared on month-ahead forecasts across 2024. Later test months could use earlier observed test months as history.

## What the comparison showed

| Forecast | Mean absolute error per 1,000 | Monthly top-decile precision |
| --- | ---: | ---: |
| Same month last year | 2.883 | 68.6% |
| Elastic Net | 2.144 | 77.8% |
| Random Forest | 2.097 | 78.2% |
| XGBoost | 2.164 | 78.2% |
| LightGBM | 2.177 | 78.1% |

The Random Forest had the lowest absolute error, root mean squared error (3.702) and mean Poisson deviance (1.034). XGBoost had a slightly higher hotspot precision before rounding. Each month, the top decile contained 481 neighbourhoods. Precision measures how many of the predicted 481 also appeared in the observed 481, averaged across months. [Full evaluation table](data/final_table_1_model_comparison.csv)

With context, accessibility and calendar features, the Random Forest's mean absolute error was 2.675. Adding recent crime history brought it down to 2.097. The preceding six-month mean ranked first under permutation importance. These comparisons describe predictive information. They cannot establish what caused crime to change. [Feature-set comparison](data/final_table_2_feature_set_comparison_wide.csv) · [Permutation importance](data/rf_explainability_permutation_importance.csv)

## Reading the dashboard

Select a borough to compare its monthly observed and predicted rates. Select a test month to inspect its highest-ranked neighbourhoods. The three map images show **December 2024**. They stay fixed when the month or borough selection changes.

![London neighbourhoods in the highest tenth of predicted recorded crime rates in December 2024](assets/map_predicted_hotspots_top10pct.png)

[Observed rate map](assets/map_observed_crime_rate.png) · [Predicted rate map](assets/map_predicted_crime_rate.png)

## Run the results viewer

From the repository root, in an activated Python virtual environment, run:

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

[app.py](app.py) loads the CSVs in [data](data) and images in [assets](assets). [requirements.txt](requirements.txt) lists Streamlit, pandas and Plotly without version pins. The published prediction table is sufficient to recalculate the Random Forest's holdout error and monthly top-decile overlap. Rebuilding the full experiment requires the upstream inputs and preparation and training scripts.

## Interpreting the results

Recorded offences depend on reporting and police recording practices. Resident population is an imperfect measure of exposure in commuter, shopping and visitor districts. A high rate on this map cannot establish an individual's risk. The study evaluates future months in the same neighbourhoods. A different city, a later period or real-time deployment would require fresh validation, including checks on when input data became available.

A useful next experiment would compare the existing temporal features with past rates in neighbouring areas, using the same temporal folds and seasonal benchmark.
