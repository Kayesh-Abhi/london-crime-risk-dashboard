from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="London Crime Risk Forecasting Dashboard",
    page_icon="📍",
    layout="wide",
)

DATA_DIR = Path("data")
ASSET_DIR = Path("assets")


@st.cache_data
def load_csv(filename: str) -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / filename)


model_results = load_csv("final_table_1_model_comparison.csv")
feature_sets = load_csv("final_table_2_feature_set_comparison_wide.csv")
final_model = load_csv("final_table_3_final_model_summary.csv")
rf_importance = load_csv("rf_explainability_feature_importance.csv")
perm_importance = load_csv("rf_explainability_permutation_importance.csv")
top_hotspots = load_csv("rf_top_10_predicted_hotspots.csv")
monthly_trend = load_csv("monthly_trend.csv")
map_summary = load_csv("map_summary_target_month.csv")
predicted_hotspots = load_csv("predicted_hotspots_target_month.csv")
rf_predictions = load_csv("random_forest_final_test_predictions.csv")

# Clean dates
monthly_trend["month"] = pd.to_datetime(monthly_trend["month"])
rf_predictions["month"] = pd.to_datetime(rf_predictions["month"])
top_hotspots["month"] = pd.to_datetime(top_hotspots["month"])

st.title("London Crime Risk Forecasting Dashboard")
st.caption("Spatio-Temporal Urban Crime Prediction and Hotspot Detection using Interpretable Machine Learning")

st.markdown(
    """
This dashboard presents the main outputs from an MSc Data Science dissertation project. The project predicts monthly recorded crime risk across London LSOAs and identifies likely hotspot areas using interpretable machine learning.
"""
)

st.info(
    "Portfolio story: this project demonstrates Python, machine learning, time-aware validation, geospatial analysis, model evaluation, explainability, and ethical interpretation."
)

# Sidebar
st.sidebar.title("Dashboard controls")
selected_borough = st.sidebar.selectbox(
    "Filter predictions by borough",
    ["All boroughs"] + sorted(rf_predictions["LAD23NM"].dropna().unique().tolist()),
)
selected_month = st.sidebar.selectbox(
    "Select 2024 test month",
    sorted(rf_predictions["month"].dt.strftime("%Y-%m").unique().tolist()),
    index=len(sorted(rf_predictions["month"].dt.strftime("%Y-%m").unique().tolist())) - 1,
)

# Final model metrics
st.subheader("1. Final Model Performance")

summary = final_model.iloc[0]
col1, col2, col3, col4 = st.columns(4)
col1.metric("MAE", f"{summary['final_test_mae']:.3f}")
col2.metric("RMSE", f"{summary['final_test_rmse']:.3f}")
col3.metric("MPD", f"{summary['final_test_mean_poisson_deviance']:.3f}")
col4.metric("Precision@10", f"{summary['final_test_precision_at_10']:.3f}")

st.markdown(
    """
**Random Forest** was selected as the final model because it achieved the strongest overall performance on the 2024 holdout test set.
"""
)

left, right = st.columns([1.2, 1])
with left:
    fig_mae = px.bar(
        model_results.sort_values("mae"),
        x="model",
        y="mae",
        text=model_results.sort_values("mae")["mae"].round(3),
        title="Model Comparison by MAE - Lower is Better",
    )
    fig_mae.update_layout(xaxis_title="Model", yaxis_title="MAE")
    st.plotly_chart(fig_mae, use_container_width=True)
with right:
    st.dataframe(
        model_results[["model", "mae", "rmse", "mean_poisson_deviance", "precision_at_10", "selected_as_final_model"]],
        use_container_width=True,
        hide_index=True,
    )

# Feature set comparison
st.subheader("2. Feature Set Comparison")

feature_plot = feature_sets[["feature_set", "elastic_net_mae", "random_forest_mae"]].melt(
    id_vars="feature_set", var_name="model", value_name="MAE"
)
feature_plot["model"] = feature_plot["model"].replace(
    {"elastic_net_mae": "Elastic Net", "random_forest_mae": "Random Forest"}
)

fig_feature_sets = px.bar(
    feature_plot,
    x="feature_set",
    y="MAE",
    color="model",
    barmode="group",
    title="Effect of Adding Accessibility, Calendar and Temporal Lag Features",
)
fig_feature_sets.update_layout(xaxis_title="Feature Set", yaxis_title="MAE")
st.plotly_chart(fig_feature_sets, use_container_width=True)

st.markdown(
    """
The full temporal feature set performed best. This supports the main finding that lagged crime-rate variables were the strongest predictors for monthly forecasting.
"""
)

# Monthly trend and predictions
st.subheader("3. Monthly Crime Pattern and Prediction Error")

monthly_filter = rf_predictions.copy()
if selected_borough != "All boroughs":
    monthly_filter = monthly_filter[monthly_filter["LAD23NM"] == selected_borough]

monthly_perf = (
    monthly_filter.groupby("month")
    .agg(
        observed_mean=("crime_rate_per_1000", "mean"),
        predicted_mean=("rf_pred", "mean"),
    )
    .reset_index()
)
monthly_perf["abs_error"] = (monthly_perf["observed_mean"] - monthly_perf["predicted_mean"]).abs()

fig_monthly = px.line(
    monthly_perf,
    x="month",
    y=["observed_mean", "predicted_mean"],
    markers=True,
    title=f"Observed vs Predicted Mean Crime Rate in 2024 - {selected_borough}",
)
fig_monthly.update_layout(xaxis_title="Month", yaxis_title="Crime rate per 1,000 residents")
st.plotly_chart(fig_monthly, use_container_width=True)

# Importance
st.subheader("4. Explainability: Which Features Drove the Model?")

imp_left, imp_right = st.columns(2)
with imp_left:
    fig_imp = px.bar(
        rf_importance.sort_values("rf_importance", ascending=True).tail(12),
        x="rf_importance",
        y="feature",
        orientation="h",
        title="Random Forest Built-in Feature Importance",
    )
    st.plotly_chart(fig_imp, use_container_width=True)
with imp_right:
    fig_perm = px.bar(
        perm_importance.sort_values("perm_importance_mean", ascending=True).tail(12),
        x="perm_importance_mean",
        y="feature",
        orientation="h",
        title="Permutation Importance",
    )
    st.plotly_chart(fig_perm, use_container_width=True)

st.markdown(
    """
Both explanation methods show that recent and medium-term crime history was the dominant predictive signal. PTAL and deprivation contributed smaller amounts of additional information.
"""
)

# Maps
st.subheader("5. December 2024 Spatial Outputs")

map_choice = st.radio(
    "Choose map",
    ["Observed crime rate", "Predicted crime rate", "Top 10% predicted hotspots"],
    horizontal=True,
)

if map_choice == "Observed crime rate":
    st.image(str(ASSET_DIR / "map_observed_crime_rate.png"), caption="Observed crime rate per 1,000 residents - December 2024")
elif map_choice == "Predicted crime rate":
    st.image(str(ASSET_DIR / "map_predicted_crime_rate.png"), caption="Random Forest predicted crime rate per 1,000 residents - December 2024")
else:
    st.image(str(ASSET_DIR / "map_predicted_hotspots_top10pct.png"), caption="Top 10% predicted hotspots - December 2024")

summary_dict = dict(zip(map_summary["item"], map_summary["value"]))
st.caption(
    f"Target month: {summary_dict.get('target_month', '2024-12')} | Number of LSOAs: {summary_dict.get('num_lsoas', '4807')} | Number of predicted hotspots: {summary_dict.get('num_hotspots', '481')}"
)

# Hotspot table
st.subheader("6. Predicted Hotspot Examples")

month_dt = pd.to_datetime(selected_month + "-01")
filtered = rf_predictions[rf_predictions["month"] == month_dt].copy()
if selected_borough != "All boroughs":
    filtered = filtered[filtered["LAD23NM"] == selected_borough]
filtered["abs_error"] = (filtered["crime_rate_per_1000"] - filtered["rf_pred"]).abs()

st.dataframe(
    filtered.sort_values("rf_pred", ascending=False)[
        ["LSOA21CD", "LSOA21NM", "LAD23NM", "month", "crime_rate_per_1000", "rf_pred", "abs_error"]
    ].head(25),
    use_container_width=True,
    hide_index=True,
)

# Ethics
st.subheader("7. Limitations and Ethics")

st.markdown(
    """
- The model predicts **recorded crime risk**, not true crime.
- Recorded crime can be affected by reporting behaviour and police recording practices.
- Resident population is an imperfect denominator for central London and transport-heavy areas.
- The dashboard should be used for analytical understanding, not automated policing decisions.
"""
)

st.subheader("Skills Demonstrated")
st.markdown(
    """
**Python · Pandas · Machine Learning · Random Forest · XGBoost · LightGBM · Time-aware validation · Geospatial analysis · Streamlit · Dashboard development · Explainable ML**
"""
)
