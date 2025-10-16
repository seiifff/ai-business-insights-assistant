import os, io, json
import pandas as pd
import numpy as np
import plotly.express as px
import streamlit as st

from data_prep import prepare_timeseries, infer_or_default
from models import fit_prophet, fit_linear_forecast, segment_kmeans
from utils import kpi_summary
from nlp_layer import simple_query_router, llm_answer, run_query

st.set_page_config(page_title="AI Business Insights Assistant", layout="wide")
st.title("📊 AI-Driven Business Insights Assistant")
st.caption("Analyze. Predict. Ask questions in natural language.")

st.sidebar.header("Data Settings")
data_file = st.sidebar.file_uploader("Upload CSV", type=["csv"])
df = None
if data_file is not None:
    df = pd.read_csv(data_file)
elif os.path.exists("train.csv"):
    df = pd.read_csv("train.csv")
else:
    st.info("Upload a CSV to get started (e.g., train.csv in project root)." )
    st.stop()

_defaults = {}
for candidate in ("columns.json", os.path.join("config","columns.json")):
    if os.path.exists(candidate):
        try:
            _defaults = json.load(open(candidate, "r"))
            break
        except Exception:
            pass

date_col, target_col, product_col, region_col = infer_or_default(df)

date_col = st.sidebar.selectbox(
    "Date column",
    options=df.columns,
    index=(list(df.columns).index(_defaults.get("date_col")) if _defaults.get("date_col") in list(df.columns) else list(df.columns).index(date_col))
)
numeric_cols = list(df.select_dtypes(include=[np.number]).columns)
if not numeric_cols:
    st.error("No numeric columns found. Please upload a dataset with at least one numeric column for the target.")
    st.stop()
target_col = st.sidebar.selectbox(
    "Target column (numeric)",
    options=numeric_cols,
    index=(numeric_cols.index(_defaults.get("target_col")) if _defaults.get("target_col") in numeric_cols else 0)
)
product_col = st.sidebar.selectbox(
    "Product column (optional)",
    options=[None]+list(df.columns),
    index=([None]+list(df.columns)).index(_defaults.get("product_col")) if _defaults.get("product_col") in [None]+list(df.columns) else 0
)
region_col = st.sidebar.selectbox(
    "Region column (optional)",
    options=[None]+list(df.columns),
    index=([None]+list(df.columns)).index(_defaults.get("region_col")) if _defaults.get("region_col") in [None]+list(df.columns) else 0
)

st.sidebar.divider()
horizon = st.sidebar.number_input("Forecast Horizon (periods)", min_value=7, max_value=365, value=60, step=1)

st.subheader("Overview & KPIs")
try:
    kpis = kpi_summary(df, target_col, date_col)
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total", f"{kpis['total'].iloc[0]:,.2f}")
    k2.metric("Average", f"{kpis['avg'].iloc[0]:,.2f}")
    k3.metric("Min", f"{kpis['min'].iloc[0]:,.2f}")
    k4.metric("Max", f"{kpis['max'].iloc[0]:,.2f}")
    k5.metric("Months", int(kpis['months'].iloc[0]))
except Exception:
    st.info("Set correct date/target columns to see KPIs.")

st.subheader("Trends")
ts = prepare_timeseries(df, date_col, target_col)
if ts.empty:
    st.warning("No time-series rows after cleaning. Check your date/target selections.")
else:
    st.plotly_chart(px.line(ts, x=date_col, y=target_col, title="Time Series"), use_container_width=True)

st.subheader("Forecast")
use_prophet = st.toggle("Use Prophet (recommended)", value=True)
try:
    if not ts.empty:
        if use_prophet:
            _, fc = fit_prophet(ts, date_col, target_col, horizon=horizon)
            st.plotly_chart(px.line(fc, x="ds", y="yhat", title="Forecast (Prophet)"), use_container_width=True)
            st.dataframe(fc[["ds","yhat","yhat_lower","yhat_upper"]].tail(horizon))
        else:
            _, out = fit_linear_forecast(ts, date_col, target_col, horizon=horizon)
            st.plotly_chart(px.line(out, x=date_col, y="yhat", title="Forecast (Linear)"), use_container_width=True)
            st.dataframe(out.tail(10))
    else:
        st.info("Not enough time-series data to forecast.")
except Exception as e:
    st.warning(f"Forecasting failed: {e}")

st.subheader("Customer Segmentation (K-Means)")
num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
if len(num_cols) >= 2:
    try:
        _, labels = segment_kmeans(df[num_cols], k=4)
        st.write("Cluster counts:", pd.Series(labels).value_counts().to_dict())
    except Exception:
        st.info("Segmentation needs at least 2 numeric columns.")
else:
    st.info("Provide at least two numeric columns for segmentation.")

st.divider()
st.subheader("💬 Ask your data")
user_q = st.text_input("Type a question (e.g., 'Show sales by region for last year')")
if user_q:
    intent = simple_query_router(user_q)
    result = run_query(intent, df, date_col, target_col, product_col if product_col!='None' else None, region_col if region_col!='None' else None)
    if isinstance(result, pd.DataFrame):
        st.dataframe(result.head(50))
        if intent == "SALES_BY_YEAR" and "_year" in result.columns:
            st.plotly_chart(px.bar(result, x="_year", y=target_col, title="Yearly"), use_container_width=True)
        if intent == "TOP_PRODUCTS" and product_col and product_col != 'None':
            st.plotly_chart(px.bar(result, x=product_col, y=target_col, title="Top Products"), use_container_width=True)
        if intent == "SALES_BY_REGION" and region_col and region_col != 'None':
            st.plotly_chart(px.bar(result, x=region_col, y=target_col, title="Sales by Region"), use_container_width=True)
    preview = result.head(10).to_markdown(index=False) if isinstance(result, pd.DataFrame) else "(see forecast/classification panels)"
    st.success(llm_answer(user_q, context=preview))

st.subheader("Downloads & Exports")
csv_buf = io.BytesIO()
df.to_csv(csv_buf, index=False)
st.download_button("Download Cleaned CSV", csv_buf.getvalue(), file_name="cleaned.csv", mime="text/csv")
st.caption("Use powerbi_export.py to export curated fact/dim tables for Power BI.")
