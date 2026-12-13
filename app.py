from pathlib import Path

import pandas as pd
import streamlit as st

from model.predict import inference, metadata

st.set_page_config(page_title="Customer Segmentation", page_icon="🛍️", layout="wide")

RECOMMENDATIONS = {
    "VIP / Champions": "Reward them: loyalty program, early access to new products, premium service.",
    "Lost / Dormant": "Win them back: strong discount campaign; stop heavy spending if they do not respond.",
    "New / Recent": "Convert them: welcome message and an offer for the second purchase.",
    "Regular (Cooling)": "Re-engage them: reminders and tailored offers before they become dormant.",
}


@st.cache_data
def load_customers():
    path = Path(__file__).parent / "artifacts" / "rfm_customers.csv"
    return pd.read_csv(path)


st.title("🛍️ Customer Segmentation (RFM)")
st.caption("Online Retail dataset · K-Means segments · Random Forest classifier")

tab_predict, tab_overview, tab_about = st.tabs(["Predict a customer", "Segments overview", "About the model"])

# ---------- Tab 1: prediction ----------
with tab_predict:
    st.subheader("Enter customer behaviour")
    col1, col2, col3 = st.columns(3)
    recency = col1.number_input("Recency (days since last purchase)", min_value=0, value=30, step=1)
    frequency = col2.number_input("Frequency (number of invoices)", min_value=1, value=3, step=1)
    monetary = col3.number_input("Monetary (total spent)", min_value=0.0, value=500.0, step=50.0)

    if st.button("Predict segment", type="primary"):
        result = inference(recency, frequency, monetary)
        st.success(f"Segment: **{result['segment']}**")
        st.metric("Confidence", f"{result['confidence']:.1%}")
        st.info(RECOMMENDATIONS[result["segment"]])

# ---------- Tab 2: overview ----------
with tab_overview:
    customers = load_customers()
    summary = customers.groupby("Segment").agg(
        Customers=("Customer ID", "count"),
        Avg_Recency=("Recency", "mean"),
        Avg_Frequency=("Frequency", "mean"),
        Avg_Monetary=("Monetary", "mean"),
        Revenue=("Monetary", "sum"),
    )
    summary["Customers %"] = summary["Customers"] / summary["Customers"].sum() * 100
    summary["Revenue %"] = summary["Revenue"] / summary["Revenue"].sum() * 100

    st.subheader("Segment profiles")
    st.dataframe(summary.round(1))

    left, right = st.columns(2)
    left.write("Customers per segment")
    left.bar_chart(summary["Customers"])
    right.write("Revenue share per segment (%)")
    right.bar_chart(summary["Revenue %"])

# ---------- Tab 3: about ----------
with tab_about:
    st.subheader("Training summary")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Customers", metadata["customers"])
    c2.metric("Segments (K)", metadata["k"])
    c3.metric("Silhouette (test)", metadata["silhouette_test"])
    c4.metric("Classifier accuracy (test)", metadata["test_accuracy"])
    st.json(metadata)