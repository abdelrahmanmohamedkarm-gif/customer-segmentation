# Customer Segmentation (RFM)

Segment online-retail customers by purchasing behaviour using RFM analysis and K-Means, then serve the segments through an interactive Streamlit app.

## Demo

Live app: https://customer-segmentation-fbmgwivcukryczvsqwxhch.streamlit.app

## Project overview

- **Data:** Online Retail dataset (UCI). After cleaning: 391,284 invoice lines and 4,333 customers.
- **Cleaning:** removed duplicates, rows without Customer ID, cancelled invoices, non-positive prices, two fully cancelled orders, and non-product service codes (POST, M, DOT, BANK CHARGES).
- **Features:** Recency, Frequency, Monetary (RFM) per customer, then log transform and standard scaling.
- **Segmentation:** K-Means with K = 4 (silhouette: 0.338 train, 0.335 test).
- **Classifier:** a Random Forest trained to reproduce the K-Means segments (test accuracy 0.976). The log transform and scaler are inside the saved pipeline, so the app takes raw RFM values.

## Segments

| Segment | Meaning | Suggested action |
|---|---|---|
| VIP / Champions | Recent, frequent, highest spend | Loyalty program, early access |
| Regular (Cooling) | Steady buyers, a bit inactive lately | Re-engagement offers |
| New / Recent | Bought recently, low frequency and spend | Welcome and second-purchase offer |
| Lost / Dormant | Long inactive, one purchase, low spend | Win-back campaign |

## Run locally

    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt
    streamlit run app.py

The saved model was trained with scikit-learn 1.6.1, which is pinned in `requirements.txt`. Python 3.13 is recommended.

## Dataset

Online Retail, UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/352/online+retail (also available on Kaggle). The raw file is not included in this repository.

## Repository structure

    app.py                 Streamlit app
    model/predict.py       Loads the model and exposes inference()
    model/preprocess.py    Input validation and preparation
    artifacts/             Trained model, metadata, customer table
    notebook/              Full experiment notebook
    requirements.txt
    CONTRIBUTIONS.md