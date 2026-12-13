import pandas as pd

FEATURES = ["Recency", "Frequency", "Monetary"]


def build_input(recency, frequency, monetary):
    """Validate raw RFM values and return a one-row DataFrame for the model."""
    if recency < 0 or frequency < 1 or monetary < 0:
        raise ValueError("Recency and Monetary must be >= 0, and Frequency must be >= 1.")

    return pd.DataFrame({
        "Recency": [recency],
        "Frequency": [frequency],
        "Monetary": [monetary],
    })