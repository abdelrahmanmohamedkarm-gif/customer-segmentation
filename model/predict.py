from pathlib import Path
import json
import joblib
import pandas as pd
from model.preprocess import build_input

BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS = BASE_DIR / "artifacts"

model = joblib.load(ARTIFACTS / "cluster_classifier.joblib")

with open(ARTIFACTS / "model_metadata.json", encoding="utf-8") as f:
    metadata = json.load(f)

segment_names = {int(k): v for k, v in metadata["segment_names"].items()}


def inference(recency, frequency, monetary):
    data = build_input(recency, frequency, monetary)

    cluster = int(model.predict(data)[0])
    confidence = float(model.predict_proba(data).max())

    return {
        "cluster": cluster,
        "segment": segment_names[cluster],
        "confidence": round(confidence, 3),
    }