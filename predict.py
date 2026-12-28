"""Predict the viral probability of one video before upload. Usage: python predict.py"""
from pathlib import Path

import joblib
import pandas as pd

# The final model and its threshold, saved in 10-model-comparison.ipynb
bundle = joblib.load(Path(__file__).parent / "models" / "model.joblib")


def predict_one(video: dict) -> dict:
    # The model uses only two columns: subscriber_count and thumbnail_face
    row = pd.DataFrame([video])[bundle["features"]]
    probability = float(bundle["model"].predict_proba(row)[0, 1])
    return {"probability": round(probability, 3), "viral": probability >= bundle["threshold"]}


if __name__ == "__main__":
    video = {"category": "music", "duration_sec": 240, "title_length": 50, "thumbnail_face": 1,
             "upload_hour": 18, "upload_day": "fri", "tags_count": 15,
             "description_length": 400, "subscriber_count": 1_500_000}
    print("Channel with 1,500,000 subscribers:", predict_one(video))
    print("Channel with 50,000 subscribers:   ", predict_one(video | {"subscriber_count": 50_000}))
