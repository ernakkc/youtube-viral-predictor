"""A small API for the final model.

Setup: pip install fastapi uvicorn
Usage: uvicorn app:app --reload, then open http://127.0.0.1:8000/docs
"""
from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field

from predict import predict_one

app = FastAPI(title="YouTube Viral Predictor")


class Video(BaseModel):
    """What we know about a video before upload. The model uses only subscriber_count and thumbnail_face."""

    category: str
    duration_sec: int = Field(gt=0)
    title_length: int = Field(ge=0)
    thumbnail_face: Literal[0, 1]
    upload_hour: int = Field(ge=0, le=23)
    upload_day: Literal["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
    tags_count: int = Field(ge=0)
    description_length: int = Field(ge=0)
    subscriber_count: int = Field(ge=0)


@app.post("/predict")
def predict(video: Video):
    return predict_one(video.model_dump())
