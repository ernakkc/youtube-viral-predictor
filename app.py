"""A small web page and API for the final model.

Setup: pip install fastapi uvicorn
Usage: uvicorn app:app --reload, then open http://127.0.0.1:8000
"""
from pathlib import Path
from typing import Literal

from fastapi import FastAPI
from fastapi.responses import FileResponse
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
    subscriber_count: int = Field(ge=0, le=1_000_000_000)


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(Path(__file__).parent / "index.html")


@app.post("/predict")
def predict(video: Video):
    return predict_one(video.model_dump())
