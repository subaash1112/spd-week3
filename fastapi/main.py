"""
FastAPI starter for the Week 3 lab.

Follow Lab3_FastAPI_Tutorial.md. This file is intentionally minimal —
build it up step by step as the tutorial directs.

Run with:
    uvicorn main:app --reload --port 8000
Then open http://localhost:8000/docs
"""
from fastapi import FastAPI

app = FastAPI(
    title="ML Model API",
    description="Student starter API for the Week 3 FastAPI lab",
    version="0.1.0",
)


@app.get("/health")
def health():
    return {"status": "healthy"}


# TODO (see tutorial):
#   1. Define Pydantic request/response models
#   2. Load your trained model at startup
#   3. Implement POST /predict with input validation and error handling
