
"""FastAPI application for AgroDisease AI."""

from fastapi import FastAPI

from backend.app.routes.prediction import router as prediction_router

app = FastAPI(
    title="AgroDisease AI API",
    version="0.1.0"
)

app.include_router(prediction_router)


@app.get("/api/health")
def health() -> dict[str, str]:
    """Report that the API process is ready."""
    return {"status": "ok"}
