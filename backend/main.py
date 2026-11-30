from fastapi import FastAPI
import importlib

# Load the compiled router; Python will fallback to the .pyc in __pycache__
router = importlib.import_module("backend.api.routes")

app = FastAPI(
    title="Cardiology Coronary Artery Image Processing API",
    version="1.0.0",
    description="FastAPI backend for the coronary artery image‑processing pipeline."
)

# Include the router (its routes are defined under /api/v1 in the compiled module)
app.include_router(router.router, prefix="/api/v1")
