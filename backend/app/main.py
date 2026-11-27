#FastAPI application entrypoint

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import analyze, compare, export, reports
from app.core.config import settings
from app.perception.detector import load_fish_detector
from app.perception.loader import ModelNotTrainedError, load_model_bundle
from app.pipeline import preload_betta_classifier

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        preload_betta_classifier()
    except Exception as exc:  # noqa: BLE001 - allow startup if CLIP is offline/uncached
        logger.warning("Could not preload Betta CLIP gate at startup: %s", exc)
    load_model_bundle()
    if settings.detector_enabled:
        load_fish_detector()
    yield


app = FastAPI(title=settings.app_name, lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.exception_handler(ModelNotTrainedError)
async def model_not_trained_handler(_: Request, exc: ModelNotTrainedError) -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": str(exc)})


app.include_router(analyze.router)
app.include_router(compare.router)
app.include_router(reports.router)
app.include_router(export.router)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}
