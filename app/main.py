from __future__ import annotations

import asyncio
import gc
import logging
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI

from app.api.routes.asr import create_asr_router
from app.api.routes.health import create_health_router
from app.config import settings
from app.services.asr_service import ASRService

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

# Serialize inference across both model variants to avoid competing
# CPU/GPU workloads when both endpoints are used at the same time.
inference_lock = asyncio.Lock()
rnnt_service = ASRService(settings, model_revision="rnnt", inference_lock=inference_lock)
ctc_service = ASRService(settings, model_revision="ctc", inference_lock=inference_lock)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load sequentially to avoid a peak in memory usage during model startup.
    await asyncio.to_thread(rnnt_service.load_model)
    await asyncio.to_thread(ctc_service.load_model)
    try:
        yield
    finally:
        rnnt_service.model = None
        ctc_service.model = None
        gc.collect()
        if settings.device == "cuda":
            torch.cuda.empty_cache()


app = FastAPI(
    title="GigaAM v4 Streaming ASR",
    lifespan=lifespan,
)
app.include_router(create_asr_router(rnnt_service, ctc_service, settings))
app.include_router(create_health_router(rnnt_service, ctc_service, settings))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=settings.host, port=settings.port, log_level="info")
