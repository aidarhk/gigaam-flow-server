from __future__ import annotations

import asyncio
import gc
import logging
from contextlib import asynccontextmanager

import torch
from dotenv import load_dotenv
from fastapi import FastAPI

from app.api.routes.asr import create_asr_router
from app.api.routes.health import create_health_router
from app.config import settings
from app.services.asr_service import ASRService

load_dotenv()
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)

asr_service = ASRService(settings)
active_clients_value = 0


def active_clients():
    return active_clients_value


@asynccontextmanager
async def lifespan(app: FastAPI):
    await asyncio.to_thread(asr_service.load_model)
    try:
        yield
    finally:
        asr_service.model = None
        gc.collect()
        if settings.device == "cuda":
            torch.cuda.empty_cache()


app = FastAPI(title="GigaAM v4 Streaming ASR", lifespan=lifespan)
app.include_router(create_asr_router(asr_service, settings))
app.include_router(create_health_router(asr_service, settings, active_clients))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=settings.host, port=settings.port, log_level="info")
