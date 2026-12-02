from __future__ import annotations

from fastapi import APIRouter

from app.config import Settings
from app.services.asr_service import ASRService


def create_health_router(service: ASRService, config: Settings,
                         get_active_clients):
    router = APIRouter()

    @router.get("/")
    async def root():
        return {
            "status": "running" if service.model is not None else "starting",
            "model": config.model_name,
            "revision": config.model_revision,
            "device": config.device,
            "websocket": "/ws/asr",
            "interim_websocket": "/ws/asr/interim",
            "sample_rate": config.sample_rate,
            "format": config.audio_format,
            "packet_ms": config.future_context_ms,
            "vad_enabled": True,
            "vad_silence_ms": config.vad_silence_ms,
            "active_clients": service.active_clients,
            "max_clients": config.max_clients,
            "shared_model": True,
        }

    @router.get("/health")
    async def health():
        return {"status": "ok" if service.model is not None else "loading"}

    return router
