from __future__ import annotations

from fastapi import APIRouter

from app.config import Settings
from app.services.asr_service import ASRService


def create_health_router(
    rnnt_service: ASRService,
    ctc_service: ASRService,
    config: Settings,
):
    router = APIRouter()

    @router.get("/")
    async def root():
        rnnt_loaded = rnnt_service.model is not None
        ctc_loaded = ctc_service.model is not None
        return {
            "status": "running" if rnnt_loaded and ctc_loaded else "starting",
            "model": config.model_name,
            "models": {
                "raw": {"revision": "rnnt", "loaded": rnnt_loaded},
                "ctc": {"revision": "ctc", "loaded": ctc_loaded},
            },
            "device": config.device,
            "websocket": "/ws/asr",
            "interim_websocket": "/ws/asr/interim",
            "ctc_websocket": "/ws/asr/ctc",
            "sample_rate": config.sample_rate,
            "format": config.audio_format,
            "packet_ms": config.future_context_ms,
            "vad_enabled": True,
            "vad_silence_ms": config.vad_silence_ms,
            "active_clients": rnnt_service.active_clients,
            "max_clients": config.max_clients,
            "shared_model": False,
        }

    @router.get("/health")
    async def health():
        ready = (
            rnnt_service.model is not None
            and ctc_service.model is not None
        )
        return {
            "status": "ok" if ready else "loading",
            "models": {
                "raw": rnnt_service.model is not None,
                "ctc": ctc_service.model is not None,
            },
        }

    return router
