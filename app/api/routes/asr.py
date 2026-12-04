from __future__ import annotations

import asyncio
import logging

from fastapi import APIRouter, WebSocket

from app.config import Settings
from app.services.asr_service import ASRService
from app.services.session import ASRSession

logger = logging.getLogger(__name__)


def create_asr_router(
    rnnt_service: ASRService,
    ctc_service: ASRService,
    config: Settings,
) -> APIRouter:
    router = APIRouter()
    client_lock = asyncio.Lock()
    active_clients = 0

    async def serve(
        websocket: WebSocket,
        service: ASRService,
        cumulative: bool,
        primary_head: str,
    ):
        nonlocal active_clients
        await websocket.accept()
        async with client_lock:
            if active_clients >= config.max_clients:
                await websocket.send_json({
                    "type": "error",
                    "message": "Server is busy. Maximum clients reached.",
                })
                await websocket.close(code=1013)
                return
            active_clients += 1
            rnnt_service.active_clients = active_clients
            ctc_service.active_clients = active_clients
        try:
            await ASRSession(
                websocket,
                service,
                config,
                cumulative,
                primary_head,
            ).run()
        except Exception as exc:
            logger.exception("ASR websocket session failed")
            try:
                await websocket.send_json({"type": "error", "message": str(exc)})
            except Exception:
                pass
        finally:
            async with client_lock:
                active_clients = max(0, active_clients - 1)
                rnnt_service.active_clients = active_clients
                ctc_service.active_clients = active_clients

    # Existing endpoints keep their original RNN-T raw behavior.
    @router.websocket("/ws/asr")
    async def websocket_legacy(websocket: WebSocket):
        await serve(websocket, rnnt_service, cumulative=False, primary_head="raw")

    @router.websocket("/ws/asr/interim")
    async def websocket_interim(websocket: WebSocket):
        await serve(websocket, rnnt_service, cumulative=True, primary_head="raw")

    # Dedicated CTC model endpoint; its formatted e2e head is the main text.
    @router.websocket("/ws/asr/ctc")
    async def websocket_ctc(websocket: WebSocket):
        await serve(websocket, ctc_service, cumulative=True, primary_head="e2e")

    return router
