from __future__ import annotations

import json
import logging
from typing import Callable, Awaitable

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

logger = logging.getLogger("gigaam-server.interim")


def create_interim_router(
    *,
    create_stream: Callable,
    run_partial: Callable[[object, bytes], Awaitable[tuple[str, str]]],
    run_flush: Callable[[object], Awaitable[tuple[str, str]]],
    acquire_client: Callable[[], Awaitable[bool]],
    release_client: Callable[[], Awaitable[None]],
    packet_bytes: int,
    packet_ms: int,
    sample_rate: int,
    audio_format: str,
    vad_speech_rms: int,
    vad_silence_rms: int,
    vad_silence_ms: int,
    vad_min_speech_ms: int,
    calculate_rms: Callable[[bytes], float],
    packet_duration_ms: Callable[[bytes], float],
) -> APIRouter:
    router = APIRouter()

    @router.websocket("/ws/asr/interim")
    async def websocket_asr_interim(websocket: WebSocket):
        await websocket.accept()

        if not await acquire_client():
            await websocket.send_json({
                "type": "error",
                "message": "Server is busy. Maximum clients reached.",
            })
            await websocket.close(code=1013)
            return

        stream = None
        try:
            stream = create_stream()
            await websocket.send_json({
                "type": "ready",
                "sample_rate": sample_rate,
                "format": audio_format,
                "packet_ms": packet_ms,
                "future_context_ms": packet_ms,
                "vad": {"enabled": True, "silence_ms": vad_silence_ms},
                "protocol": "cumulative-interim-v1",
            })

            audio_buffer = bytearray()
            raw_text = ""
            e2e_text = ""
            speech_started = False
            speech_duration_ms = 0.0
            silence_duration_ms = 0.0
            sequence = 0

            async def send_partial(raw_delta: str, e2e_delta: str):
                nonlocal raw_text, e2e_text, sequence
                raw_text += raw_delta
                e2e_text += e2e_delta
                if not raw_delta and not e2e_delta:
                    return
                sequence += 1
                await websocket.send_json({
                    "type": "partial",
                    "sequence": sequence,
                    "text": e2e_text.strip(),
                    "e2e": e2e_text.strip(),
                    "raw": raw_text.strip(),
                    "delta": e2e_delta,
                    "delta_raw": raw_delta,
                })

            async def finish(reason: str):
                nonlocal stream, raw_text, e2e_text
                nonlocal speech_started, speech_duration_ms, silence_duration_ms
                raw_tail, e2e_tail = await run_flush(stream)
                raw_text += raw_tail
                e2e_text += e2e_tail
                await websocket.send_json({
                    "type": "final",
                    "text": e2e_text.strip(),
                    "e2e": e2e_text.strip(),
                    "raw": raw_text.strip(),
                    "delta": e2e_tail,
                    "delta_raw": raw_tail,
                    "reason": reason,
                })
                logger.info("Interim route final (%s): %s", reason, e2e_text.strip())
                audio_buffer.clear()
                raw_text = ""
                e2e_text = ""
                speech_started = False
                speech_duration_ms = 0.0
                silence_duration_ms = 0.0
                stream = create_stream()

            while True:
                message = await websocket.receive()
                if message["type"] == "websocket.disconnect":
                    break

                audio_bytes = message.get("bytes")
                if audio_bytes is not None:
                    if len(audio_bytes) % 2:
                        await websocket.send_json({
                            "type": "error",
                            "message": "Received PCM16 data with an odd byte count.",
                        })
                        continue

                    audio_buffer.extend(audio_bytes)
                    while len(audio_buffer) >= packet_bytes:
                        packet = bytes(audio_buffer[:packet_bytes])
                        del audio_buffer[:packet_bytes]
                        duration = packet_duration_ms(packet)
                        rms = calculate_rms(packet)

                        if not speech_started:
                            if rms < vad_speech_rms:
                                continue
                            speech_started = True
                            speech_duration_ms = 0.0
                            silence_duration_ms = 0.0

                        if rms >= vad_silence_rms:
                            speech_duration_ms += duration
                            silence_duration_ms = 0.0
                        else:
                            silence_duration_ms += duration

                        raw_delta, e2e_delta = await run_partial(stream, packet)
                        await send_partial(raw_delta, e2e_delta)

                        if (
                            speech_started
                            and speech_duration_ms >= vad_min_speech_ms
                            and silence_duration_ms > vad_silence_ms
                        ):
                            await finish("silence")
                    continue

                text_message = message.get("text")
                if text_message is None:
                    continue

                command = text_message.strip().lower()
                if command.startswith("{"):
                    try:
                        command = str(json.loads(command).get("type", "")).lower()
                    except json.JSONDecodeError:
                        pass

                if command in ("flush", "finish", "final"):
                    if audio_buffer:
                        remaining = bytes(audio_buffer)
                        if len(remaining) < packet_bytes:
                            remaining += b"\x00" * (packet_bytes - len(remaining))
                        audio_buffer.clear()
                        raw_delta, e2e_delta = await run_partial(stream, remaining)
                        await send_partial(raw_delta, e2e_delta)
                    await finish("manual")

        except WebSocketDisconnect:
            logger.info("Interim WebSocket client disconnected.")
        except Exception as exc:
            logger.exception("Error in interim ASR route")
            try:
                await websocket.send_json({"type": "error", "message": str(exc)})
            except Exception:
                pass
        finally:
            stream = None
            await release_client()

    return router
