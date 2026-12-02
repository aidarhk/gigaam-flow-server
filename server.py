
from __future__ import annotations
import os

import asyncio
import gc
import json
import logging
from contextlib import asynccontextmanager

from dotenv import load_dotenv
import numpy as np
import torch

from transformers import AutoModel
from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from interim_router import create_interim_router




load_dotenv(r".env")

port = int(os.getenv("PORT", 8000))
# ============================================================
# SETTINGS
# ============================================================

HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", 8000))

MODEL_NAME = os.getenv("MODEL_NAME", "ai-sage/GigaAM-v4")
MODEL_REVISION = os.getenv("MODEL_REVISION", "rnnt")

SAMPLE_RATE = int(os.getenv("SAMPLE_RATE", 16000))
AUDIO_FORMAT = os.getenv("AUDIO_FORMAT", "pcm_s16le")

FUTURE_CONTEXT_MS = int(os.getenv("FUTURE_CONTEXT_MS", 320))

VAD_SPEECH_RMS = int(os.getenv("VAD_SPEECH_RMS", 600))
VAD_SILENCE_RMS = int(os.getenv("VAD_SILENCE_RMS", 400))
VAD_SILENCE_MS = int(os.getenv("VAD_SILENCE_MS", 2000))
VAD_MIN_SPEECH_MS = int(os.getenv("VAD_MIN_SPEECH_MS", 250))

DEVICE = os.getenv("DEVICE", "cpu")
MAX_CLIENTS = int(os.getenv("MAX_CLIENTS", 100))

PACKET_SAMPLES = SAMPLE_RATE * FUTURE_CONTEXT_MS // 1000
PACKET_BYTES = PACKET_SAMPLES * 2


# ============================================================
# LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)

logger = logging.getLogger("gigaam-server")


# ============================================================
# SHARED MODEL
# ============================================================

MODEL = None

INFERENCE_LOCK = asyncio.Lock()
CLIENTS_LOCK = asyncio.Lock()

ACTIVE_CLIENTS = 0


def load_model():
    logger.info(
        "Loading shared model: %s, revision=%s, device=%s",
        MODEL_NAME,
        MODEL_REVISION,
        DEVICE,
    )

    model = AutoModel.from_pretrained(
        MODEL_NAME,
        revision=MODEL_REVISION,
        trust_remote_code=True,
        streaming=True,
        future_context_ms=FUTURE_CONTEXT_MS,
        device=DEVICE,
        fp16_encoder=False,
    ).eval()

    logger.info("Shared GigaAM model loaded")
    return model


@asynccontextmanager
async def lifespan(app: FastAPI):
    global MODEL

    MODEL = await asyncio.to_thread(load_model)

    yield

    MODEL = None

    gc.collect()

    if DEVICE == "cuda":
        torch.cuda.empty_cache()


app = FastAPI(lifespan=lifespan)


# ============================================================
# STREAM HELPERS
# ============================================================

def create_stream():
    if MODEL is None:
        raise RuntimeError("GigaAM model is not loaded")

    return MODEL.create_stream(
        future_context_ms=FUTURE_CONTEXT_MS
    )


# ============================================================
# AUDIO CONVERSION
# PCM16 little-endian -> float32 tensor
# ============================================================

def pcm16_to_numpy(audio_bytes: bytes) -> np.ndarray:
    if len(audio_bytes) % 2 != 0:
        raise ValueError(
            "PCM16 audio must contain an even number of bytes."
        )

    audio = np.frombuffer(
        audio_bytes,
        dtype="<i2",
    )

    return audio.astype(np.float32) / 32768.0


def pcm16_to_tensor(audio_bytes: bytes) -> torch.Tensor:
    audio = pcm16_to_numpy(audio_bytes)

    return torch.from_numpy(audio.copy())


# ============================================================
# VAD
# ============================================================

def calculate_rms(audio_bytes: bytes) -> float:
    if not audio_bytes:
        return 0.0

    audio = np.frombuffer(
        audio_bytes,
        dtype="<i2",
    ).astype(np.float32)

    if audio.size == 0:
        return 0.0

    return float(np.sqrt(np.mean(audio * audio)))


def packet_duration_ms(audio_bytes: bytes) -> float:
    samples = len(audio_bytes) // 2

    return samples * 1000.0 / SAMPLE_RATE


# ============================================================
# RESULT HELPERS
# ============================================================

def get_texts(result) -> tuple[str, str]:
    if isinstance(result, dict):
        raw_result = result.get("raw")
        e2e_result = result.get("e2e")

        raw_text = (
            getattr(raw_result, "text", "")
            if raw_result is not None
            else ""
        )

        e2e_text = (
            getattr(e2e_result, "text", "")
            if e2e_result is not None
            else ""
        )

        return raw_text, e2e_text

    return "", getattr(result, "text", "") or ""


# ============================================================
# SHARED INFERENCE
# ============================================================

async def run_partial(stream, packet: bytes):
    waveform = pcm16_to_tensor(packet)

    async with INFERENCE_LOCK:
        result = await asyncio.to_thread(
            stream.transcribe_partial,
            waveform,
        )

    return get_texts(result)


async def run_flush(stream):
    async with INFERENCE_LOCK:
        result = await asyncio.to_thread(
            stream.flush,
        )

    return get_texts(result)


# ============================================================
# CLIENT LIMIT
# ============================================================

async def acquire_client() -> bool:
    global ACTIVE_CLIENTS

    async with CLIENTS_LOCK:
        if ACTIVE_CLIENTS >= MAX_CLIENTS:
            return False

        ACTIVE_CLIENTS += 1

        logger.info(
            "Active clients: %d/%d",
            ACTIVE_CLIENTS,
            MAX_CLIENTS,
        )

        return True


async def release_client():
    global ACTIVE_CLIENTS

    async with CLIENTS_LOCK:
        ACTIVE_CLIENTS = max(0, ACTIVE_CLIENTS - 1)

        logger.info(
            "Active clients: %d/%d",
            ACTIVE_CLIENTS,
            MAX_CLIENTS,
        )


app.include_router(create_interim_router(
    create_stream=create_stream,
    run_partial=run_partial,
    run_flush=run_flush,
    acquire_client=acquire_client,
    release_client=release_client,
    packet_bytes=PACKET_BYTES,
    packet_ms=FUTURE_CONTEXT_MS,
    sample_rate=SAMPLE_RATE,
    audio_format=AUDIO_FORMAT,
    vad_speech_rms=VAD_SPEECH_RMS,
    vad_silence_rms=VAD_SILENCE_RMS,
    vad_silence_ms=VAD_SILENCE_MS,
    vad_min_speech_ms=VAD_MIN_SPEECH_MS,
    calculate_rms=calculate_rms,
    packet_duration_ms=packet_duration_ms,
))


# ============================================================
# WEBSOCKET ASR
# ============================================================

@app.websocket("/ws/asr")
async def websocket_asr(websocket: WebSocket):
    await websocket.accept()

    acquired = await acquire_client()

    if not acquired:
        await websocket.send_json({
            "type": "error",
            "message": "Server is busy. Maximum clients reached.",
        })

        await websocket.close(code=1013)
        return

    logger.info("WebSocket client connected.")

    stream = None

    try:
        # Separate streaming state for this client.
        # The model weights are shared.
        stream = create_stream()

        await websocket.send_json({
            "type": "ready",
            "sample_rate": SAMPLE_RATE,
            "format": AUDIO_FORMAT,
            "packet_ms": FUTURE_CONTEXT_MS,
            "future_context_ms": FUTURE_CONTEXT_MS,
            "vad": {
                "enabled": True,
                "silence_ms": VAD_SILENCE_MS,
            },
        })

        # ----------------------------------------------------
        # Per-client state
        # ----------------------------------------------------

        audio_buffer = bytearray()

        full_raw_text = ""
        full_e2e_text = ""

        speech_started = False
        speech_duration_ms = 0.0
        silence_duration_ms = 0.0

        while True:
            message = await websocket.receive()

            if message["type"] == "websocket.disconnect":
                break

            # ------------------------------------------------
            # Binary audio
            # ------------------------------------------------

            audio_bytes = message.get("bytes")

            if audio_bytes is not None:
                if len(audio_bytes) % 2 != 0:
                    await websocket.send_json({
                        "type": "error",
                        "message": (
                            "Received PCM16 data "
                            "with an odd byte count."
                        ),
                    })

                    continue

                audio_buffer.extend(audio_bytes)

                while len(audio_buffer) >= PACKET_BYTES:
                    packet = bytes(
                        audio_buffer[:PACKET_BYTES]
                    )

                    del audio_buffer[:PACKET_BYTES]

                    packet_ms = packet_duration_ms(packet)
                    rms = calculate_rms(packet)

                    # ----------------------------------------
                    # VAD: speech start
                    # ----------------------------------------

                    if not speech_started:
                        if rms >= VAD_SPEECH_RMS:
                            speech_started = True

                            speech_duration_ms = 0.0
                            silence_duration_ms = 0.0

                            logger.info(
                                "Speech started. RMS=%.1f",
                                rms,
                            )

                        else:
                            continue

                    # ----------------------------------------
                    # VAD: speech / silence
                    # ----------------------------------------

                    if rms >= VAD_SILENCE_RMS:
                        speech_duration_ms += packet_ms
                        silence_duration_ms = 0.0

                    else:
                        silence_duration_ms += packet_ms

                    # ----------------------------------------
                    # Inference
                    # ----------------------------------------

                    raw_delta, e2e_delta = await run_partial(
                        stream,
                        packet,
                    )

                    full_raw_text += raw_delta
                    full_e2e_text += e2e_delta

                    if raw_delta or e2e_delta:
                        await websocket.send_json({
                            "type": "partial",
                            "text": e2e_delta,
                            "e2e": e2e_delta,
                            "raw": raw_delta,
                        })

                    # ----------------------------------------
                    # VAD: finalize utterance
                    # ----------------------------------------

                    if (
                        speech_started
                        and speech_duration_ms
                        >= VAD_MIN_SPEECH_MS
                        and silence_duration_ms
                        > VAD_SILENCE_MS
                    ):
                        logger.info(
                            "Silence detected: %.0f ms. "
                            "Finalizing utterance.",
                            silence_duration_ms,
                        )

                        raw_tail, e2e_tail = await run_flush(
                            stream,
                        )

                        full_raw_text += raw_tail
                        full_e2e_text += e2e_tail

                        final_text = full_raw_text.strip()

                        await websocket.send_json({
                            "type": "final",
                            "text": final_text,
                            "e2e": final_text,
                            "raw": full_raw_text.strip(),
                            "delta": e2e_tail,
                            "reason": "silence",
                        })

                        logger.info(
                            "Final transcription: %s",
                            final_text,
                        )

                        # ------------------------------------
                        # Reset client state
                        # ------------------------------------

                        audio_buffer.clear()

                        full_raw_text = ""
                        full_e2e_text = ""

                        speech_started = False
                        speech_duration_ms = 0.0
                        silence_duration_ms = 0.0

                        # Create a new client stream.
                        # Do not reload shared model weights.
                        stream = create_stream()

                continue

            # ------------------------------------------------
            # Text commands
            # ------------------------------------------------

            text_message = message.get("text")

            if text_message is None:
                continue

            command = text_message.strip().lower()

            if command.startswith("{"):
                try:
                    parsed = json.loads(command)

                    command = str(
                        parsed.get("type", "")
                    ).lower()

                except json.JSONDecodeError:
                    pass

            if command not in (
                "flush",
                "finish",
                "final",
            ):
                continue

            # ------------------------------------------------
            # Manual flush
            # ------------------------------------------------

            if audio_buffer:
                remaining = bytes(audio_buffer)

                if len(remaining) < PACKET_BYTES:
                    remaining += b"\x00" * (
                        PACKET_BYTES - len(remaining)
                    )

                audio_buffer.clear()

                raw_delta, e2e_delta = await run_partial(
                    stream,
                    remaining,
                )

                full_raw_text += raw_delta
                full_e2e_text += e2e_delta

                if raw_delta or e2e_delta:
                    await websocket.send_json({
                        "type": "partial",
                        "text": raw_delta,
                        "e2e": e2e_delta,
                        "raw": raw_delta,
                    })

            raw_tail, e2e_tail = await run_flush(stream)

            full_raw_text += raw_tail
            full_e2e_text += e2e_tail

            final_text = full_raw_text.strip()

            await websocket.send_json({
                "type": "final",
                "text": final_text,
                "e2e": final_text,
                "raw": full_raw_text.strip(),
                "delta": e2e_tail,
                "reason": "manual",
            })

            logger.info(
                "Manual final transcription: %s",
                final_text,
            )

            # Reset client state.
            audio_buffer.clear()

            full_raw_text = ""
            full_e2e_text = ""

            speech_started = False
            speech_duration_ms = 0.0
            silence_duration_ms = 0.0

            stream = create_stream()

    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected.")

    except Exception as exc:
        logger.exception("Error during ASR streaming")

        try:
            await websocket.send_json({
                "type": "error",
                "message": str(exc),
            })

        except Exception:
            pass

    finally:
        stream = None

        await release_client()

        logger.info("WebSocket session closed.")


# ============================================================
# HTTP STATUS
# ============================================================

@app.get("/")
async def root():
    return {
        "status": "running",
        "model": MODEL_NAME,
        "revision": MODEL_REVISION,
        "device": DEVICE,
        "websocket": "/ws/asr",
        "interim_websocket": "/ws/asr/interim",
        "sample_rate": SAMPLE_RATE,
        "format": AUDIO_FORMAT,
        "packet_ms": FUTURE_CONTEXT_MS,
        "vad_enabled": True,
        "vad_silence_ms": VAD_SILENCE_MS,
        "active_clients": ACTIVE_CLIENTS,
        "max_clients": MAX_CLIENTS,
        "shared_model": True,
    }


# ============================================================
# START SERVER
# ============================================================

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host=HOST,
        port=PORT,
        log_level="info",
        workers=1,
    )
