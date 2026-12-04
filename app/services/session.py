from __future__ import annotations

import json
import logging

from fastapi import WebSocket, WebSocketDisconnect

from app.config import Settings
from app.core.audio import calculate_rms, packet_duration_ms
from app.services.asr_service import ASRService

logger = logging.getLogger(__name__)


class ASRSession:
    """Per-connection audio/VAD/text state and WebSocket protocol."""

    def __init__(
        self,
        websocket: WebSocket,
        service: ASRService,
        config: Settings,
        cumulative: bool,
        primary_head: str = "raw",
    ):
        if primary_head not in {"raw", "e2e"}:
            raise ValueError(f"Unsupported primary head: {primary_head}")

        self.websocket = websocket
        self.service = service
        self.config = config
        self.cumulative = cumulative
        self.primary_head = primary_head
        self.stream = None
        self.buffer = bytearray()
        self.raw_text = ""
        self.e2e_text = ""
        self.speech_started = False
        self.speech_ms = 0.0
        self.silence_ms = 0.0
        self.sequence = 0

    def _primary_text(self) -> str:
        return self.raw_text if self.primary_head == "raw" else self.e2e_text

    async def run(self):
        self.stream = self.service.create_stream()
        await self.websocket.send_json({
            "type": "ready",
            "sample_rate": self.config.sample_rate,
            "format": self.config.audio_format,
            "packet_ms": self.config.future_context_ms,
            "future_context_ms": self.config.future_context_ms,
            "model_revision": self.service.model_revision,
            "primary_head": self.primary_head,
            "vad": {"enabled": True, "silence_ms": self.config.vad_silence_ms},
            "protocol": "cumulative-interim-v1" if self.cumulative else "legacy-v1",
        })
        try:
            while True:
                message = await self.websocket.receive()
                if message["type"] == "websocket.disconnect":
                    return
                audio = message.get("bytes")
                if audio is not None:
                    await self._audio(audio)
                    continue
                command = message.get("text")
                if command and self._is_flush(command):
                    await self._process_remainder()
                    await self._finish("manual")

        except WebSocketDisconnect:
            return

    async def _audio(self, audio: bytes):
        if len(audio) % 2:
            await self.websocket.send_json({
                "type": "error",
                "message": "Received PCM16 data with an odd byte count.",
            })
            return
        self.buffer.extend(audio)
        while len(self.buffer) >= self.config.packet_bytes:
            packet = bytes(self.buffer[:self.config.packet_bytes])
            del self.buffer[:self.config.packet_bytes]
            await self._packet(packet)

    async def _packet(self, packet: bytes):
        duration = packet_duration_ms(packet, self.config.sample_rate)
        rms = calculate_rms(packet)
        if not self.speech_started:
            if rms < self.config.vad_speech_rms:
                return
            self.speech_started = True
            self.speech_ms = self.silence_ms = 0.0

        if rms >= self.config.vad_silence_rms:
            self.speech_ms += duration
            self.silence_ms = 0.0
        else:
            self.silence_ms += duration

        raw_delta, e2e_delta = await self.service.partial(self.stream, packet)
        await self._send_partial(raw_delta, e2e_delta)

        if (
            self.speech_ms >= self.config.vad_min_speech_ms
            and self.silence_ms > self.config.vad_silence_ms
        ):
            await self._finish("silence")

    async def _send_partial(self, raw_delta: str, e2e_delta: str):
        self.raw_text += raw_delta
        self.e2e_text += e2e_delta
        primary_delta = raw_delta if self.primary_head == "raw" else e2e_delta
        if not primary_delta and not raw_delta and not e2e_delta:
            return

        payload = {
            "type": "partial",
            "text": self._primary_text().strip(),
            "e2e": self.e2e_text.strip(),
            "raw": self.raw_text.strip(),
            "delta": primary_delta,
        }
        if self.cumulative:
            self.sequence += 1
            payload.update({
                "sequence": self.sequence,
                "delta_raw": raw_delta,
                "delta_e2e": e2e_delta,
            })
        await self.websocket.send_json(payload)

    async def _process_remainder(self):
        if not self.buffer:
            return
        remaining = bytes(self.buffer)
        self.buffer.clear()
        if len(remaining) % 2:
            remaining = remaining[:-1]
        if not remaining:
            return
        remaining += b"\x00" * (self.config.packet_bytes - len(remaining))
        raw_delta, e2e_delta = await self.service.partial(self.stream, remaining)
        await self._send_partial(raw_delta, e2e_delta)

    async def _finish(self, reason: str):
        raw_tail, e2e_tail = await self.service.flush(self.stream)
        self.raw_text += raw_tail
        self.e2e_text += e2e_tail
        primary_tail = raw_tail if self.primary_head == "raw" else e2e_tail
        payload = {
            "type": "final",
            "text": self._primary_text().strip(),
            "e2e": self.e2e_text.strip(),
            "raw": self.raw_text.strip(),
            "delta": primary_tail,
            "reason": reason,
        }
        if self.cumulative:
            payload.update({
                "delta_raw": raw_tail,
                "delta_e2e": e2e_tail,
            })
        await self.websocket.send_json(payload)
        logger.info(
            "Final (%s, %s): %s",
            self.service.model_revision,
            reason,
            self._primary_text().strip(),
        )
        self.buffer.clear()
        self.raw_text = self.e2e_text = ""
        self.speech_started = False
        self.speech_ms = self.silence_ms = 0.0
        self.stream = self.service.create_stream()

    @staticmethod
    def _is_flush(message: str) -> bool:
        command = message.strip().lower()
        if command.startswith("{"):
            try:
                command = str(json.loads(command).get("type", "")).lower()
            except json.JSONDecodeError:
                pass
        return command in {"flush", "finish", "final"}
