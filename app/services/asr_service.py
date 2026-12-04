from __future__ import annotations

import asyncio
import logging

import numpy as np
import torch
from transformers import AutoModel

from app.config import Settings

logger = logging.getLogger(__name__)


class ASRService:
    """Owns one shared GigaAM model; each client owns its own stream."""

    def __init__(
        self,
        config: Settings,
        model_revision: str | None = None,
        inference_lock: asyncio.Lock | None = None,
    ):
        self.config = config
        self.model_revision = model_revision or config.model_revision
        self.model = None
        # Both model services can share one lock to avoid simultaneous
        # inference spikes when RNN-T and CTC clients are connected together.
        self.inference_lock = inference_lock or asyncio.Lock()
        self.active_clients = 0

    def load_model(self):
        logger.info(
            "Loading GigaAM %s (%s) on %s",
            self.config.model_name,
            self.model_revision,
            self.config.device,
        )
        self.model = AutoModel.from_pretrained(
            self.config.model_name,
            revision=self.model_revision,
            trust_remote_code=True,
            streaming=True,
            future_context_ms=self.config.future_context_ms,
            device=self.config.device,
            fp16_encoder=False,
        ).eval()
        logger.info("GigaAM %s model loaded", self.model_revision)

    def create_stream(self):
        if self.model is None:
            raise RuntimeError(
                f"GigaAM model ({self.model_revision}) is not loaded"
            )
        return self.model.create_stream(
            future_context_ms=self.config.future_context_ms
        )

    @staticmethod
    def _texts(result) -> tuple[str, str]:
        if isinstance(result, dict):
            raw = result.get("raw")
            e2e = result.get("e2e")
            return (
                getattr(raw, "text", "") if raw is not None else "",
                getattr(e2e, "text", "") if e2e is not None else "",
            )
        return "", getattr(result, "text", "") or ""

    async def partial(self, stream, audio_bytes: bytes) -> tuple[str, str]:
        waveform = torch.from_numpy(
            np.frombuffer(audio_bytes, dtype="<i2")
            .astype(np.float32).copy() / 32768.0
        )
        async with self.inference_lock:
            result = await asyncio.to_thread(stream.transcribe_partial, waveform)
        return self._texts(result)

    async def flush(self, stream) -> tuple[str, str]:
        async with self.inference_lock:
            result = await asyncio.to_thread(stream.flush)
        return self._texts(result)
