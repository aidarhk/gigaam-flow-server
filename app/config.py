from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    host: str = os.getenv("HOST", "0.0.0.0")
    port: int = int(os.getenv("PORT", "8000"))
    model_name: str = os.getenv("MODEL_NAME", "ai-sage/GigaAM-v4")
    model_revision: str = os.getenv("MODEL_REVISION", "rnnt")
    sample_rate: int = int(os.getenv("SAMPLE_RATE", "16000"))
    audio_format: str = os.getenv("AUDIO_FORMAT", "pcm_s16le")
    future_context_ms: int = int(os.getenv("FUTURE_CONTEXT_MS", "320"))
    vad_speech_rms: int = int(os.getenv("VAD_SPEECH_RMS", "600"))
    vad_silence_rms: int = int(os.getenv("VAD_SILENCE_RMS", "400"))
    vad_silence_ms: int = int(os.getenv("VAD_SILENCE_MS", "2000"))
    vad_min_speech_ms: int = int(os.getenv("VAD_MIN_SPEECH_MS", "250"))
    device: str = os.getenv("DEVICE", "cpu")
    max_clients: int = int(os.getenv("MAX_CLIENTS", "100"))

    @property
    def packet_samples(self) -> int:
        return self.sample_rate * self.future_context_ms // 1000

    @property
    def packet_bytes(self) -> int:
        return self.packet_samples * 2


settings = Settings()
