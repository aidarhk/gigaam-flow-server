from __future__ import annotations

import numpy as np


def pcm16_to_float32(audio_bytes: bytes) -> np.ndarray:
    if len(audio_bytes) % 2:
        raise ValueError("PCM16 audio must contain an even number of bytes.")
    return np.frombuffer(audio_bytes, dtype="<i2").astype(np.float32) / 32768.0


def calculate_rms(audio_bytes: bytes) -> float:
    if not audio_bytes:
        return 0.0
    audio = np.frombuffer(audio_bytes, dtype="<i2").astype(np.float32)
    if not audio.size:
        return 0.0
    return float(np.sqrt(np.mean(audio * audio)))


def packet_duration_ms(audio_bytes: bytes, sample_rate: int) -> float:
    return (len(audio_bytes) // 2) * 1000.0 / sample_rate
