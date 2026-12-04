from __future__ import annotations

import asyncio
import json
import math
import queue
import sys
import threading

import numpy as np
import sounddevice as sd
import websockets
from scipy.signal import resample_poly


# ============================================================
# SETTINGS
# ============================================================

WS_URL = "ws://127.0.0.1:8013/ws/asr/interim"

OUTPUT_RATE = 16000
SEND_SECONDS = 0.3
BLOCK_SIZE = 0  # 0 = PortAudio chooses a suitable block size
QUEUE_SIZE = 100
FINAL_TIMEOUT = 30


# ============================================================
# STATE
# ============================================================

audio_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=QUEUE_SIZE)
stop_event = threading.Event()
dropped_blocks = 0


# ============================================================
# WINDOWS DEFAULT MICROPHONE
# ============================================================

def get_default_microphone() -> tuple[int, dict, int, int]:
    """
    Gets the default input device from PortAudio.

    On Windows, this follows the default recording device selected in
    Windows Sound settings. No device name or host API is hard-coded.
    """
    devices = sd.query_devices()
    default_input = sd.default.device[0]

    if default_input is None or int(default_input) < 0:
        raise RuntimeError(
            "Windows/PortAudio не вернул микрофон по умолчанию. "
            "Проверьте Settings -> System -> Sound -> Input."
        )

    device_index = int(default_input)
    device = sd.query_devices(device_index)

    if int(device["max_input_channels"]) < 1:
        raise RuntimeError(
            f"Устройство по умолчанию не является микрофоном: {device['name']}"
        )

    # Use one or two channels, depending on what the selected microphone supports.
    channels = min(2, int(device["max_input_channels"]))

    # Prefer the device's native default sample rate.
    preferred_rate = int(round(float(device["default_samplerate"])))

    # Check that PortAudio can actually open the selected device at this rate.
    candidates = [preferred_rate, 48000, 44100, 32000, 16000]
    input_rate = None

    for rate in dict.fromkeys(candidates):
        try:
            sd.check_input_settings(
                device=device_index,
                channels=channels,
                dtype="int16",
                samplerate=rate,
            )
            input_rate = rate
            break
        except (sd.PortAudioError, ValueError):
            continue

    if input_rate is None:
        raise RuntimeError(
            f"Не удалось подобрать частоту записи для микрофона "
            f"'{device['name']}'. Поддерживаемая частота по умолчанию: "
            f"{preferred_rate} Hz."
        )

    return device_index, device, channels, input_rate


# ============================================================
# MICROPHONE CALLBACK
# ============================================================

def audio_callback(indata, frames, time_info, status):
    global dropped_blocks

    if status:
        print(f"\n[Audio warning] {status}", file=sys.stderr)

    if stop_event.is_set():
        return

    # PortAudio reuses its callback buffer, so make a copy.
    data = indata.copy()

    try:
        audio_queue.put_nowait(data)
    except queue.Full:
        dropped_blocks += 1


# ============================================================
# AUDIO CONVERSION
# Any supported input rate/channels -> 16 kHz mono PCM16
# ============================================================

def convert_to_16khz(audio_data: np.ndarray, input_rate: int) -> bytes:
    # Convert any number of input channels to mono.
    if audio_data.ndim == 2:
        mono = audio_data.astype(np.float32).mean(axis=1)
    else:
        mono = audio_data.astype(np.float32)

    # Resample using the exact rational ratio.
    divisor = math.gcd(input_rate, OUTPUT_RATE)
    up = OUTPUT_RATE // divisor
    down = input_rate // divisor

    converted = resample_poly(mono, up=up, down=down)

    # Little-endian signed 16-bit PCM.
    converted = np.clip(
        np.round(converted),
        -32768,
        32767,
    ).astype("<i2")

    return converted.tobytes()


# ============================================================
# SEND AUDIO
# ============================================================

async def send_audio(websocket, input_rate: int, channels: int):
    samples_per_chunk = max(1, int(round(input_rate * SEND_SECONDS)))
    buffer = np.empty((0, channels), dtype=np.int16)

    print("[Audio] Waiting for microphone data...")

    while not stop_event.is_set() or not audio_queue.empty():
        try:
            block = await asyncio.to_thread(audio_queue.get, True, 0.1)
        except queue.Empty:
            continue

        buffer = np.concatenate((buffer, block), axis=0)

        while len(buffer) >= samples_per_chunk:
            chunk = buffer[:samples_per_chunk]
            buffer = buffer[samples_per_chunk:]

            pcm_data = convert_to_16khz(chunk, input_rate)
            if pcm_data:
                await websocket.send(pcm_data)

    # Send the remaining audio after stopping.
    if len(buffer) > 0:
        pcm_data = convert_to_16khz(buffer, input_rate)
        if pcm_data:
            await websocket.send(pcm_data)

    print("\n[Audio] Sending stopped.")


# ============================================================
# RECEIVE SERVER MESSAGES
# ============================================================

async def receive_messages(
    websocket,
    ready_event: asyncio.Event,
    final_event: asyncio.Event,
):
    async for message in websocket:
        if isinstance(message, bytes):
            continue

        try:
            result = json.loads(message)
        except json.JSONDecodeError:
            print(f"\n[Server] {message}")
            continue

        message_type = result.get("type", "")
        # Prefer raw: it represents numbers as words.
        text = (result.get("raw") or result.get("text") or "").strip()

        if message_type == "ready":
            print("\n[Server] Model is ready.")
            print("Sample rate:", result.get("sample_rate", OUTPUT_RATE))
            print("Format:", result.get("format", "pcm_s16le"))
            ready_event.set()
            continue

        if message_type == "partial":
            if text:
                print(f"\n[PREVIEW raw] {text}", flush=True)
            continue

        if message_type == "final" or result.get("end_of_utt") is True:
            if text:
                print(f"\n[FINAL raw] {text}", flush=True)
            final_event.set()
            continue

        if message_type == "error":
            print(
                "\n[Server error]",
                result.get("message", result),
                file=sys.stderr,
            )
            continue

        print(f"\n[Server] {text or result}")


# ============================================================
# MAIN
# ============================================================

async def main():
    global dropped_blocks

    stop_event.clear()
    dropped_blocks = 0
    while not audio_queue.empty():
        try:
            audio_queue.get_nowait()
        except queue.Empty:
            break

    ready_event = asyncio.Event()
    final_event = asyncio.Event()

    device_index, device, channels, input_rate = get_default_microphone()
    host_api = sd.query_hostapis()[device["hostapi"]]["name"]

    print("\n=== WINDOWS DEFAULT MICROPHONE ===")
    print("Device:", device["name"])
    print("Index:", device_index)
    print("Host API:", host_api)
    print("Input rate:", input_rate)
    print("Input channels:", channels)
    print("Server rate:", OUTPUT_RATE)
    print("Server:", WS_URL)

    print("\nConnecting to GigaAM server...")

    async with websockets.connect(
        WS_URL,
        max_size=None,
        ping_interval=20,
        ping_timeout=20,
    ) as websocket:
        print("Connected to server")

        receiver_task = asyncio.create_task(
            receive_messages(websocket, ready_event, final_event)
        )

        stream = None
        sender_task = None

        try:
            print("Waiting for GigaAM model...")
            await asyncio.wait_for(ready_event.wait(), timeout=120)

            print("\nStarting Windows default microphone...")

            stream = sd.InputStream(
                device=device_index,
                samplerate=input_rate,
                channels=channels,
                dtype="int16",
                blocksize=BLOCK_SIZE,
                callback=audio_callback,
            )
            stream.start()

            sender_task = asyncio.create_task(
                send_audio(websocket, input_rate, channels)
            )

            print("\n" + "=" * 55)
            print("RECORDING STARTED")
            print("Microphone selected in Windows is being used.")
            print("Speak into the microphone.")
            print("Press Enter to stop and finalize.")
            print("=" * 55)

            await asyncio.to_thread(input)

        finally:
            stop_event.set()

            if stream is not None:
                try:
                    stream.stop()
                finally:
                    stream.close()

            print("\nStopping audio...")

            if sender_task is not None:
                try:
                    await asyncio.wait_for(sender_task, timeout=10)
                except asyncio.TimeoutError:
                    sender_task.cancel()
                    await asyncio.gather(sender_task, return_exceptions=True)

            try:
                await websocket.send("flush")
                print("[GigaAM] Flush sent.")
            except websockets.ConnectionClosed:
                print("[GigaAM] Connection already closed.")

            try:
                await asyncio.wait_for(final_event.wait(), timeout=FINAL_TIMEOUT)
            except asyncio.TimeoutError:
                print("\n[Warning] Final recognition timeout.")

            receiver_task.cancel()
            await asyncio.gather(receiver_task, return_exceptions=True)

            print("\nMicrophone closed.")

            if dropped_blocks:
                print(f"[Warning] Dropped audio blocks: {dropped_blocks}")


# ============================================================
# START
# ============================================================

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        stop_event.set()
        print("\nStopped by user.")
    except Exception as error:
        stop_event.set()
        print("\nERROR:", repr(error), file=sys.stderr)
        raise
