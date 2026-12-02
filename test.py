
from __future__ import annotations

import asyncio
import json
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

DEVICE_NAME = "BOYALINK"
HOST_API_NAME = "Windows WDM-KS"

INPUT_RATE = 48000
OUTPUT_RATE = 16000

CHANNELS = 2
BLOCK_SIZE = 2048

# 300 ms of audio at 48 kHz
SEND_SAMPLES = 14400

QUEUE_SIZE = 100

# Wait for final recognition after flush
FINAL_TIMEOUT = 30


# ============================================================
# STATE
# ============================================================

audio_queue: queue.Queue[np.ndarray] = queue.Queue(
    maxsize=QUEUE_SIZE
)

stop_event = threading.Event()

dropped_blocks = 0


# ============================================================
# FIND MICROPHONE
# ============================================================

def find_microphone() -> int:
    devices = sd.query_devices()
    hostapis = sd.query_hostapis()

    print("=== SEARCHING FOR MICROPHONE ===")

    for index, device in enumerate(devices):
        if DEVICE_NAME.upper() not in device["name"].upper():
            continue

        host_api_name = hostapis[device["hostapi"]]["name"]

        print(
            f"{index}: {device['name']} | "
            f"{host_api_name} | "
            f"channels={device['max_input_channels']} | "
            f"rate={device['default_samplerate']}"
        )

        if (
            host_api_name == HOST_API_NAME
            and device["max_input_channels"] >= CHANNELS
        ):
            return index

    raise RuntimeError(
        f"Microphone '{DEVICE_NAME}' not found "
        f"using host API '{HOST_API_NAME}'"
    )


# ============================================================
# MICROPHONE CALLBACK
# ============================================================

def audio_callback(indata, frames, time_info, status):
    global dropped_blocks

    if status:
        print(
            f"\n[Audio warning] {status}",
            file=sys.stderr
        )

    if stop_event.is_set():
        return

    # Copy because PortAudio reuses the input buffer
    data = indata.copy()

    try:
        audio_queue.put_nowait(data)
    except queue.Full:
        dropped_blocks += 1


# ============================================================
# AUDIO CONVERSION
# 48 kHz stereo int16 -> 16 kHz mono PCM16
# ============================================================

def convert_to_16khz(stereo_data: np.ndarray) -> bytes:
    # Stereo to mono
    mono = stereo_data.astype(np.int32).mean(axis=1)

    # 48000 Hz -> 16000 Hz
    converted = resample_poly(
        mono,
        up=1,
        down=3
    )

    # Convert to little-endian PCM16
    converted = np.clip(
        np.round(converted),
        -32768,
        32767
    ).astype("<i2")

    return converted.tobytes()


# ============================================================
# SEND AUDIO
# ============================================================

async def send_audio(websocket):
    buffer = np.empty(
        (0, CHANNELS),
        dtype=np.int16
    )

    print("[Audio] Waiting for microphone data...")

    while not stop_event.is_set() or not audio_queue.empty():

        try:
            block = await asyncio.to_thread(
                audio_queue.get,
                True,
                0.1
            )

        except queue.Empty:
            continue

        buffer = np.concatenate(
            (buffer, block),
            axis=0
        )

        while len(buffer) >= SEND_SAMPLES:
            chunk = buffer[:SEND_SAMPLES]
            buffer = buffer[SEND_SAMPLES:]

            pcm_data = convert_to_16khz(chunk)

            await websocket.send(pcm_data)

            print(
                f"\r[Sending] {len(pcm_data)} bytes PCM16",
                end="",
                flush=True
            )

    # Send remaining audio after stopping
    if len(buffer) > 0:
        pcm_data = convert_to_16khz(buffer)

        if pcm_data:
            await websocket.send(pcm_data)

    print("\n[Audio] Sending stopped.")


# ============================================================
# RECEIVE SERVER MESSAGES
# ============================================================

async def receive_messages(
    websocket,
    ready_event: asyncio.Event,
    final_event: asyncio.Event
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
        text = result.get("text", "").strip()

        # Server is ready
        if message_type == "ready":
            print("\n[Server] Model is ready.")

            print(
                "Sample rate:",
                result.get("sample_rate", OUTPUT_RATE)
            )

            print(
                "Format:",
                result.get("format", "pcm_s16le")
            )

            ready_event.set()
            continue

        # Partial recognition
        if message_type == "partial":
            if text:
                print(
                    f"\r[PARTIAL] {text}",
                    end="",
                    flush=True
                )
            continue

        # Final recognition
        if (
            message_type == "final"
            or result.get("end_of_utt") is True
        ):
            if text:
                print(
                    f"\n[FINAL] {text}",
                    flush=True
                )

            final_event.set()
            continue

        # Error message from server
        if message_type == "error":
            print(
                "\n[Server error]",
                result.get("message", result),
                file=sys.stderr
            )
            continue

        # Unknown message
        if text:
            print(f"\n[Server] {text}")
        else:
            print(f"\n[Server] {result}")


# ============================================================
# MAIN
# ============================================================

async def main():
    global dropped_blocks

    stop_event.clear()
    dropped_blocks = 0

    ready_event = asyncio.Event()
    final_event = asyncio.Event()

    device_index = find_microphone()
    device = sd.query_devices(device_index)

    print("\n=== SELECTED MICROPHONE ===")
    print("Device:", device["name"])
    print("Index:", device_index)
    print("Host API:", HOST_API_NAME)
    print("Input rate:", INPUT_RATE)
    print("Output rate:", OUTPUT_RATE)
    print("Channels:", CHANNELS)
    print("Server:", WS_URL)

    print("\nConnecting to GigaAM server...")

    async with websockets.connect(
        WS_URL,
        max_size=None,
        ping_interval=20,
        ping_timeout=20
    ) as websocket:

        print("Connected to server")

        receiver_task = asyncio.create_task(
            receive_messages(
                websocket,
                ready_event,
                final_event
            )
        )

        stream = None
        sender_task = None

        try:
            print("Waiting for GigaAM model...")

            await asyncio.wait_for(
                ready_event.wait(),
                timeout=120
            )

            print("\nStarting microphone...")

            stream = sd.InputStream(
                device=device_index,
                samplerate=INPUT_RATE,
                channels=CHANNELS,
                dtype="int16",
                blocksize=BLOCK_SIZE,
                callback=audio_callback
            )

            stream.start()

            sender_task = asyncio.create_task(
                send_audio(websocket)
            )

            print("\n" + "=" * 55)
            print("RECORDING STARTED")
            print("Speak into the microphone.")
            print("Press Enter to stop and finalize.")
            print("=" * 55)

            await asyncio.to_thread(input)

        finally:
            # Stop microphone first
            stop_event.set()

            if stream is not None:
                try:
                    stream.stop()
                finally:
                    stream.close()

            print("\nStopping audio...")

            # Allow sender to send remaining queued audio
            if sender_task is not None:
                try:
                    await asyncio.wait_for(
                        sender_task,
                        timeout=10
                    )
                except asyncio.TimeoutError:
                    sender_task.cancel()

                    await asyncio.gather(
                        sender_task,
                        return_exceptions=True
                    )

            # Tell server to finish the current utterance
            try:
                await websocket.send("flush")
                print("[GigaAM] Flush sent.")
            except websockets.ConnectionClosed:
                print("[GigaAM] Connection already closed.")

            # Wait for final recognition
            try:
                await asyncio.wait_for(
                    final_event.wait(),
                    timeout=FINAL_TIMEOUT
                )
            except asyncio.TimeoutError:
                print(
                    "\n[Warning] Final recognition timeout."
                )

            receiver_task.cancel()

            await asyncio.gather(
                receiver_task,
                return_exceptions=True
            )

            print("\nMicrophone closed.")

            if dropped_blocks:
                print(
                    f"[Warning] Dropped audio blocks: "
                    f"{dropped_blocks}"
                )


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

        print(
            "\nERROR:",
            repr(error),
            file=sys.stderr
        )

        raise
