from __future__ import annotations

import asyncio
import json
import queue
import sys
import threading
from math import gcd

import numpy as np
import sounddevice as sd
import websockets
from scipy.signal import resample_poly


# ============================================================
# SETTINGS
# ============================================================

# Dedicated CTC streaming endpoint.
WS_URL = "ws://127.0.0.1:8013/ws/asr/ctc"
WS_OPEN_TIMEOUT = 60
WS_CONNECT_ATTEMPTS = 3
WS_RETRY_DELAY = 3

OUTPUT_RATE = 16000
SEND_INTERVAL_SECONDS = 0.3
BLOCK_SIZE = 0  # Let PortAudio choose an optimal callback block size.
QUEUE_SIZE = 100
FINAL_TIMEOUT = 30

# Candidate input rates. The device's own default rate is tested first.
FALLBACK_INPUT_RATES = (48000, 44100, 32000, 22050, 16000)


# ============================================================
# STATE
# ============================================================

audio_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=QUEUE_SIZE)
stop_event = threading.Event()
dropped_blocks = 0

# Filled after detecting the Windows default input device.
INPUT_RATE = 0
CHANNELS = 0
DEVICE_INDEX = None
DEVICE_NAME = ""


# ============================================================
# FIND WINDOWS DEFAULT MICROPHONE
# ============================================================

def find_default_microphone() -> tuple[int, dict, int, int]:
    """
    Uses the default input device selected in Windows.
    Tests supported sample rates and prefers mono input.
    """
    default_device = sd.default.device
    device_index = default_device[0]

    if device_index is None or int(device_index) < 0:
        raise RuntimeError(
            "Windows does not have a default input device selected. "
            "Choose a microphone in Settings > System > Sound > Input."
        )

    device_index = int(device_index)
    device = sd.query_devices(device_index)

    if int(device["max_input_channels"]) < 1:
        raise RuntimeError(
            f"Default device '{device['name']}' has no input channels."
        )

    print("=== WINDOWS DEFAULT INPUT DEVICE ===")
    print(f"Device: {device['name']}")
    print(f"Index: {device_index}")
    print(f"Maximum input channels: {device['max_input_channels']}")
    print(f"Default sample rate: {device['default_samplerate']}")

    rates = []
    default_rate = int(round(float(device["default_samplerate"])))
    if default_rate > 0:
        rates.append(default_rate)

    for rate in FALLBACK_INPUT_RATES:
        if rate not in rates:
            rates.append(rate)

    max_channels = int(device["max_input_channels"])
    channel_candidates = [1]
    if max_channels >= 2:
        channel_candidates.append(2)
    if max_channels > 2:
        channel_candidates.append(max_channels)

    for rate in rates:
        for channels in channel_candidates:
            try:
                sd.check_input_settings(
                    device=device_index,
                    channels=channels,
                    samplerate=rate,
                    dtype="int16",
                )
                print(
                    f"Selected input format: {rate} Hz, "
                    f"{channels} channel(s), int16"
                )
                return device_index, device, rate, channels
            except (sd.PortAudioError, ValueError):
                continue

    raise RuntimeError(
        f"Cannot open the default microphone '{device['name']}' "
        "with supported sample rates and int16 format. "
        "Check the Windows input device and its driver."
    )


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
# Input: selected device rate, mono/stereo int16
# Output: 16 kHz mono PCM16 little-endian
# ============================================================

def convert_to_16khz(input_data: np.ndarray) -> bytes:
    if input_data.size == 0:
        return b""

    # Convert multiple channels to mono.
    if input_data.ndim == 2:
        mono = input_data.astype(np.int32).mean(axis=1)
    else:
        mono = input_data.astype(np.int32)

    # Resample from the microphone's actual rate to 16 kHz.
    divisor = gcd(INPUT_RATE, OUTPUT_RATE)
    up = OUTPUT_RATE // divisor
    down = INPUT_RATE // divisor

    converted = resample_poly(mono, up=up, down=down)

    converted = np.clip(
        np.round(converted),
        -32768,
        32767,
    ).astype("<i2")

    return converted.tobytes()


# ============================================================
# SEND AUDIO
# ============================================================

async def send_audio(websocket):
    buffer = np.empty((0, CHANNELS), dtype=np.int16)
    send_samples = max(1, int(INPUT_RATE * SEND_INTERVAL_SECONDS))

    print("[Audio] Waiting for microphone data...")

    while not stop_event.is_set() or not audio_queue.empty():
        try:
            block = await asyncio.to_thread(audio_queue.get, True, 0.1)
        except queue.Empty:
            continue

        buffer = np.concatenate((buffer, block), axis=0)

        while len(buffer) >= send_samples:
            chunk = buffer[:send_samples]
            buffer = buffer[send_samples:]

            pcm_data = convert_to_16khz(chunk)
            if pcm_data:
                await websocket.send(pcm_data)

    # Send the remaining audio after stopping.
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
        # The CTC endpoint exposes the e2e head as its primary text.
        text = (result.get("text") or result.get("e2e") or "").strip()

        if message_type == "ready":
            revision = str(result.get("model_revision", "")).lower()
            primary_head = str(result.get("primary_head", "")).lower()
            if revision != "ctc" or primary_head != "e2e":
                raise RuntimeError(
                    "Connected endpoint is not configured for CTC "
                    f"(model_revision={revision!r}, primary_head={primary_head!r})."
                )
            print("\n[Server] CTC model is ready.")
            print("Model revision:", revision)
            print("Primary output:", primary_head)
            print("Sample rate:", result.get("sample_rate", OUTPUT_RATE))
            print("Format:", result.get("format", "pcm_s16le"))
            ready_event.set()
            continue

        if message_type == "partial":
            if text:
                print(f"\n[PREVIEW CTC] {text}", flush=True)
            continue

        if message_type == "final" or result.get("end_of_utt") is True:
            if text:
                print(f"\n[FINAL CTC] {text}", flush=True)
            final_event.set()
            continue

        if message_type == "error":
            print(
                "\n[Server error]",
                result.get("message", result),
                file=sys.stderr,
            )
            continue

        if text:
            print(f"\n[Server] {text}")
        else:
            print(f"\n[Server] {result}")


# ============================================================
# MAIN
# ============================================================



# ============================================================
# CONNECT TO GIGAAM SERVER
# ============================================================

async def connect_to_server():
    """Connect only to CTC; never silently fall back to the RNN-T endpoint."""
    errors = []

    for attempt in range(1, WS_CONNECT_ATTEMPTS + 1):
        print(
            f"\n[WebSocket] Connecting to {WS_URL} "
            f"(attempt {attempt}/{WS_CONNECT_ATTEMPTS}, "
            f"timeout={WS_OPEN_TIMEOUT}s)..."
        )

        try:
            websocket = await websockets.connect(
                WS_URL,
                open_timeout=WS_OPEN_TIMEOUT,
                close_timeout=10,
                max_size=None,
                ping_interval=20,
                ping_timeout=20,
                proxy=None,
            )
            print(f"[WebSocket] Connected: {WS_URL}")
            return websocket

        except asyncio.TimeoutError:
            message = f"Handshake timeout after {WS_OPEN_TIMEOUT}s"
            errors.append(message)
            print(f"[WebSocket] {message}")

        except Exception as error:
            message = f"{type(error).__name__}: {error}"
            errors.append(message)
            print(f"[WebSocket] {message}")

            # An HTTP status error usually means the route is unavailable.
            if "InvalidStatus" in type(error).__name__:
                break

        if attempt < WS_CONNECT_ATTEMPTS:
            await asyncio.sleep(WS_RETRY_DELAY)

    details = "\n".join(f"  - {item}" for item in errors)
    raise RuntimeError(
        "Could not connect to the GigaAM CTC WebSocket.\n"
        f"Endpoint: {WS_URL}\n{details}\n"
        "Check that the CTC model is loaded and /ws/asr/ctc is available."
    )


async def main():
    global dropped_blocks
    global INPUT_RATE, CHANNELS, DEVICE_INDEX, DEVICE_NAME

    stop_event.clear()
    dropped_blocks = 0

    # Clear audio left in the queue from a previous run.
    while not audio_queue.empty():
        try:
            audio_queue.get_nowait()
        except queue.Empty:
            break

    ready_event = asyncio.Event()
    final_event = asyncio.Event()

    DEVICE_INDEX, device, INPUT_RATE, CHANNELS = find_default_microphone()
    DEVICE_NAME = device["name"]

    print("\n=== SELECTED MICROPHONE ===")
    print("Device:", DEVICE_NAME)
    print("Index:", DEVICE_INDEX)
    print("Input rate:", INPUT_RATE)
    print("Input channels:", CHANNELS)
    print("Output rate:", OUTPUT_RATE)
    print("Output format: mono PCM16")
    print("CTC endpoint:", WS_URL)

    print("\nConnecting to GigaAM server...")
    websocket = await connect_to_server()

    receiver_task = None
    stream = None
    sender_task = None

    try:
        receiver_task = asyncio.create_task(
            receive_messages(websocket, ready_event, final_event)
        )

        print("Waiting for GigaAM model...")
        await asyncio.wait_for(ready_event.wait(), timeout=120)

        print("\nStarting microphone...")
        stream = sd.InputStream(
            device=DEVICE_INDEX,
            samplerate=INPUT_RATE,
            channels=CHANNELS,
            dtype="int16",
            blocksize=BLOCK_SIZE,
            callback=audio_callback,
        )
        stream.start()

        sender_task = asyncio.create_task(send_audio(websocket))

        print("\n" + "=" * 55)
        print("RECORDING STARTED")
        print("Speak into the selected Windows default microphone.")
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
                await asyncio.wait_for(sender_task, timeout=15)
            except asyncio.TimeoutError:
                sender_task.cancel()
                await asyncio.gather(sender_task, return_exceptions=True)

        try:
            final_event.clear()
            await websocket.send("flush")
            print("[GigaAM CTC] Flush sent.")
        except websockets.ConnectionClosed:
            print("[GigaAM] Connection already closed.")

        try:
            await asyncio.wait_for(final_event.wait(), timeout=FINAL_TIMEOUT)
        except asyncio.TimeoutError:
            print("\n[Warning] Final recognition timeout.")

        if receiver_task is not None:
            receiver_task.cancel()
            await asyncio.gather(receiver_task, return_exceptions=True)

        print("\nMicrophone closed.")
        if dropped_blocks:
            print(f"[Warning] Dropped audio blocks: {dropped_blocks}")

        await websocket.close()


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
