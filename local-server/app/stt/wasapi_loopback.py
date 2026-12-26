"""Windows WASAPI Loopback audio capture for Local Opponent STT (`faster-whisper`).

Captures system output audio (headphones/speakers) directly inside `local-server` via
`PyAudioWPatch` — zero Chrome `tabCapture`/`getDisplayMedia` popups, zero VRAM, 0 bytes
leaving `127.0.0.1`, and works across Google Meet (including multiple tabs), Zoom, Teams, etc.

Key invariant for Windows WASAPI Loopback:
- When the audio endpoint outputs digital silence, WASAPI may pause invoking the stream
  callback until audio resumes. The async consumer therefore emits 40ms silent PCM frames
  on queue timeout so `LocalOpponentStt`'s 520ms end-of-utterance pause detector always
  finalizes cleanly right after the opponent stops speaking.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
import sys
import time
from typing import Any

import numpy as np

from app.core.runtime_log import log_event

TARGET_SAMPLE_RATE = 16000
SILENCE_IDLE_BEFORE_TICK_SEC = 0.22  # Only inject silence if WASAPI has been silent >= 220ms (never chop mid-word!)
SILENCE_TICK_SEC = 0.04  # 40ms
SILENCE_FRAME_BYTES = b"\x00" * (TARGET_SAMPLE_RATE * 2 * 40 // 1000)  # 1280 bytes Int16 mono

PcmCallback = Callable[[bytes], Awaitable[None]]


def downsample_to_pcm16_16k(raw_pcm: bytes, src_rate: int, channels: int) -> bytes:
    """Convert native Int16 interleaved PCM (e.g. 48 kHz stereo) to 16 kHz Int16 mono."""
    if not raw_pcm or src_rate <= 0 or channels <= 0:
        return b""
    frame_bytes = 2 * channels
    usable = (len(raw_pcm) // frame_bytes) * frame_bytes
    if usable <= 0:
        return b""

    samples = np.frombuffer(raw_pcm[:usable], dtype=np.int16)
    if channels > 1:
        mono = samples.reshape(-1, channels).astype(np.float32).mean(axis=1)
    else:
        mono = samples.astype(np.float32)

    if mono.size == 0:
        return b""

    if src_rate != TARGET_SAMPLE_RATE:
        if src_rate % TARGET_SAMPLE_RATE == 0:
            # Exact integer decimation (e.g. 48 kHz -> 16 kHz = 3:1) with boxcar anti-aliasing
            factor = src_rate // TARGET_SAMPLE_RATE
            trimmed = (mono.size // factor) * factor
            if trimmed <= 0:
                return b""
            mono = mono[:trimmed].reshape(-1, factor).mean(axis=1)
        else:
            out_len = max(1, int(round(mono.size * TARGET_SAMPLE_RATE / float(src_rate))))
            x_old = np.linspace(0.0, 1.0, num=mono.size, endpoint=False)
            x_new = np.linspace(0.0, 1.0, num=out_len, endpoint=False)
            mono = np.interp(x_new, x_old, mono)

    return np.clip(np.rint(mono), -32768, 32767).astype(np.int16).tobytes()


class WasapiLoopbackCapture:
    """Non-blocking Windows WASAPI Loopback capture feeding 16 kHz Int16 mono PCM."""

    def __init__(self, on_pcm: PcmCallback, *, event_bus: Any | None = None) -> None:
        self._on_pcm = on_pcm
        self._event_bus = event_bus
        self._pa: Any | None = None
        self._stream: Any | None = None
        self._queue: asyncio.Queue[bytes] | None = None
        self._consumer_task: asyncio.Task[None] | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._running = False
        self._device_name = ""
        self._src_rate = 48000
        self._channels = 2
        self._last_silence_injected = False

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def device_name(self) -> str:
        return self._device_name

    @property
    def src_rate(self) -> int:
        return self._src_rate

    @property
    def channels(self) -> int:
        return self._channels

    @property
    def last_silence_injected(self) -> bool:
        return self._last_silence_injected

    def _emit_device_status(self) -> None:
        if self._event_bus is not None:
            self._event_bus.emit(
                "audio.device_status",
                {
                    "wasapi_device_name": self._device_name,
                    "src_rate": self._src_rate,
                    "channels": self._channels,
                    "running": self._running,
                },
            )

    async def start(self) -> bool:
        """Start capturing from the default Windows WASAPI Loopback output device."""
        if self._running:
            return True
        if sys.platform != "win32":
            log_event("STREAM/LOOPBACK", "WASAPI loopback skipped (non-Windows)")
            return False

        try:
            import pyaudiowpatch as pyaudio
        except Exception as exc:
            log_event(
                "STREAM/LOOPBACK",
                "PyAudioWPatch unavailable",
                err=f"{type(exc).__name__}: {exc}",
            )
            return False

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=128)
        pa: Any | None = None
        stream: Any | None = None

        try:
            pa = pyaudio.PyAudio()
            dev = pa.get_default_wasapi_loopback()
            dev_idx = int(dev["index"])
            dev_name = str(dev.get("name") or "WASAPI Loopback")
            src_rate = int(round(float(dev.get("defaultSampleRate") or 48000)))
            channels = max(1, int(dev.get("maxInputChannels") or 2))
            frames_per_buffer = max(256, int(round(src_rate * 0.02)))  # ~20ms chunks

            def _enqueue(pcm16_16k: bytes) -> None:
                if not pcm16_16k:
                    return
                if queue.full():
                    try:
                        queue.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                try:
                    queue.put_nowait(pcm16_16k)
                except asyncio.QueueFull:
                    pass

            def _callback(
                in_data: bytes | None,
                _frame_count: int,
                _time_info: dict[str, Any],
                _status: int,
            ) -> tuple[None, int]:
                if in_data and self._running:
                    pcm16 = downsample_to_pcm16_16k(in_data, src_rate, channels)
                    if pcm16:
                        try:
                            loop.call_soon_threadsafe(_enqueue, pcm16)
                        except RuntimeError:
                            pass
                return (None, pyaudio.paContinue)

            self._running = True
            stream = pa.open(
                format=pyaudio.paInt16,
                channels=channels,
                rate=src_rate,
                frames_per_buffer=frames_per_buffer,
                input=True,
                input_device_index=dev_idx,
                stream_callback=_callback,
            )
            stream.start_stream()

            self._pa = pa
            self._stream = stream
            self._queue = queue
            self._loop = loop
            self._device_name = dev_name
            self._src_rate = src_rate
            self._channels = channels
            self._consumer_task = asyncio.create_task(
                self._consume_loop(queue), name="wasapi-loopback-consumer"
            )
            log_event(
                "STREAM/LOOPBACK",
                "Windows WASAPI Loopback active (0-popup)",
                device=dev_name,
                rate=src_rate,
                channels=channels,
            )
            self._emit_device_status()
            return True
        except Exception as exc:
            self._running = False
            if stream is not None:
                try:
                    stream.stop_stream()
                    stream.close()
                except Exception:
                    pass
            if pa is not None:
                try:
                    pa.terminate()
                except Exception:
                    pass
            log_event(
                "STREAM/LOOPBACK",
                "Failed to open WASAPI Loopback",
                err=f"{type(exc).__name__}: {exc}",
            )
            return False

    async def _consume_loop(self, queue: asyncio.Queue[bytes]) -> None:
        last_real_audio_ts = time.monotonic()
        try:
            while self._running:
                try:
                    chunk = await asyncio.wait_for(queue.get(), timeout=SILENCE_TICK_SEC)
                    last_real_audio_ts = time.monotonic()
                    self._last_silence_injected = False
                except asyncio.TimeoutError:
                    # NEVER inject artificial silence during brief WASAPI jitter (< 220ms) —
                    # doing so punches 40ms dropouts right into spoken words!
                    if (time.monotonic() - last_real_audio_ts) < SILENCE_IDLE_BEFORE_TICK_SEC:
                        continue
                    chunk = SILENCE_FRAME_BYTES
                    self._last_silence_injected = True
                if not self._running:
                    break
                await self._on_pcm(chunk)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log_event("STREAM/LOOPBACK", "consumer error", err=f"{type(exc).__name__}: {exc}")

    async def stop(self) -> None:
        if not self._running and self._pa is None and self._stream is None:
            return
        self._running = False
        if self._consumer_task is not None:
            self._consumer_task.cancel()
            try:
                await self._consumer_task
            except (asyncio.CancelledError, Exception):
                pass
            self._consumer_task = None
        if self._stream is not None:
            try:
                self._stream.stop_stream()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        if self._pa is not None:
            try:
                self._pa.terminate()
            except Exception:
                pass
            self._pa = None
        self._queue = None
        self._loop = None
        self._last_silence_injected = False
        self._emit_device_status()
        log_event("STREAM/LOOPBACK", "Windows WASAPI Loopback stopped")
