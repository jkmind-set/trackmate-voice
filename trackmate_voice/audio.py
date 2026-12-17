"""ALSA audio I/O (16 kHz capture, 24 kHz playback), chimes, and half-duplex echo gate."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import math
import struct
import time
from typing import AsyncIterator

log = logging.getLogger('trackmate-voice.audio')

CAPTURE_RATE = 16000
PLAYBACK_RATE = 24000
CHANNELS = 1
SAMPLE_WIDTH = 2  # 16-bit signed LE
CAPTURE_CHUNK_MS = 100
CAPTURE_CHUNK_BYTES = int(CAPTURE_RATE * SAMPLE_WIDTH * CAPTURE_CHUNK_MS / 1000)  # 3200 B


def synth_chime_pcm(
    tones_hz: tuple[tuple[float, float], ...],
    sample_rate: int = PLAYBACK_RATE,
    amplitude: float = 0.25,
) -> bytes:
    """Synthesize a clean fade-in/fade-out chime as 16-bit LE mono PCM."""
    out = bytearray()
    for freq, dur_sec in tones_hz:
        n = max(1, int(sample_rate * dur_sec))
        fade = max(1, int(sample_rate * 0.015))
        for i in range(n):
            env = 1.0
            if i < fade:
                env = i / fade
            elif i > n - fade:
                env = (n - i) / fade
            sample = math.sin(2.0 * math.pi * freq * (i / sample_rate)) * amplitude * env
            val = max(-32767, min(32767, int(sample * 32767)))
            out += struct.pack('<h', val)
    return bytes(out)


WAKE_CHIME_PCM = synth_chime_pcm(((587.33, 0.09), (880.0, 0.14)))
SLEEP_CHIME_PCM = synth_chime_pcm(((659.25, 0.09), (440.0, 0.14)))
ALARM_CHIME_PCM = synth_chime_pcm(
    (
        (880.0, 0.12),
        (0.0, 0.06),
        (1046.5, 0.12),
        (0.0, 0.06),
        (1318.5, 0.18),
        (0.0, 0.18),
        (880.0, 0.12),
        (0.0, 0.06),
        (1046.5, 0.12),
        (0.0, 0.06),
        (1318.5, 0.24),
    ),
    amplitude=0.35,
)


class AudioSpeaker:
    """Streams 24 kHz 16-bit LE mono PCM to ALSA `aplay` and tracks speaking state."""

    def __init__(self, device: str = 'plughw:2,0', echo_tail_ms: int = 400) -> None:
        self.device = device
        self.echo_tail_sec = max(0.0, echo_tail_ms / 1000.0)
        self._proc: asyncio.subprocess.Process | None = None
        self._playing_until: float = 0.0
        self._lock = asyncio.Lock()

    @property
    def is_playing_audio(self) -> bool:
        """True only while PCM audio is actively playing (excludes post-speech echo tail)."""
        return time.monotonic() < self._playing_until

    @property
    def is_speaking(self) -> bool:
        return time.monotonic() < (self._playing_until + self.echo_tail_sec)

    async def start(self) -> None:
        if self._proc is not None and self._proc.returncode is None:
            return
        self._proc = await asyncio.create_subprocess_exec(
            'aplay',
            '-q',
            '-D',
            self.device,
            '-f',
            'S16_LE',
            '-r',
            str(PLAYBACK_RATE),
            '-c',
            str(CHANNELS),
            '-t',
            'raw',
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )

    async def write_pcm(self, pcm24k: bytes) -> None:
        if not pcm24k:
            return
        async with self._lock:
            if self._proc is None or self._proc.returncode is not None:
                await self.start()
            assert self._proc is not None and self._proc.stdin is not None
            dur_sec = len(pcm24k) / float(PLAYBACK_RATE * SAMPLE_WIDTH * CHANNELS)
            now = time.monotonic()
            self._playing_until = max(self._playing_until, now) + dur_sec
            try:
                self._proc.stdin.write(pcm24k)
                await self._proc.stdin.drain()
            except (BrokenPipeError, ConnectionResetError):
                await self._restart_locked()

    async def interrupt(self) -> None:
        """Immediately flush queued audio playback (e.g., on barge-in)."""
        async with self._lock:
            self._playing_until = 0.0
            await self._restart_locked()

    async def _restart_locked(self) -> None:
        if self._proc is not None:
            with contextlib.suppress(ProcessLookupError):
                self._proc.kill()
            with contextlib.suppress(Exception):
                await self._proc.wait()
            self._proc = None

    async def close(self) -> None:
        async with self._lock:
            if self._proc is not None:
                if self._proc.stdin:
                    with contextlib.suppress(Exception):
                        self._proc.stdin.close()
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(self._proc.wait(), timeout=2.0)
                if self._proc.returncode is None:
                    with contextlib.suppress(ProcessLookupError):
                        self._proc.kill()
                    with contextlib.suppress(Exception):
                        await self._proc.wait()
                self._proc = None
            self._playing_until = 0.0


async def play_one_shot_pcm(device: str, pcm24k: bytes) -> None:
    """Play a short PCM chime synchronously and wait for it to finish."""
    proc = await asyncio.create_subprocess_exec(
        'aplay',
        '-q',
        '-D',
        device,
        '-f',
        'S16_LE',
        '-r',
        str(PLAYBACK_RATE),
        '-c',
        str(CHANNELS),
        '-t',
        'raw',
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
    )
    assert proc.stdin is not None
    proc.stdin.write(pcm24k)
    await proc.stdin.drain()
    proc.stdin.close()
    await proc.wait()


async def capture_mic_chunks(
    device: str = 'plughw:2,0',
    stop_event: asyncio.Event | None = None,
) -> AsyncIterator[bytes]:
    """Yield 100 ms chunks (3200 bytes) of 16 kHz 16-bit LE mono PCM from ALSA `arecord`."""
    proc = await asyncio.create_subprocess_exec(
        'arecord',
        '-q',
        '-D',
        device,
        '-f',
        'S16_LE',
        '-r',
        str(CAPTURE_RATE),
        '-c',
        str(CHANNELS),
        '-t',
        'raw',
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    assert proc.stdout is not None
    try:
        while stop_event is None or not stop_event.is_set():
            try:
                chunk = await asyncio.wait_for(
                    proc.stdout.readexactly(CAPTURE_CHUNK_BYTES),
                    timeout=0.5,
                )
            except asyncio.TimeoutError:
                continue
            except asyncio.IncompleteReadError:
                err = b''
                if proc.stderr:
                    with contextlib.suppress(Exception):
                        err = await asyncio.wait_for(proc.stderr.read(), timeout=0.5)
                log.warning(
                    'arecord (%s) ended early (rc=%s): %s',
                    device,
                    proc.returncode,
                    err.decode('utf-8', 'ignore').strip(),
                )
                break
            yield chunk
    finally:
        if proc.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                proc.terminate()
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(proc.wait(), timeout=1.5)
            if proc.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
                with contextlib.suppress(Exception):
                    await proc.wait()


def rms_level(pcm16: bytes) -> float:
    """Compute normalized RMS amplitude (0.0 .. 1.0) of 16-bit LE mono PCM."""
    count = len(pcm16) // 2
    if count == 0:
        return 0.0
    samples = struct.unpack(f'<{count}h', pcm16[: count * 2])
    mean_sq = sum(s * s for s in samples) / float(count)
    return math.sqrt(mean_sq) / 32768.0
