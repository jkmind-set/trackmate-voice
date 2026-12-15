"""WonderEchoPro hardware wake-word serial detector (sliding-window parser)."""

from __future__ import annotations

import asyncio
import logging
import threading
from enum import Enum

log = logging.getLogger('trackmate-voice.wakeup')

WAKEUP_PACKET = b'\xaa\x55\x03\x00\xfb'
SLEEP_PACKET = b'\xaa\x55\x02\x00\xfb'
PACKET_LEN = 5


class WakeEvent(str, Enum):
    WAKEUP = 'wakeup'
    SLEEP = 'sleep'


class WonderEchoParser:
    """Sliding-window parser for 5-byte WonderEchoPro serial packets."""

    def __init__(self) -> None:
        self._buf = bytearray()

    def feed(self, data: bytes) -> list[WakeEvent]:
        if not data:
            return []
        events: list[WakeEvent] = []
        self._buf.extend(data)

        while len(self._buf) >= PACKET_LEN:
            # Align to 0xAA 0x55 header
            idx = self._buf.find(b'\xaa\x55')
            if idx < 0:
                # Keep trailing 0xAA in case 0x55 arrives next read
                if self._buf[-1] == 0xAA:
                    self._buf = bytearray(b'\xaa')
                else:
                    self._buf.clear()
                break
            if idx > 0:
                del self._buf[:idx]
            if len(self._buf) < PACKET_LEN:
                break

            frame = bytes(self._buf[:PACKET_LEN])
            if frame == WAKEUP_PACKET:
                events.append(WakeEvent.WAKEUP)
                del self._buf[:PACKET_LEN]
            elif frame == SLEEP_PACKET:
                events.append(WakeEvent.SLEEP)
                del self._buf[:PACKET_LEN]
            else:
                # Unrecognized frame with 0xAA 0x55 prefix; shift past header
                del self._buf[:2]

        return events


def wait_for_wakeup_blocking(
    port: str,
    baud: int = 115200,
    stop_flag: threading.Event | None = None,
) -> WakeEvent | None:
    """Block in a worker thread until WonderEchoPro emits WAKEUP (or stop_flag is set)."""
    import os
    import serial  # lazy import so tests without pyserial work cleanly

    resolved = port
    if not os.path.exists(resolved) and resolved == '/dev/wonderecho' and os.path.exists('/dev/ttyUSB1'):
        log.warning('/dev/wonderecho not found, falling back to /dev/ttyUSB1')
        resolved = '/dev/ttyUSB1'

    ser = serial.Serial()
    ser.port = resolved
    ser.baudrate = baud
    ser.bytesize = serial.EIGHTBITS
    ser.parity = serial.PARITY_NONE
    ser.stopbits = serial.STOPBITS_ONE
    ser.timeout = 0.2
    ser.rts = False
    ser.dtr = False
    ser.open()
    ser.reset_input_buffer()
    parser = WonderEchoParser()
    try:
        while stop_flag is None or not stop_flag.is_set():
            chunk = ser.read(32)
            if not chunk:
                continue
            for evt in parser.feed(chunk):
                if evt == WakeEvent.WAKEUP:
                    return evt
        return None
    finally:
        ser.close()


async def wait_for_wakeup(
    port: str,
    baud: int = 115200,
    stop_flag: threading.Event | None = None,
) -> WakeEvent | None:
    """Async wrapper waiting for WonderEchoPro hardware wake packet."""
    log.info('Waiting for WonderEchoPro wake word on %s (%d baud)...', port, baud)
    return await asyncio.to_thread(wait_for_wakeup_blocking, port, baud, stop_flag)
