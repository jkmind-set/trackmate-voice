"""CLI entrypoint for TrackMate onboard voice companion."""

from __future__ import annotations

import argparse
import asyncio
import logging
import subprocess

from .audio import (
    CAPTURE_RATE,
    PLAYBACK_RATE,
    WAKE_CHIME_PCM,
    capture_mic_chunks,
    play_one_shot_pcm,
    rms_level,
)
from .bridge import TrackMateBridge
from .config import VoiceConfig
from .live_session import run_live_session
from .wakeup import WonderEchoParser, wait_for_wakeup

log = logging.getLogger('trackmate-voice')


def _set_speaker_volume(device: str, pct: int) -> None:
    card = '2'
    if ':' in device:
        card = device.split(':', 1)[1].split(',', 1)[0]
    pct = max(10, min(100, pct))
    subprocess.run(
        ['amixer', '-q', '-c', card, 'sset', 'Speaker', f'{pct}%'],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


async def _mode_test_audio(cfg: VoiceConfig) -> None:
    _set_speaker_volume(cfg.alsa_playback_device, cfg.speaker_volume_pct)
    log.info('Playing wake chime on %s...', cfg.alsa_playback_device)
    await play_one_shot_pcm(cfg.alsa_playback_device, WAKE_CHIME_PCM)

    log.info('Recording 3 seconds from %s (speak now)...', cfg.alsa_capture_device)
    stop = asyncio.Event()
    chunks: list[bytes] = []

    async def stopper() -> None:
        await asyncio.sleep(3.0)
        stop.set()

    asyncio.create_task(stopper())
    peak = 0.0
    async for ch in capture_mic_chunks(cfg.alsa_capture_device, stop_event=stop):
        chunks.append(ch)
        peak = max(peak, rms_level(ch))

    recorded = b''.join(chunks)
    log.info('Captured %d bytes (peak RMS=%.3f). Playing back...', len(recorded), peak)

    proc = await asyncio.create_subprocess_exec(
        'aplay',
        '-q',
        '-D',
        cfg.alsa_playback_device,
        '-f',
        'S16_LE',
        '-r',
        str(CAPTURE_RATE),
        '-c',
        '1',
        '-t',
        'raw',
        stdin=asyncio.subprocess.PIPE,
    )
    assert proc.stdin is not None
    proc.stdin.write(recorded)
    await proc.stdin.drain()
    proc.stdin.close()
    await proc.wait()
    log.info('Audio test complete!')


async def _mode_test_wonderecho(cfg: VoiceConfig) -> None:
    import serial

    log.info(
        'Listening for WonderEchoPro serial packets on %s (%d baud). Say "Hello Hiwonder"...',
        cfg.wonderecho_port,
        cfg.wonderecho_baud,
    )
    ser = serial.Serial(cfg.wonderecho_port, cfg.wonderecho_baud, timeout=0.5)
    parser = WonderEchoParser()
    try:
        while True:
            data = await asyncio.to_thread(ser.read, 32)
            if not data:
                continue
            log.info('RAW HEX: %s', data.hex(' '))
            for evt in parser.feed(data):
                log.info('>>> DETECTED EVENT: %s <<<', evt.value)
    finally:
        ser.close()


async def _mode_session(cfg: VoiceConfig, greeting: str | None) -> None:
    _set_speaker_volume(cfg.alsa_playback_device, cfg.speaker_volume_pct)
    bridge = TrackMateBridge(
        bridge_url=cfg.bridge_url,
        api_token=cfg.bridge_token,
        camera_snapshot_url=cfg.camera_snapshot_url,
    )
    await run_live_session(cfg, bridge, play_chimes=True, greeting_text=greeting)


async def _mode_wonderecho(cfg: VoiceConfig) -> None:
    _set_speaker_volume(cfg.alsa_playback_device, cfg.speaker_volume_pct)
    bridge = TrackMateBridge(
        bridge_url=cfg.bridge_url,
        api_token=cfg.bridge_token,
        camera_snapshot_url=cfg.camera_snapshot_url,
    )
    while True:
        try:
            await wait_for_wakeup(cfg.wonderecho_port, cfg.wonderecho_baud)
            log.info('Wake word detected! Starting Gemini Live session...')
            await run_live_session(cfg, bridge, play_chimes=True)
        except KeyboardInterrupt:
            break
        except Exception as exc:
            log.error('Voice loop error: %s', exc)
            await asyncio.sleep(3.0)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(levelname)s %(name)s: %(message)s',
    )
    p = argparse.ArgumentParser(description='TrackMate Gemini 4 Live onboard voice companion')
    p.add_argument(
        '--mode',
        choices=('wonderecho', 'session', 'test-audio', 'test-wonderecho'),
        default='wonderecho',
        help='wonderecho: wait for hardware wake word; session: start live session immediately.',
    )
    p.add_argument(
        '--greeting',
        default=None,
        help='Optional text prompt to trigger an immediate spoken greeting in session mode.',
    )
    args = p.parse_args()
    cfg = VoiceConfig.from_env()

    if args.mode == 'test-audio':
        asyncio.run(_mode_test_audio(cfg))
    elif args.mode == 'test-wonderecho':
        asyncio.run(_mode_test_wonderecho(cfg))
    elif args.mode == 'session':
        asyncio.run(_mode_session(cfg, args.greeting))
    else:
        asyncio.run(_mode_wonderecho(cfg))


if __name__ == '__main__':
    main()
