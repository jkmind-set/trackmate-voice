"""CLI entrypoint for TrackMate onboard voice companion."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import logging
import os
import subprocess
import threading

from .audio import (
    ALARM_CHIME_PCM,
    CAPTURE_RATE,
    PLAYBACK_RATE,
    WAKE_CHIME_PCM,
    capture_mic_chunks,
    play_one_shot_pcm,
    rms_level,
)
from .bridge import TrackMateBridge
from .chess_arbiter import ChessArbiterManager
from .companion import ActiveTimer, TimerManager
from .config import VoiceConfig
from .kws_wake import KwsWakeDetector, wait_for_kws_wakeup
from .live_session import run_live_session
from .pte_drill import PteDrillManager
from .shows import ShowManager
from .vad_asr_wake import VadAsrWakeDetector, wait_for_vad_asr_wakeup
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


def _make_timer_manager(cfg: VoiceConfig) -> TimerManager:
    holder: list[TimerManager] = []

    async def on_timer_fire(entry: ActiveTimer) -> None:
        log.info('Ringing alarm chime on %s for timer "%s"', cfg.alsa_playback_device, entry.label)
        speaker = holder[0].active_speaker if holder else None
        if speaker is not None:
            await speaker.write_pcm(ALARM_CHIME_PCM)
        else:
            await play_one_shot_pcm(cfg.alsa_playback_device, ALARM_CHIME_PCM)

    mgr = TimerManager(on_fire=on_timer_fire)
    holder.append(mgr)
    return mgr


async def _mode_session(cfg: VoiceConfig, greeting: str | None) -> None:
    _set_speaker_volume(cfg.alsa_playback_device, cfg.speaker_volume_pct)
    bridge = TrackMateBridge(
        bridge_url=cfg.bridge_url,
        api_token=cfg.bridge_token,
        camera_snapshot_url=cfg.camera_snapshot_url,
    )
    timers = _make_timer_manager(cfg)
    pte_drill = PteDrillManager()
    chess_arbiter = ChessArbiterManager(
        default_elo=cfg.chess_default_elo,
        stockfish_path=cfg.stockfish_path,
    )
    show_manager = ShowManager(bridge)
    try:
        await run_live_session(
            cfg,
            bridge,
            play_chimes=True,
            greeting_text=greeting,
            timer_manager=timers,
            pte_drill=pte_drill,
            chess_arbiter=chess_arbiter,
            show_manager=show_manager,
        )
    finally:
        show_manager.stop_show(turn_off_leds=False)
        chess_arbiter.close_engine()


async def _race_local_and_wonderecho(cfg: VoiceConfig, local_coro_factory) -> str:
    """Race a local ALSA wake listener against WonderEchoPro hardware serial wake."""
    local_cancel = asyncio.Event()
    we_stop = threading.Event()

    tasks: list[asyncio.Task[str]] = [
        asyncio.create_task(local_coro_factory(local_cancel), name='local_wake')
    ]

    if os.path.exists(cfg.wonderecho_port) or os.path.exists('/dev/ttyUSB1'):
        async def run_we() -> str:
            try:
                evt = await wait_for_wakeup(cfg.wonderecho_port, cfg.wonderecho_baud, stop_flag=we_stop)
                return 'WONDERECHO' if evt is not None else ''
            except Exception as exc:
                log.warning('WonderEcho fallback unavailable: %s', exc)
                # Stay pending until local wake completes rather than prematurely ending race.
                while not we_stop.is_set():
                    await asyncio.sleep(0.5)
                return ''

        tasks.append(asyncio.create_task(run_we(), name='wonderecho'))

    done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    local_cancel.set()
    we_stop.set()

    matched = ''
    for t in done:
        with contextlib.suppress(Exception):
            res = t.result()
            if res:
                matched = res

    for t in pending:
        with contextlib.suppress(asyncio.TimeoutError, asyncio.CancelledError, Exception):
            await asyncio.wait_for(t, timeout=2.0)

    return matched


async def _wait_for_hybrid_wakeup(cfg: VoiceConfig, detector: KwsWakeDetector) -> str:
    """Race local sherpa-onnx KWS ('Hello Mate') with WonderEchoPro ('Hello Hiwonder')."""
    return await _race_local_and_wonderecho(
        cfg,
        lambda cancel: wait_for_kws_wakeup(detector, cfg.alsa_capture_device, cancel_event=cancel),
    )


async def _wait_for_vad_asr_hybrid_wakeup(cfg: VoiceConfig, detector: VadAsrWakeDetector) -> str:
    """Race Silero VAD + Moonshine ASR ('Hello Mate') with WonderEchoPro ('Hello Hiwonder')."""
    return await _race_local_and_wonderecho(
        cfg,
        lambda cancel: wait_for_vad_asr_wakeup(detector, cfg.alsa_capture_device, cancel_event=cancel),
    )


async def _mode_vad_asr(cfg: VoiceConfig) -> None:
    _set_speaker_volume(cfg.alsa_playback_device, cfg.speaker_volume_pct)
    bridge = TrackMateBridge(
        bridge_url=cfg.bridge_url,
        api_token=cfg.bridge_token,
        camera_snapshot_url=cfg.camera_snapshot_url,
    )
    timers = _make_timer_manager(cfg)
    pte_drill = PteDrillManager()
    chess_arbiter = ChessArbiterManager(
        default_elo=cfg.chess_default_elo,
        stockfish_path=cfg.stockfish_path,
    )
    show_manager = ShowManager(bridge)
    detector = VadAsrWakeDetector(
        vad_model_path=cfg.vad_model_path,
        asr_model_dir=cfg.asr_model_dir,
        phrases=cfg.wake_words,
        vad_threshold=cfg.vad_threshold,
        min_silence_sec=cfg.vad_min_silence_sec,
        log_transcripts=cfg.vad_log_transcripts,
    )
    try:
        while True:
            try:
                matched = await _wait_for_vad_asr_hybrid_wakeup(cfg, detector)
                if not matched:
                    await asyncio.sleep(0.5)
                    continue
                log.info('Wake word detected (%s)! Starting Gemini Live session...', matched)
                await run_live_session(
                    cfg,
                    bridge,
                    play_chimes=True,
                    timer_manager=timers,
                    local_transcriber=detector.transcribe_samples,
                    pte_drill=pte_drill,
                    chess_arbiter=chess_arbiter,
                    show_manager=show_manager,
                )
            except KeyboardInterrupt:
                break
            except Exception as exc:
                log.error('VAD-ASR voice loop error: %s', exc)
                await asyncio.sleep(3.0)
    finally:
        show_manager.stop_show(turn_off_leds=False)
        chess_arbiter.close_engine()


async def _mode_test_vad_asr(cfg: VoiceConfig) -> None:
    detector = VadAsrWakeDetector(
        vad_model_path=cfg.vad_model_path,
        asr_model_dir=cfg.asr_model_dir,
        phrases=cfg.wake_words,
        vad_threshold=cfg.vad_threshold,
        min_silence_sec=cfg.vad_min_silence_sec,
        log_transcripts=True,
    )
    log.info('Say one of %s (Ctrl+C to exit)...', cfg.wake_words)
    while True:
        matched = await wait_for_vad_asr_wakeup(detector, cfg.alsa_capture_device)
        if matched:
            log.info('>>> VAD-ASR MATCHED: %s <<<', matched)


async def _mode_kws(cfg: VoiceConfig) -> None:
    _set_speaker_volume(cfg.alsa_playback_device, cfg.speaker_volume_pct)
    bridge = TrackMateBridge(
        bridge_url=cfg.bridge_url,
        api_token=cfg.bridge_token,
        camera_snapshot_url=cfg.camera_snapshot_url,
    )
    timers = _make_timer_manager(cfg)
    pte_drill = PteDrillManager()
    chess_arbiter = ChessArbiterManager(
        default_elo=cfg.chess_default_elo,
        stockfish_path=cfg.stockfish_path,
    )
    show_manager = ShowManager(bridge)
    detector = KwsWakeDetector(
        model_dir=cfg.kws_model_dir,
        phrases=cfg.wake_words,
        keywords_score=cfg.kws_score,
        keywords_threshold=cfg.kws_threshold,
    )
    try:
        while True:
            try:
                matched = await _wait_for_hybrid_wakeup(cfg, detector)
                if not matched:
                    await asyncio.sleep(0.5)
                    continue
                log.info('Wake word detected (%s)! Starting Gemini Live session...', matched)
                await run_live_session(
                    cfg,
                    bridge,
                    play_chimes=True,
                    timer_manager=timers,
                    pte_drill=pte_drill,
                    chess_arbiter=chess_arbiter,
                    show_manager=show_manager,
                )
            except KeyboardInterrupt:
                break
            except Exception as exc:
                log.error('KWS voice loop error: %s', exc)
                await asyncio.sleep(3.0)
    finally:
        show_manager.stop_show(turn_off_leds=False)
        chess_arbiter.close_engine()


async def _mode_test_kws(cfg: VoiceConfig) -> None:
    detector = KwsWakeDetector(
        model_dir=cfg.kws_model_dir,
        phrases=cfg.wake_words,
        keywords_score=cfg.kws_score,
        keywords_threshold=cfg.kws_threshold,
    )
    log.info('Say one of %s (Ctrl+C to exit)...', cfg.wake_words)
    while True:
        matched = await wait_for_kws_wakeup(detector, cfg.alsa_capture_device)
        if matched:
            log.info('>>> KWS MATCHED: %s <<<', matched)


async def _mode_wonderecho(cfg: VoiceConfig) -> None:
    _set_speaker_volume(cfg.alsa_playback_device, cfg.speaker_volume_pct)
    bridge = TrackMateBridge(
        bridge_url=cfg.bridge_url,
        api_token=cfg.bridge_token,
        camera_snapshot_url=cfg.camera_snapshot_url,
    )
    timers = _make_timer_manager(cfg)
    pte_drill = PteDrillManager()
    chess_arbiter = ChessArbiterManager(
        default_elo=cfg.chess_default_elo,
        stockfish_path=cfg.stockfish_path,
    )
    try:
        while True:
            try:
                await wait_for_wakeup(cfg.wonderecho_port, cfg.wonderecho_baud)
                log.info('Wake word detected! Starting Gemini Live session...')
                await run_live_session(
                    cfg,
                    bridge,
                    play_chimes=True,
                    timer_manager=timers,
                    pte_drill=pte_drill,
                    chess_arbiter=chess_arbiter,
                )
            except KeyboardInterrupt:
                break
            except Exception as exc:
                log.error('Voice loop error: %s', exc)
                await asyncio.sleep(3.0)
    finally:
        chess_arbiter.close_engine()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(levelname)s %(name)s: %(message)s',
    )
    p = argparse.ArgumentParser(description='TrackMate Gemini 4 Live onboard voice companion')
    p.add_argument(
        '--mode',
        choices=(
            'vad-asr',
            'kws',
            'wonderecho',
            'session',
            'test-vad-asr',
            'test-kws',
            'test-audio',
            'test-wonderecho',
        ),
        default='vad-asr',
        help='vad-asr: Silero VAD + Moonshine ASR offline wake (recommended); kws: legacy Zipformer KWS; wonderecho: hardware wake word; session: start immediately.',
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
    elif args.mode == 'test-vad-asr':
        asyncio.run(_mode_test_vad_asr(cfg))
    elif args.mode == 'test-kws':
        asyncio.run(_mode_test_kws(cfg))
    elif args.mode == 'session':
        asyncio.run(_mode_session(cfg, args.greeting))
    elif args.mode == 'wonderecho':
        asyncio.run(_mode_wonderecho(cfg))
    elif args.mode == 'kws':
        asyncio.run(_mode_kws(cfg))
    else:
        asyncio.run(_mode_vad_asr(cfg))


if __name__ == '__main__':
    main()
