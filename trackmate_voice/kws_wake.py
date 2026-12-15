"""Offline local wake-word listener using sherpa-onnx KeywordSpotter.

Streams 16 kHz mono PCM from TrackMate's USB mic (`plughw:2,0`) at $0 cloud cost
until one of the configured wake phrases (default: "Hello Mate", "Hello TrackMate")
is detected, then cleanly releases ALSA before handing the mic to Gemini 4 Live.
"""

from __future__ import annotations

import asyncio
import logging
import os
import tempfile
from pathlib import Path
from typing import Iterable

from .audio import CAPTURE_RATE, capture_mic_chunks, rms_level

log = logging.getLogger('trackmate-voice.kws')


def format_keyword_label(phrase: str) -> str:
    """Format an underscore-delimited @LABEL safe for sherpa-onnx keywords.txt."""
    cleaned = '_'.join(phrase.strip().upper().split())
    return ''.join(ch for ch in cleaned if ch.isalnum() or ch == '_') or 'WAKE'


def build_keywords_lines(phrases: Iterable[str], bpe_model_path: str) -> list[str]:
    """Encode plain-English wake phrases into sherpa-onnx BPE keyword lines."""
    import sentencepiece as spm

    sp = spm.SentencePieceProcessor(model_file=bpe_model_path)
    lines: list[str] = []
    for raw in phrases:
        phrase = ' '.join(raw.strip().split())
        if not phrase:
            continue
        pieces = sp.encode(phrase.upper(), out_type=str)
        if not pieces:
            continue
        label = format_keyword_label(phrase)
        lines.append(f'{" ".join(pieces)} @{label}')
    return lines


class KwsWakeDetector:
    """Reusable sherpa-onnx KeywordSpotter loaded once at service startup."""

    def __init__(
        self,
        model_dir: str,
        phrases: Iterable[str],
        keywords_score: float = 1.5,
        keywords_threshold: float = 0.25,
        num_threads: int = 2,
    ) -> None:
        import sherpa_onnx

        mdir = Path(model_dir)
        bpe_model = mdir / 'bpe.model'
        tokens = mdir / 'tokens.txt'
        # Prefer full fp32 ONNX for better wake accuracy on soft/accented speech (RTF ~0.056 on Pi 5);
        # fall back to int8 if fp32 files are absent.
        encoder = mdir / 'encoder-epoch-12-avg-2-chunk-16-left-64.onnx'
        decoder = mdir / 'decoder-epoch-12-avg-2-chunk-16-left-64.onnx'
        joiner = mdir / 'joiner-epoch-12-avg-2-chunk-16-left-64.onnx'
        if not encoder.is_file():
            encoder = mdir / 'encoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx'
            decoder = mdir / 'decoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx'
            joiner = mdir / 'joiner-epoch-12-avg-2-chunk-16-left-64.int8.onnx'

        for p in (bpe_model, tokens, encoder, decoder, joiner):
            if not p.is_file():
                raise FileNotFoundError(f'Missing sherpa-onnx KWS model file: {p}')

        lines = build_keywords_lines(phrases, str(bpe_model))
        if not lines:
            raise ValueError('At least one wake phrase is required')

        self._tmp_kw = tempfile.NamedTemporaryFile(
            mode='w', suffix='.keywords.txt', encoding='utf-8', delete=False
        )
        try:
            self._tmp_kw.write('\n'.join(lines) + '\n')
            self._tmp_kw.flush()
            self._tmp_kw.close()
            self._kws = sherpa_onnx.KeywordSpotter(
                tokens=str(tokens),
                encoder=str(encoder),
                decoder=str(decoder),
                joiner=str(joiner),
                num_threads=num_threads,
                keywords_file=self._tmp_kw.name,
                keywords_score=keywords_score,
                keywords_threshold=keywords_threshold,
            )
        finally:
            if os.path.exists(self._tmp_kw.name):
                os.unlink(self._tmp_kw.name)

        self.phrases = list(phrases)
        log.info(
            'Offline KWS ready (phrases=%s, score=%.2f, threshold=%.2f)',
            self.phrases,
            keywords_score,
            keywords_threshold,
        )

    def create_stream(self):
        return self._kws.create_stream()

    def reset_stream(self, stream) -> None:
        self._kws.reset_stream(stream)

    def process_pcm16(self, stream, pcm16: bytes) -> str:
        """Feed 16 kHz S16_LE mono PCM bytes; returns matched keyword or empty string."""
        import numpy as np

        samples = np.frombuffer(pcm16, dtype=np.int16).astype(np.float32) / 32768.0
        stream.accept_waveform(CAPTURE_RATE, samples)
        while self._kws.is_ready(stream):
            self._kws.decode_stream(stream)
            result = self._kws.get_result(stream)
            if result:
                self._kws.reset_stream(stream)
                return str(result).strip()
        return ''


async def wait_for_kws_wakeup(
    detector: KwsWakeDetector,
    capture_device: str = 'plughw:2,0',
    cancel_event: asyncio.Event | None = None,
) -> str:
    """Listen offline on ALSA mic until a wake phrase matches, then release ALSA.

    Periodically resets the Zipformer KWS stream during quiet pauses every ~60s
    so long idle periods never drift decoder state without clipping mid-phrase.
    """
    log.info(
        'Listening offline for %s on %s...',
        ', '.join(detector.phrases),
        capture_device,
    )
    stream = detector.create_stream()
    stop_event = cancel_event or asyncio.Event()
    matched = ''

    noise_floor = 0.03
    quiet_chunks = 0
    chunks_since_reset = 0

    async for chunk in capture_mic_chunks(device=capture_device, stop_event=stop_event):
        if stop_event.is_set():
            break
        level = rms_level(chunk)
        if level < noise_floor * 1.8:
            noise_floor = max(0.005, noise_floor * 0.94 + level * 0.06)

        if level <= noise_floor * 1.35:
            quiet_chunks += 1
        else:
            quiet_chunks = 0

        hit = await asyncio.to_thread(detector.process_pcm16, stream, chunk)
        chunks_since_reset += 1

        if hit:
            matched = hit
            stop_event.set()
            break

        # Gentle reset after >= 60s on a 2.0s quiet pause (never clips mid-phrase).
        if (chunks_since_reset >= 600 and quiet_chunks >= 20) or chunks_since_reset >= 1800:
            await asyncio.to_thread(detector.reset_stream, stream)
            chunks_since_reset = 0
            quiet_chunks = 0

    # Give ALSA a brief moment after arecord exits before opening live capture.
    await asyncio.sleep(0.08)
    return matched
