"""Offline wake-word listener using Silero VAD + local Moonshine ASR (sherpa-onnx).

Streams 16 kHz mono PCM from TrackMate's USB mic (`plughw:2,0`) at $0 cloud cost:
- Idle / silence: only Silero VAD runs (~2-3% Pi 5 CPU).
- Speech bursts: local Moonshine English ASR transcribes the short utterance in
  ~100-250 ms and checks for a configured wake phrase (e.g. "Hello Mate" /
  "Hello TrackMate"), then cleanly releases ALSA before handing the mic to
  Gemini 4 Live.

Zero cloud API keys, zero accounts, zero model expiration.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections import deque
from pathlib import Path
from typing import Iterable

from .audio import CAPTURE_RATE, capture_mic_chunks

log = logging.getLogger('trackmate-voice.vad_asr')

VAD_WINDOW_SAMPLES = 512  # 32 ms @ 16 kHz (required by Silero VAD)
PRE_ROLL_SAMPLES = int(0.25 * CAPTURE_RATE)  # 250 ms real pre-roll (prevents clipping "Hel-")
POST_ROLL_SAMPLES = int(0.20 * CAPTURE_RATE)  # 200 ms real post-roll (prevents clipping "-te")
RING_BUFFER_SAMPLES = int(8.0 * CAPTURE_RATE)  # 8 s rolling audio history (~512 KB)
RING_BUFFER_FRAMES = RING_BUFFER_SAMPLES // VAD_WINDOW_SAMPLES  # 250 frames @ 32 ms


def extract_padded_segment(
    ring_audio,
    ring_start_sample: int,
    seg_start_sample: int,
    seg_samples,
    pre_roll: int = PRE_ROLL_SAMPLES,
    post_roll: int = POST_ROLL_SAMPLES,
):
    """Slice real pre/post-roll audio around a Silero VAD segment from the rolling buffer.

    Falls back to `seg_samples` if the segment indices fall outside the ring window.
    """
    seg_len = len(seg_samples)
    if seg_len == 0 or len(ring_audio) == 0:
        return seg_samples
    ring_end_sample = ring_start_sample + len(ring_audio)
    want_start = max(ring_start_sample, seg_start_sample - pre_roll)
    want_end = min(ring_end_sample, seg_start_sample + seg_len + post_roll)
    if want_start >= want_end or seg_start_sample < ring_start_sample or seg_start_sample >= ring_end_sample:
        return seg_samples
    rel_start = want_start - ring_start_sample
    rel_end = want_end - ring_start_sample
    return ring_audio[rel_start:rel_end]

DEFAULT_VAD_WAKE_PHRASES: tuple[str, ...] = (
    'HELLO MATE',
    'HEY MATE',
    'HALLO MATE',
    'HELLO TRACKMATE',
    'HELLO TRACK MATE',
    'HEY TRACKMATE',
    'HEY TRACK MATE',
    'HI TRACKMATE',
    'HI TRACK MATE',
    'OK TRACKMATE',
    'OKAY TRACKMATE',
)


def normalize_transcript(text: str) -> str:
    """Lowercase and collapse punctuation/whitespace for robust wake matching."""
    cleaned = re.sub(r"[^a-z0-9\s]", ' ', (text or '').lower())
    return ' '.join(cleaned.split())


def format_wake_label(phrase: str) -> str:
    cleaned = '_'.join(normalize_transcript(phrase).upper().split())
    return cleaned or 'WAKE'


def match_wake_phrase(transcript: str, phrases: Iterable[str]) -> str:
    """Return canonical wake label if transcript contains a configured phrase on word boundaries.

    Never matches bare single-word fragments unless explicitly configured; requires
    whole-word boundaries so normal conversation words do not false-trigger.
    """
    norm_text = normalize_transcript(transcript)
    if not norm_text:
        return ''
    padded_text = f' {norm_text} '
    # Also test a compact form where "track mate" matches "trackmate" seamlessly
    compact_text = f" {norm_text.replace('track mate', 'trackmate')} "

    for raw in phrases:
        norm_phrase = normalize_transcript(raw)
        if not norm_phrase:
            continue
        target = f' {norm_phrase} '
        if target in padded_text:
            return format_wake_label(raw)
        compact_phrase = f" {norm_phrase.replace('track mate', 'trackmate')} "
        if compact_phrase in compact_text:
            return format_wake_label(raw)
    return ''


def _pick_file(base: Path, candidates: tuple[str, ...]) -> Path:
    for name in candidates:
        p = base / name
        if p.is_file():
            return p
    raise FileNotFoundError(
        f'Missing Moonshine model file in {base}; expected one of: {", ".join(candidates)}'
    )


class VadAsrWakeDetector:
    """Reusable Silero VAD config + Moonshine OfflineRecognizer loaded once at startup."""

    def __init__(
        self,
        vad_model_path: str,
        asr_model_dir: str,
        phrases: Iterable[str] = DEFAULT_VAD_WAKE_PHRASES,
        vad_threshold: float = 0.25,
        min_silence_sec: float = 0.35,
        min_speech_sec: float = 0.20,
        max_speech_sec: float = 4.0,
        num_threads: int = 2,
        log_transcripts: bool = False,
    ) -> None:
        import sherpa_onnx

        vad_path = Path(vad_model_path)
        if not vad_path.is_file():
            raise FileNotFoundError(f'Missing Silero VAD model file: {vad_path}')

        mdir = Path(asr_model_dir)
        preprocessor = _pick_file(mdir, ('preprocess.onnx',))
        encoder = _pick_file(mdir, ('encode.int8.onnx', 'encode.onnx'))
        uncached = _pick_file(mdir, ('uncached_decode.int8.onnx', 'uncached_decode.onnx'))
        cached = _pick_file(mdir, ('cached_decode.int8.onnx', 'cached_decode.onnx'))
        tokens = _pick_file(mdir, ('tokens.txt',))

        self.phrases = [p.strip() for p in phrases if p.strip()]
        if not self.phrases:
            raise ValueError('At least one wake phrase is required')

        self.vad_model_path = str(vad_path)
        self.vad_threshold = float(vad_threshold)
        self.min_silence_sec = float(min_silence_sec)
        self.min_speech_sec = float(min_speech_sec)
        self.max_speech_sec = float(max_speech_sec)
        self.log_transcripts = bool(log_transcripts)

        self._recognizer = sherpa_onnx.OfflineRecognizer.from_moonshine(
            preprocessor=str(preprocessor),
            encoder=str(encoder),
            uncached_decoder=str(uncached),
            cached_decoder=str(cached),
            tokens=str(tokens),
            num_threads=num_threads,
            decoding_method='greedy_search',
            provider='cpu',
        )
        log.info(
            'Silero VAD + Moonshine ASR wake ready (phrases=%d, vad_thresh=%.2f, asr=%s)',
            len(self.phrases),
            self.vad_threshold,
            mdir.name,
        )

    def create_vad(self):
        """Create a fresh Silero VoiceActivityDetector instance for a listening cycle."""
        import sherpa_onnx

        vad_cfg = sherpa_onnx.VadModelConfig()
        vad_cfg.silero_vad.model = self.vad_model_path
        vad_cfg.silero_vad.threshold = self.vad_threshold
        vad_cfg.silero_vad.min_silence_duration = self.min_silence_sec
        vad_cfg.silero_vad.min_speech_duration = self.min_speech_sec
        vad_cfg.silero_vad.max_speech_duration = self.max_speech_sec
        vad_cfg.silero_vad.window_size = VAD_WINDOW_SAMPLES
        vad_cfg.sample_rate = CAPTURE_RATE
        vad_cfg.num_threads = 1
        vad_cfg.provider = 'cpu'
        return sherpa_onnx.VoiceActivityDetector(vad_cfg, buffer_size_in_seconds=12.0)

    def transcribe_samples(self, samples) -> tuple[str, float]:
        """Run local Moonshine ASR on 16 kHz float32 samples; returns (text, elapsed_sec)."""
        t0 = time.monotonic()
        stream = self._recognizer.create_stream()
        stream.accept_waveform(CAPTURE_RATE, samples)
        self._recognizer.decode_stream(stream)
        text = str(stream.result.text or '').strip()
        return text, time.monotonic() - t0


async def wait_for_vad_asr_wakeup(
    detector: VadAsrWakeDetector,
    capture_device: str = 'plughw:2,0',
    cancel_event: asyncio.Event | None = None,
) -> str:
    """Listen offline with Silero VAD; run Moonshine ASR on speech bursts until wake matches."""
    import numpy as np

    log.info(
        'Listening offline (Silero VAD + Moonshine ASR) on %s...',
        capture_device,
    )
    vad = detector.create_vad()
    stop_event = cancel_event or asyncio.Event()
    matched = ''
    pending_buf = np.empty(0, dtype=np.float32)
    ring_frames: deque[np.ndarray] = deque()
    ring_start_sample = 0

    async for chunk in capture_mic_chunks(device=capture_device, stop_event=stop_event):
        if stop_event.is_set():
            break

        samples = np.frombuffer(chunk, dtype=np.int16).astype(np.float32) / 32768.0
        if pending_buf.size:
            pending_buf = np.concatenate((pending_buf, samples))
        else:
            pending_buf = samples

        while pending_buf.size >= VAD_WINDOW_SAMPLES:
            frame = pending_buf[:VAD_WINDOW_SAMPLES].copy()
            pending_buf = pending_buf[VAD_WINDOW_SAMPLES:]
            vad.accept_waveform(frame)
            ring_frames.append(frame)
            if len(ring_frames) > RING_BUFFER_FRAMES:
                ring_frames.popleft()
                ring_start_sample += VAD_WINDOW_SAMPLES

        # Drain any completed speech segments from Silero VAD
        if not vad.empty():
            ring_audio = np.concatenate(tuple(ring_frames)) if ring_frames else np.empty(0, dtype=np.float32)
        while not vad.empty():
            seg = vad.front
            vad.pop()
            raw_seg = np.asarray(seg.samples, dtype=np.float32)
            raw_dur = len(raw_seg) / float(CAPTURE_RATE)
            if raw_dur < detector.min_speech_sec:
                continue

            seg_samples = extract_padded_segment(
                ring_audio,
                ring_start_sample,
                int(seg.start),
                raw_seg,
            )
            dur_sec = len(seg_samples) / float(CAPTURE_RATE)

            text, infer_sec = await asyncio.to_thread(detector.transcribe_samples, seg_samples)
            hit = match_wake_phrase(text, detector.phrases)
            if detector.log_transcripts:
                log.info(
                    '[VAD-ASR] speech=%.2fs infer=%.0fms text=%r match=%s',
                    dur_sec,
                    infer_sec * 1000.0,
                    text,
                    hit or '-',
                )
            elif hit:
                log.info(
                    '[VAD-ASR] matched=%s (speech=%.2fs infer=%.0fms)',
                    hit,
                    dur_sec,
                    infer_sec * 1000.0,
                )
            else:
                log.debug(
                    '[VAD-ASR] non-wake speech=%.2fs infer=%.0fms',
                    dur_sec,
                    infer_sec * 1000.0,
                )

            if hit:
                matched = hit
                stop_event.set()
                break

        if matched:
            break

    # Give ALSA a brief moment after arecord exits before opening live capture.
    await asyncio.sleep(0.08)
    return matched
