"""Runtime configuration loaded from environment variables and 0600 secret files.

Secrets (GEMINI_API_KEY, TRACKMATE_API_TOKEN) are read from env or chmod-600
files outside Git and are NEVER logged or printed.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, '').strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, '').strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _read_secret(env_var: str, file_env_var: str, default_path: str) -> str:
    direct = os.environ.get(env_var, '').strip()
    if direct:
        return direct
    path = os.environ.get(file_env_var, default_path).strip()
    if path and os.path.isfile(path):
        try:
            with open(path, 'r', encoding='utf-8') as f:
                return f.read().strip()
        except OSError:
            return ''
    return ''


@dataclass(frozen=True)
class VoiceConfig:
    gemini_api_key: str
    gemini_model: str = 'gemini-4-live'
    voice_name: str = 'Leda'
    speech_language: str = 'en-US'
    input_languages: tuple[str, ...] = ('en-SG', 'en-US')
    bridge_url: str = 'http://127.0.0.1:8090'
    bridge_token: str = ''
    camera_snapshot_url: str = (
        'http://127.0.0.1:8080/snapshot?topic=/ascamera/camera_publisher/rgb0/image'
    )
    alsa_capture_device: str = 'plughw:2,0'
    alsa_playback_device: str = 'plughw:2,0'
    wonderecho_port: str = '/dev/wonderecho'
    wonderecho_baud: int = 115200
    kws_model_dir: str = (
        '/home/pi/trackmate-voice/models/sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01'
    )
    vad_model_path: str = '/home/pi/trackmate-voice/models/silero_vad.onnx'
    asr_model_dir: str = (
        '/home/pi/trackmate-voice/models/sherpa-onnx-moonshine-base-en-int8'
    )
    vad_threshold: float = 0.25
    vad_min_silence_sec: float = 0.35
    vad_log_transcripts: bool = False
    wake_words: tuple[str, ...] = (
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
    kws_score: float = 2.0
    kws_threshold: float = 0.15
    idle_timeout_sec: float = 45.0
    live_silence_duration_ms: int = 1800
    echo_tail_ms: int = 400
    full_duplex: bool = False
    speaker_volume_pct: int = 80
    default_location: str = ''
    enable_google_search: bool = False
    chess_default_elo: int = 1400
    stockfish_path: str = ''

    @classmethod
    def from_env(cls) -> 'VoiceConfig':
        return cls(
            gemini_api_key=_read_secret(
                'GEMINI_API_KEY',
                'GEMINI_API_KEY_FILE',
                '/etc/trackmate/gemini_api_key',
            ),
            gemini_model=os.environ.get('TRACKMATE_VOICE_MODEL', 'gemini-4-live').strip(),
            voice_name=os.environ.get('TRACKMATE_VOICE_NAME', 'Leda').strip(),
            speech_language=os.environ.get('TRACKMATE_SPEECH_LANGUAGE', 'en-US').strip() or 'en-US',
            input_languages=tuple(
                lang.strip()
                for lang in os.environ.get('TRACKMATE_INPUT_LANGUAGES', 'en-SG,en-US').split(',')
                if lang.strip()
            )
            or ('en-SG', 'en-US'),
            bridge_url=os.environ.get('TRACKMATE_BRIDGE_URL', 'http://127.0.0.1:8090').rstrip('/'),
            bridge_token=_read_secret(
                'TRACKMATE_API_TOKEN',
                'TRACKMATE_API_TOKEN_FILE',
                '/etc/trackmate/bridge_token',
            ),
            camera_snapshot_url=os.environ.get(
                'TRACKMATE_CAMERA_SNAPSHOT_URL',
                'http://127.0.0.1:8080/snapshot?topic=/ascamera/camera_publisher/rgb0/image',
            ).strip(),
            alsa_capture_device=os.environ.get('TRACKMATE_ALSA_CAPTURE', 'plughw:2,0').strip(),
            alsa_playback_device=os.environ.get('TRACKMATE_ALSA_PLAYBACK', 'plughw:2,0').strip(),
            wonderecho_port=os.environ.get('TRACKMATE_WONDERECHO_PORT', '/dev/wonderecho').strip(),
            wonderecho_baud=_env_int('TRACKMATE_WONDERECHO_BAUD', 115200),
            kws_model_dir=os.environ.get(
                'TRACKMATE_KWS_MODEL_DIR',
                '/home/pi/trackmate-voice/models/sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01',
            ).strip(),
            vad_model_path=os.environ.get(
                'TRACKMATE_VAD_MODEL_PATH',
                '/home/pi/trackmate-voice/models/silero_vad.onnx',
            ).strip(),
            asr_model_dir=os.environ.get(
                'TRACKMATE_ASR_MODEL_DIR',
                '/home/pi/trackmate-voice/models/sherpa-onnx-moonshine-base-en-int8',
            ).strip(),
            vad_threshold=_env_float('TRACKMATE_VAD_THRESHOLD', 0.25),
            vad_min_silence_sec=_env_float('TRACKMATE_VAD_MIN_SILENCE_SEC', 0.35),
            vad_log_transcripts=os.environ.get('TRACKMATE_VAD_LOG_TRANSCRIPTS', '').lower()
            in ('1', 'true', 'yes'),
            wake_words=tuple(
                w.strip()
                for w in os.environ.get(
                    'TRACKMATE_WAKE_WORDS',
                    'HELLO MATE,HEY MATE,HALLO MATE,HELLO TRACKMATE,HELLO TRACK MATE,HEY TRACKMATE,HEY TRACK MATE,HI TRACKMATE,HI TRACK MATE,OK TRACKMATE,OKAY TRACKMATE',
                ).split(',')
                if w.strip()
            ),
            kws_score=_env_float('TRACKMATE_KWS_SCORE', 2.0),
            kws_threshold=_env_float('TRACKMATE_KWS_THRESHOLD', 0.15),
            idle_timeout_sec=_env_float('TRACKMATE_VOICE_IDLE_SEC', 45.0),
            live_silence_duration_ms=_env_int('TRACKMATE_LIVE_SILENCE_MS', 1800),
            echo_tail_ms=_env_int('TRACKMATE_ECHO_TAIL_MS', 400),
            full_duplex=os.environ.get('TRACKMATE_FULL_DUPLEX', '').lower() in ('1', 'true', 'yes'),
            speaker_volume_pct=max(0, min(100, _env_int('TRACKMATE_SPEAKER_VOLUME', 80))),
            default_location=os.environ.get('TRACKMATE_DEFAULT_LOCATION', '').strip(),
            enable_google_search=os.environ.get('TRACKMATE_ENABLE_GOOGLE_SEARCH', '').lower()
            in ('1', 'true', 'yes'),
            chess_default_elo=max(400, min(2850, _env_int('TRACKMATE_CHESS_ELO', 1400))),
            stockfish_path=os.environ.get('TRACKMATE_STOCKFISH_PATH', '').strip(),
        )
