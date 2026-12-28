"""Voice-triggered light & dance show manager for TrackMate.

Delegates execution to `/usr/local/bin/trackmate-show` in a managed background
subprocess so Gemini Live can reply immediately while the show runs, and can
cancel it cleanly on `stop_show` or `stop_robot`.

Safety:
  - Lights-only by default (`dance=False`) — tracks never move unless requested.
  - When `dance=True`, enforces fail-closed charger, high-voltage float (>= 8200 mV),
    battery, and Nav2 checks via TrackMateBridge before allowing motion.
"""

from __future__ import annotations

import logging
import os
import re
import signal
import subprocess
import threading
from typing import Any, Callable

log = logging.getLogger('trackmate-voice.shows')

DEFAULT_SHOW_BIN = '/usr/local/bin/trackmate-show'
HIGH_VOLTAGE_FLOAT_MV = 8200
MIN_MOTION_BATTERY_PCT = 20

SHOW_CATALOG: list[dict[str, Any]] = [
    {'id': 'christmas', 'name': 'Christmas', 'supports_dance': True, 'summary': 'Full Jingle Bells melody with red, green, and gold lights'},
    {'id': 'birthday', 'name': 'Birthday', 'supports_dance': True, 'summary': 'Happy Birthday melody with rainbow candle lights'},
    {'id': 'police', 'name': 'Police', 'supports_dance': False, 'summary': 'Red and blue emergency strobe lights with siren'},
    {'id': 'radar', 'name': 'Radar', 'supports_dance': False, 'summary': 'Interactive LiDAR kids proximity force-field'},
    {'id': 'fireworks', 'name': 'Fireworks', 'supports_dance': True, 'summary': 'Rising launch glow, white bursts, and crackling neon sparks'},
    {'id': 'redlight', 'name': 'Red Light Green Light', 'supports_dance': False, 'summary': 'Interactive freeze game using LiDAR movement detection'},
    {'id': 'rainbow', 'name': 'Rainbow', 'supports_dance': True, 'summary': 'Smooth flowing rainbow color chase with Twinkle Twinkle'},
    {'id': 'disco', 'name': 'Disco', 'supports_dance': True, 'summary': 'Fast neon party strobes with Ode to Joy'},
    {'id': 'breathing', 'name': 'Breathing', 'supports_dance': False, 'summary': 'Calm slow ambient breathing glow'},
    {'id': 'morse', 'name': 'Morse', 'supports_dance': False, 'summary': 'Flashes a custom word or SOS in Morse code'},
]

_SHOW_BY_ID = {s['id']: s for s in SHOW_CATALOG}

_SHOW_ALIASES: dict[str, str] = {
    'christmas': 'christmas',
    'xmas': 'christmas',
    'jingle': 'christmas',
    'jingle bells': 'christmas',
    'holiday': 'christmas',
    'festive': 'christmas',
    'birthday': 'birthday',
    'happy birthday': 'birthday',
    'birthday song': 'birthday',
    'twinkle': 'rainbow',
    'twinkle twinkle': 'rainbow',
    'ode to joy': 'disco',
    'police': 'police',
    'police lights': 'police',
    'police strobe': 'police',
    'cop': 'police',
    'siren': 'police',
    'emergency': 'police',
    'radar': 'radar',
    'kids radar': 'radar',
    'lidar radar': 'radar',
    'force field': 'radar',
    'forcefield': 'radar',
    'proximity': 'radar',
    'fireworks': 'fireworks',
    'firework': 'fireworks',
    'fireworks finale': 'fireworks',
    'sparkle': 'fireworks',
    'redlight': 'redlight',
    'red light': 'redlight',
    'green light': 'redlight',
    'red light green light': 'redlight',
    'freeze': 'redlight',
    'freeze game': 'redlight',
    'rainbow': 'rainbow',
    'rainbow wave': 'rainbow',
    'rainbow spin': 'rainbow',
    'disco': 'disco',
    'party': 'disco',
    'disco party': 'disco',
    'strobe': 'disco',
    'breathing': 'breathing',
    'breathe': 'breathing',
    'calm': 'breathing',
    'ambient': 'breathing',
    'glow': 'breathing',
    'morse': 'morse',
    'morse code': 'morse',
    'sos': 'morse',
    'off': 'off',
    'lights off': 'off',
    'turn off': 'off',
    'stop': 'off',
}


def resolve_show_name(raw: str) -> str | None:
    """Resolve spoken show names/aliases to a canonical `trackmate-show` ID."""
    cleaned = re.sub(r'[^a-z0-9\s]+', ' ', (raw or '').strip().lower())
    cleaned = ' '.join(cleaned.split())
    if not cleaned:
        return None
    # Strip trailing filler words like "show", "mode", "lights", "trick"
    stripped = re.sub(r'\b(show|mode|trick|tricks|game|lights|light)\b', '', cleaned)
    stripped = ' '.join(stripped.split())

    for candidate in (cleaned, stripped):
        if candidate in _SHOW_ALIASES:
            return _SHOW_ALIASES[candidate]
    for alias in sorted(_SHOW_ALIASES, key=len, reverse=True):
        if re.search(rf'\b{re.escape(alias)}\b', cleaned):
            return _SHOW_ALIASES[alias]
    return None


class ShowManager:
    """Manages launching and cleanly stopping TrackMate light & dance shows."""

    def __init__(
        self,
        bridge: Any,
        *,
        show_bin: str = DEFAULT_SHOW_BIN,
        popen_fn: Callable[..., Any] | None = None,
        run_fn: Callable[..., Any] | None = None,
        prefer_bridge: bool | None = None,
    ) -> None:
        self.bridge = bridge
        self.show_bin = show_bin
        self._popen = popen_fn or subprocess.Popen
        self._run = run_fn or subprocess.run
        # Prefer the unified bridge /api/show/* runner in production so shows appear
        # in the mobile app's running-show banner and log to SQLite memory. Keep the
        # subprocess path when tests inject custom popen_fn/run_fn.
        if prefer_bridge is None:
            self._prefer_bridge = (
                popen_fn is None
                and run_fn is None
                and hasattr(bridge, 'start_show')
                and hasattr(bridge, 'stop_show')
            )
        else:
            self._prefer_bridge = bool(prefer_bridge)
        self._lock = threading.Lock()
        self._proc: Any | None = None
        self._active_show: str | None = None

    def list_shows(self) -> dict[str, Any]:
        return {
            'ok': True,
            'default_mode': 'lights_only',
            'shows': list(SHOW_CATALOG),
            'active_show': self.active_show,
        }

    @property
    def active_show(self) -> str | None:
        with self._lock:
            if self._proc is not None and self._proc.poll() is not None:
                self._proc = None
                self._active_show = None
            return self._active_show

    def _terminate_active_locked(self) -> tuple[bool, bool]:
        """Terminate active show process. Returns (was_running, exited_cleanly)."""
        proc = self._proc
        self._proc = None
        self._active_show = None
        if proc is None or proc.poll() is not None:
            return False, False
        exited_cleanly = False
        try:
            pid = getattr(proc, 'pid', None)
            if pid and hasattr(os, 'killpg'):
                try:
                    os.killpg(pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                except Exception:
                    proc.terminate()
            else:
                proc.terminate()
            rc = proc.wait(timeout=3.0)
            exited_cleanly = rc in (0, -signal.SIGTERM, 143, None)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        return True, exited_cleanly

    def stop_show(self, *, turn_off_leds: bool = True) -> dict[str, Any]:
        with self._lock:
            was_running, exited_cleanly = self._terminate_active_locked()

        if self._prefer_bridge and hasattr(self.bridge, 'stop_show'):
            try:
                res = self.bridge.stop_show()
                if isinstance(res, dict) and res.get('ok'):
                    stopped = bool(res.get('stopped')) or was_running
                    return {
                        'ok': True,
                        'was_running': stopped,
                        'message': 'Stopped the show and turned lights off.' if stopped else 'Lights are off.',
                    }
            except Exception as exc:
                log.warning('[SHOW] Bridge stop_show failed, falling back to CLI: %s', exc)

        # show_runner.py turns LEDs off automatically on SIGTERM; only spawn the
        # slower fallback `trackmate-show off` when no show was running (stray LEDs)
        # or if the runner did not exit cleanly.
        if turn_off_leds and (not was_running or not exited_cleanly) and os.path.exists(self.show_bin):
            try:
                self._run(
                    [self.show_bin, 'off'],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=8.0,
                    check=False,
                )
            except Exception as exc:
                log.warning('[SHOW] Cleanup "off" command failed: %s', exc)

        return {
            'ok': True,
            'was_running': was_running,
            'message': 'Stopped the show and turned lights off.' if was_running else 'Lights are off.',
        }

    def start_show(
        self,
        show: str,
        *,
        dance: bool = False,
        unplugged_confirmed: bool = False,
        quiet: bool = False,
        duration: int | float | None = None,
        message: str = '',
    ) -> dict[str, Any]:
        canonical = resolve_show_name(show)
        if not canonical:
            return {
                'ok': False,
                'error': f'Unknown show "{show}". Available shows: {", ".join(s["id"] for s in SHOW_CATALOG)}.',
                'available_shows': [s['id'] for s in SHOW_CATALOG],
            }

        if canonical == 'off':
            return self.stop_show(turn_off_leds=True)

        spec = _SHOW_BY_ID[canonical]

        # Unified bridge /api/show/start path (shares state with mobile app & SQLite memory)
        if self._prefer_bridge and hasattr(self.bridge, 'start_show'):
            try:
                res = self.bridge.start_show(
                    canonical,
                    dance=bool(dance and spec['supports_dance']),
                    tune=not quiet,
                    unplugged_confirmed=unplugged_confirmed,
                )
                if isinstance(res, dict) and res.get('ok'):
                    with self._lock:
                        self._active_show = canonical
                    return {
                        'ok': True,
                        'show': canonical,
                        'name': spec['name'],
                        'dance': bool(res.get('dance', False)),
                        'quiet': bool(quiet),
                        'message': str(res.get('message') or f'Started {spec["name"]}!'),
                    }
                if isinstance(res, dict):
                    err_txt = str(res.get('error') or '')
                    is_legacy_or_down = (
                        res.get('http_status') == 404
                        or err_txt.startswith('Bridge unreachable:')
                    )
                    # Treat ANY explicit bridge refusal as final; never fall through to CLI --dance
                    if not is_legacy_or_down or dance:
                        return {
                            'ok': False,
                            'show': canonical,
                            'blocked_reason': res.get('blocked_reason') or ('bridge_unavailable' if is_legacy_or_down else 'bridge_refused'),
                            'can_confirm_unplugged': bool(res.get('can_confirm_unplugged', False)),
                            'error': err_txt or 'Show blocked by safety guard',
                        }
            except Exception as exc:
                if dance:
                    return {
                        'ok': False,
                        'show': canonical,
                        'blocked_reason': 'bridge_unavailable',
                        'error': f'Cannot verify dance safety (bridge error: {exc})',
                    }
                log.warning('[SHOW] Bridge start_show failed, falling back to CLI: %s', exc)

        if not os.path.exists(self.show_bin):
            return {
                'ok': False,
                'error': f'Show runner not installed at {self.show_bin}.',
            }
        allow_dance = False
        motion_note = ''

        if dance and spec['supports_dance']:
            status = self.bridge.get_status() if self.bridge is not None else None
            if not isinstance(status, dict) or status.get('ok') is False:
                motion_note = 'Could not verify charger state — running lights-only for safety.'
            else:
                charging = status.get('charging')
                charging_source = status.get('charging_source')
                mv = status.get('battery_mv')
                pct = status.get('battery_pct')
                stale = bool(status.get('battery_stale', False))
                nav_state = str(status.get('nav_state') or 'idle').lower()

                float_override_ok = bool(
                    charging is True and charging_source == 'float_rail' and unplugged_confirmed
                )
                if charging is True and not float_override_ok:
                    if charging_source == 'float_rail' and isinstance(mv, (int, float)):
                        motion_note = (
                            f'Battery voltage is {mv / 1000.0:.2f}V, so TrackMate may still be plugged into the charger — '
                            'running lights-only for safety. Tell me you unplugged the cable if you want me to dance.'
                        )
                    else:
                        motion_note = 'TrackMate is plugged into the charger — running lights-only (tracks locked).'
                elif charging is not False and not float_override_ok:
                    motion_note = 'Cannot confirm TrackMate is unplugged — running lights-only for safety.'
                elif stale or not isinstance(mv, (int, float)) or mv <= 0:
                    motion_note = 'Battery telemetry is stale — running lights-only for safety.'
                elif mv >= HIGH_VOLTAGE_FLOAT_MV and not unplugged_confirmed:
                    motion_note = (
                        f'Battery voltage is {mv / 1000.0:.2f}V, so TrackMate may still be plugged into the charger — '
                        'running lights-only for safety. Tell me you unplugged the cable if you want me to dance.'
                    )
                elif isinstance(pct, (int, float)) and pct < MIN_MOTION_BATTERY_PCT:
                    motion_note = f'Battery is low ({int(pct)}%) — running lights-only.'
                elif nav_state not in ('idle', 'stopped', '') or status.get('exploring') or status.get('localizing'):
                    motion_note = f'TrackMate is busy ({nav_state}) — running lights-only.'
                else:
                    allow_dance = True
                    motion_note = 'Lights and LiDAR-guarded dance enabled.'
        elif dance and not spec['supports_dance']:
            motion_note = f'{spec["name"]} is a stationary lights/sensor show.'

        cmd = [self.show_bin, canonical]
        if allow_dance:
            cmd.append('--dance')
            if unplugged_confirmed:
                cmd.append('--unplugged')
        else:
            cmd.append('--lights-only')
        if quiet:
            cmd.append('--quiet')
        if duration is not None:
            try:
                dur_val = max(3, min(180, int(round(float(duration)))))
                cmd.extend(['--duration', str(dur_val)])
            except (TypeError, ValueError):
                pass
        if canonical == 'morse' and message.strip():
            cmd.extend(['--message', message.strip()[:32]])

        with self._lock:
            self._terminate_active_locked()
            try:
                log.info('[SHOW] Launching %s', ' '.join(cmd))
                self._proc = self._popen(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                )
                self._active_show = canonical
            except Exception as exc:
                return {'ok': False, 'error': f'Failed to start show: {exc}'}

        return {
            'ok': True,
            'show': canonical,
            'name': spec['name'],
            'dance': allow_dance,
            'quiet': bool(quiet),
            'motion_note': motion_note,
            'message': f'Started {spec["name"]}!' + (f' {motion_note}' if motion_note else ''),
        }
