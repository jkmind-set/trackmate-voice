"""HTTP client for TrackMate's local ROS 2 bridge (:8090) and Aurora 930 camera (:8080)."""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

_DIRECT_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class TrackMateBridge:
    """Thin, stdlib-only client for trackmate_api and web_video_server."""

    def __init__(
        self,
        bridge_url: str = 'http://127.0.0.1:8090',
        api_token: str = '',
        camera_snapshot_url: str = (
            'http://127.0.0.1:8080/snapshot?topic=/ascamera/camera_publisher/rgb0/image'
        ),
        timeout_sec: float = 4.0,
    ) -> None:
        self.bridge_url = bridge_url.rstrip('/')
        self.api_token = api_token.strip()
        self.camera_snapshot_url = camera_snapshot_url
        self.timeout_sec = timeout_sec

    def _request_json(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        url = f'{self.bridge_url}{path}'
        headers = {'Accept': 'application/json'}
        if self.api_token:
            headers['Authorization'] = f'Bearer {self.api_token}'
        data = None
        if method == 'POST':
            headers['Content-Type'] = 'application/json'
            data = json.dumps(payload if payload is not None else {}).encode('utf-8')
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with _DIRECT_OPENER.open(req, timeout=self.timeout_sec) as resp:
                raw = resp.read().decode('utf-8', 'ignore')
                return json.loads(raw) if raw else {'ok': True}
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode('utf-8', 'ignore')
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    parsed.setdefault('http_status', exc.code)
                    parsed.setdefault('ok', False)
                    return parsed
            except Exception:
                pass
            return {'ok': False, 'http_status': exc.code, 'error': f'HTTP {exc.code}'}
        except Exception as exc:
            return {'ok': False, 'error': f'Bridge unreachable: {exc}'}

    def get_status(self) -> dict[str, Any]:
        return self._request_json('GET', '/api/status')

    def list_rooms(self) -> dict[str, Any]:
        data = self._request_json('GET', '/api/rooms')
        if 'rooms' in data and isinstance(data['rooms'], list):
            rooms = [
                {
                    'id': r.get('id'),
                    'name': r.get('name'),
                    'description': r.get('description', ''),
                }
                for r in data['rooms']
                if isinstance(r, dict)
            ]
            return {'ok': True, 'rooms': rooms}
        return data

    def go_to_room(self, room: str, *, unplugged_confirmed: bool = False) -> dict[str, Any]:
        slug = room.strip().lower()
        if not slug:
            return {'ok': False, 'error': 'Room name is required'}

        # Safety guard (fail-closed): NEVER drive unless bridge explicitly confirms charging is False
        # (or user explicitly confirmed unplug for a float_rail full-pack reading).
        status = self.get_status()
        charging = status.get('charging')
        charging_source = status.get('charging_source')
        batt_mv = status.get('battery_mv')
        if charging is True:
            if unplugged_confirmed and charging_source == 'float_rail':
                pass
            else:
                if charging_source == 'float_rail' and isinstance(batt_mv, (int, float)):
                    err = (
                        f'Battery is at {batt_mv / 1000.0:.2f} volts, so TrackMate may still be plugged into the charger. '
                        'Please unplug the charging cable first, or tell me you unplugged it if the cord is already out.'
                    )
                else:
                    err = 'TrackMate is currently plugged into the charger. Please unplug the charging cable before driving.'
                return {
                    'ok': False,
                    'blocked_reason': 'charging',
                    'charging_source': charging_source,
                    'can_confirm_unplugged': charging_source == 'float_rail',
                    'error': err,
                }
        elif charging is not False:
            return {
                'ok': False,
                'blocked_reason': 'charging_unknown',
                'error': 'Cannot verify whether TrackMate is plugged into the charger. Refusing to drive for safety.',
            }

        # Validate against live room list if available so Gemini gets clear feedback.
        rooms_resp = self.list_rooms()
        if rooms_resp.get('ok') and isinstance(rooms_resp.get('rooms'), list):
            by_id = {str(r['id']).lower(): str(r['id']) for r in rooms_resp['rooms'] if r.get('id')}
            by_name = {
                str(r['name']).lower(): str(r['id'])
                for r in rooms_resp['rooms']
                if r.get('id') and r.get('name')
            }
            resolved = by_id.get(slug) or by_name.get(slug)
            if not resolved:
                return {
                    'ok': False,
                    'error': f'Unknown room "{room}". Valid rooms: {", ".join(sorted(by_id.values()))}',
                }
            slug = resolved
        qs = '?unplugged=true' if unplugged_confirmed else ''
        return self._request_json('POST', f'/api/go/{urllib.parse.quote(slug, safe="")}{qs}')

    def stop_robot(self) -> dict[str, Any]:
        return self._request_json('POST', '/api/stop')

    def find_me(self) -> dict[str, Any]:
        return self._request_json('POST', '/api/localize')

    def list_shows(self) -> dict[str, Any]:
        return self._request_json('GET', '/api/show/list')

    def start_show(
        self,
        name: str,
        *,
        dance: bool = False,
        tune: bool | None = None,
        unplugged_confirmed: bool = False,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {'name': str(name).strip().lower(), 'dance': bool(dance)}
        if tune is not None:
            body['tune'] = bool(tune)
        qs = '?unplugged=true' if unplugged_confirmed else ''
        return self._request_json('POST', f'/api/show/start{qs}', payload=body)

    def stop_show(self) -> dict[str, Any]:
        return self._request_json('POST', '/api/show/stop')

    def get_recent_memory(self, limit: int = 25) -> dict[str, Any]:
        lim = max(1, min(200, int(limit)))
        return self._request_json('GET', f'/api/memory/recent?limit={lim}')

    def post_memory_note(
        self,
        text: str,
        *,
        event_type: str = 'note',
        room: str | None = None,
        detail: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {'text': str(text).strip(), 'type': event_type}
        if room:
            body['room'] = room
        if isinstance(detail, dict) and detail:
            body['detail'] = detail
        return self._request_json('POST', '/api/memory/note', payload=body)

    def get_memory_digest(self, *, limit: int = 25, max_chars: int = 300) -> str:
        """Fetch recent memory events and format a brief digest; fail silently if bridge down."""
        try:
            resp = self.get_recent_memory(limit=limit)
            if not isinstance(resp, dict) or not resp.get('ok'):
                return ''
            events = resp.get('events')
            if not isinstance(events, list) or not events:
                return ''
            return format_memory_digest(events, max_chars=max_chars)
        except Exception:
            return ''

    def capture_camera_jpeg(self) -> tuple[bytes | None, str]:
        """Fetch a single raw JPEG frame from TrackMate's Aurora 930 web_video_server."""
        req = urllib.request.Request(self.camera_snapshot_url, method='GET')
        try:
            with _DIRECT_OPENER.open(req, timeout=self.timeout_sec) as resp:
                if resp.status != 200:
                    return None, f'Camera HTTP {resp.status}'
                data = resp.read()
                if len(data) < 4 or data[:2] != b'\xff\xd8':
                    return None, 'Camera did not return a valid JPEG frame'
                return data, 'ok'
        except Exception as exc:
            return None, f'Camera snapshot failed: {exc}'


def format_memory_digest(events: list[dict[str, Any]], *, max_chars: int = 300) -> str:
    """Summarize recent bridge memory events into a <=300-char context digest.

    Extracts last room, last failure (if any), and battery trend from newest-first events.
    """
    if not events or max_chars <= 0:
        return ''

    last_room: str | None = None
    last_failure: str | None = None
    batt_readings: list[int] = []
    charging_state: str | None = None

    for ev in events:
        if not isinstance(ev, dict):
            continue
        ev_type = str(ev.get('type') or '')
        room = ev.get('room')
        if last_room is None and isinstance(room, str) and room.strip():
            last_room = room.strip().replace('_', ' ').title()
        if last_failure is None and ev_type == 'nav_failure':
            det = ev.get('detail') if isinstance(ev.get('detail'), dict) else {}
            reason = str(det.get('reason') or 'nav_failure').replace('_', ' ')
            g_room = det.get('goal_room') or room
            outcome = det.get('outcome')
            if g_room:
                last_failure = f'{reason} toward {str(g_room).replace("_", " ").title()}'
            else:
                last_failure = reason
            if outcome:
                last_failure += f' ({outcome})'
        if charging_state is None and ev_type in ('charging_start', 'charging_stop'):
            charging_state = 'charging' if ev_type == 'charging_start' else 'unplugged'
        bmv = ev.get('battery_mv')
        if isinstance(bmv, (int, float)) and bmv > 0:
            batt_readings.append(int(bmv))

    parts: list[str] = []
    if last_room:
        parts.append(f'Last room: {last_room}')
    if last_failure:
        parts.append(f'Last failure: {last_failure}')
    else:
        parts.append('Last failure: none')
    if batt_readings:
        newest = batt_readings[0]
        oldest = batt_readings[-1]
        delta = newest - oldest
        if delta >= 60:
            trend = 'rising'
        elif delta <= -60:
            trend = 'dropping'
        else:
            trend = 'steady'
        batt_str = f'Battery: {newest / 1000.0:.2f}V ({trend}'
        if charging_state == 'charging':
            batt_str += ', charging'
        batt_str += ')'
        parts.append(batt_str)

    digest = '; '.join(parts)
    if len(digest) > max_chars:
        if max_chars <= 3:
            return digest[:max_chars]
        return digest[: max_chars - 3].rstrip(' ;,') + '...'
    return digest


_WMO_CODES = {
    0: 'clear sky',
    1: 'mainly clear',
    2: 'partly cloudy',
    3: 'overcast',
    45: 'foggy',
    48: 'rime fog',
    51: 'light drizzle',
    53: 'moderate drizzle',
    55: 'dense drizzle',
    61: 'light rain',
    63: 'moderate rain',
    65: 'heavy rain',
    71: 'light snow',
    73: 'moderate snow',
    75: 'heavy snow',
    80: 'light rain showers',
    81: 'moderate rain showers',
    82: 'heavy rain showers',
    95: 'thunderstorm',
    96: 'thunderstorm with hail',
    99: 'heavy thunderstorm with hail',
}


def fetch_weather_open_meteo(location: str, timeout_sec: float = 5.0) -> dict[str, Any]:
    """Fetch live weather for any city via free no-key Open-Meteo APIs."""
    query = location.strip()
    if not query:
        return {
            'ok': False,
            'error': 'Please specify a city name (or set TRACKMATE_DEFAULT_LOCATION in voice.env).',
        }
    try:
        geo_url = (
            'https://geocoding-api.open-meteo.com/v1/search?'
            + urllib.parse.urlencode({'name': query, 'count': 1, 'language': 'en', 'format': 'json'})
        )
        with _DIRECT_OPENER.open(geo_url, timeout=timeout_sec) as resp:
            geo = json.loads(resp.read().decode('utf-8', 'ignore'))
        results = geo.get('results') or []
        if not results:
            return {'ok': False, 'error': f'Could not find city "{query}"'}
        place = results[0]
        lat, lon = place['latitude'], place['longitude']
        place_name = ', '.join(
            p for p in (place.get('name'), place.get('country')) if p
        )

        wx_url = (
            'https://api.open-meteo.com/v1/forecast?'
            + urllib.parse.urlencode(
                {
                    'latitude': lat,
                    'longitude': lon,
                    'current': 'temperature_2m,apparent_temperature,relative_humidity_2m,weather_code,wind_speed_10m',
                    'daily': 'temperature_2m_max,temperature_2m_min,precipitation_probability_max',
                    'timezone': 'auto',
                    'forecast_days': 1,
                }
            )
        )
        with _DIRECT_OPENER.open(wx_url, timeout=timeout_sec) as resp:
            wx = json.loads(resp.read().decode('utf-8', 'ignore'))
        cur = wx.get('current') or {}
        daily = wx.get('daily') or {}
        code = int(cur.get('weather_code', -1))
        return {
            'ok': True,
            'location': place_name,
            'condition': _WMO_CODES.get(code, f'weather code {code}'),
            'temp_c': cur.get('temperature_2m'),
            'feels_like_c': cur.get('apparent_temperature'),
            'humidity_pct': cur.get('relative_humidity_2m'),
            'wind_kmh': cur.get('wind_speed_10m'),
            'today_high_c': (daily.get('temperature_2m_max') or [None])[0],
            'today_low_c': (daily.get('temperature_2m_min') or [None])[0],
            'rain_chance_pct': (daily.get('precipitation_probability_max') or [None])[0],
        }
    except Exception as exc:
        return {'ok': False, 'error': f'Weather lookup failed: {exc}'}
