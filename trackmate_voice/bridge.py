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

    def _request_json(self, method: str, path: str) -> dict[str, Any]:
        url = f'{self.bridge_url}{path}'
        headers = {'Accept': 'application/json'}
        data = None
        if method == 'POST':
            headers['Content-Type'] = 'application/json'
            data = b'{}'
            if self.api_token:
                headers['Authorization'] = f'Bearer {self.api_token}'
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

    def go_to_room(self, room: str) -> dict[str, Any]:
        slug = room.strip().lower()
        if not slug:
            return {'ok': False, 'error': 'Room name is required'}

        # Safety guard (fail-closed): NEVER drive unless bridge explicitly confirms charging is False.
        status = self.get_status()
        charging = status.get('charging')
        if charging is True:
            return {
                'ok': False,
                'blocked_reason': 'charging',
                'error': 'TrackMate is currently plugged into the charger. Please unplug the charging cable before driving.',
            }
        if charging is not False:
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
        return self._request_json('POST', f'/api/go/{urllib.parse.quote(slug, safe="")}')

    def stop_robot(self) -> dict[str, Any]:
        return self._request_json('POST', '/api/stop')

    def find_me(self) -> dict[str, Any]:
        return self._request_json('POST', '/api/localize')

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
