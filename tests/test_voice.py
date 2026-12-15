import asyncio
import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from trackmate_voice.audio import SLEEP_CHIME_PCM, WAKE_CHIME_PCM, rms_level
from trackmate_voice.bridge import TrackMateBridge
from trackmate_voice.kws_wake import format_keyword_label
from trackmate_voice.live_session import ToolDispatcher
from trackmate_voice.wakeup import SLEEP_PACKET, WAKEUP_PACKET, WakeEvent, WonderEchoParser


class _FakeServerState:
    def __init__(self, charging: bool = False) -> None:
        self.charging = charging
        self.last_post_path = ''
        self.last_auth = ''


def _start_fake_trackmate(state: _FakeServerState):
    fake_jpeg = b'\xff\xd8\xff\xe0TESTJPEG\xff\xd9'

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def _send_json(self, code: int, data: dict):
            body = json.dumps(data).encode('utf-8')
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == '/api/status':
                self._send_json(
                    200,
                    {
                        'online': True,
                        'room': 'study',
                        'battery_pct': 82,
                        'charging': state.charging,
                    },
                )
                return
            if self.path == '/api/rooms':
                self._send_json(
                    200,
                    {
                        'rooms': [
                            {'id': 'study', 'name': 'Study'},
                            {'id': 'kitchen', 'name': 'Kitchen'},
                        ]
                    },
                )
                return
            if self.path.startswith('/snapshot'):
                self.send_response(200)
                self.send_header('Content-Type', 'image/jpeg')
                self.send_header('Content-Length', str(len(fake_jpeg)))
                self.end_headers()
                self.wfile.write(fake_jpeg)
                return
            self._send_json(404, {'ok': False})

        def do_POST(self):
            state.last_post_path = self.path
            state.last_auth = self.headers.get('Authorization', '')
            if state.last_auth != 'Bearer demo-token':
                self._send_json(401, {'ok': False, 'error': 'Unauthorized'})
                return
            self._send_json(200, {'ok': True, 'message': f'Executed {self.path}'})

    srv = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f'http://127.0.0.1:{port}'


class VoiceUnitTests(unittest.TestCase):
    def test_wonderecho_parser_across_split_chunks_and_noise(self):
        parser = WonderEchoParser()
        stream = b'\x00\x11\xaa\x99' + WAKEUP_PACKET + b'\xff' + SLEEP_PACKET
        found = []
        for b in stream:
            found.extend(parser.feed(bytes([b])))
        self.assertEqual(found, [WakeEvent.WAKEUP, WakeEvent.SLEEP])

    def test_chime_synthesis_and_rms(self):
        self.assertGreater(len(WAKE_CHIME_PCM), 1000)
        self.assertGreater(len(SLEEP_CHIME_PCM), 1000)
        self.assertGreater(rms_level(WAKE_CHIME_PCM), 0.05)
        self.assertEqual(rms_level(bytes(3200)), 0.0)

    def test_bridge_and_tool_dispatcher(self):
        state = _FakeServerState()
        srv, base = _start_fake_trackmate(state)
        try:
            bridge = TrackMateBridge(
                bridge_url=base,
                api_token='demo-token',
                camera_snapshot_url=f'{base}/snapshot?topic=/ascamera/camera_publisher/rgb0/image',
            )
            dispatcher = ToolDispatcher(bridge)

            async def run_tools():
                st = await dispatcher.execute('get_status', {})
                self.assertEqual(st['room'], 'study')

                bad = await dispatcher.execute('go_to_room', {'room': 'mars'})
                self.assertFalse(bad['ok'])

                good = await dispatcher.execute('go_to_room', {'room': 'Kitchen'})
                self.assertTrue(good['ok'])
                self.assertEqual(state.last_post_path, '/api/go/kitchen')
                self.assertEqual(state.last_auth, 'Bearer demo-token')

                stop = await dispatcher.execute('stop_robot', {})
                self.assertTrue(stop['ok'])
                self.assertEqual(state.last_post_path, '/api/stop')

                seen_video = []

                async def capture_cb(jpeg: bytes):
                    seen_video.append(jpeg)

                look = await dispatcher.execute('look_around', {}, send_video_cb=capture_cb)
                self.assertTrue(look['ok'])
                self.assertEqual(len(seen_video), 1)
                self.assertTrue(seen_video[0].startswith(b'\xff\xd8'))

                end = await dispatcher.execute('end_conversation', {})
                self.assertTrue(end['ok'])
                self.assertTrue(dispatcher.end_requested)

            asyncio.run(run_tools())
        finally:
            srv.shutdown()
            srv.server_close()

    def test_go_to_room_blocked_while_charging(self):
        state = _FakeServerState(charging=True)
        srv, base = _start_fake_trackmate(state)
        try:
            bridge = TrackMateBridge(bridge_url=base, api_token='demo-token')
            res = bridge.go_to_room('kitchen')
            self.assertFalse(res['ok'])
            self.assertEqual(res.get('blocked_reason'), 'charging')
            # Must NOT send POST /api/go/... when plugged into charger
            self.assertEqual(state.last_post_path, '')
        finally:
            srv.shutdown()
            srv.server_close()

    def test_go_to_room_fails_closed_when_charging_unknown(self):
        # Unreachable bridge -> charging unknown -> must refuse to drive
        bridge = TrackMateBridge(
            bridge_url='http://127.0.0.1:1',
            api_token='demo-token',
            timeout_sec=0.3,
        )
        res = bridge.go_to_room('kitchen')
        self.assertFalse(res['ok'])
        self.assertEqual(res.get('blocked_reason'), 'charging_unknown')

    def test_kws_label_formatting(self):
        self.assertEqual(format_keyword_label('Hello Mate'), 'HELLO_MATE')
        self.assertEqual(format_keyword_label('  hello   track mate! '), 'HELLO_TRACK_MATE')


if __name__ == '__main__':
    unittest.main()
