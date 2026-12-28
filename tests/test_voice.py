import asyncio
import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from types import SimpleNamespace

from trackmate_voice.audio import ALARM_CHIME_PCM, SLEEP_CHIME_PCM, WAKE_CHIME_PCM, AudioSpeaker, rms_level
from trackmate_voice.bridge import TrackMateBridge
from trackmate_voice.chess_arbiter import ChessArbiterManager
from trackmate_voice.chess_engine import (
    StockfishOpponentEngine,
    describe_move_dictation,
)
from trackmate_voice.companion import TimerManager, get_current_time, parse_rss_headlines
from trackmate_voice.config import VoiceConfig
from trackmate_voice.kws_wake import format_keyword_label
from trackmate_voice.vad_asr_wake import (
    DEFAULT_VAD_WAKE_PHRASES,
    extract_padded_segment,
    match_wake_phrase,
    normalize_transcript,
)
from trackmate_voice.live_session import (
    SYSTEM_INSTRUCTION,
    ToolDispatcher,
    _trim_pcm_silence,
    build_active_state_context,
    build_live_config,
    build_reconnect_nudge,
    is_transient_live_error,
)
from trackmate_voice.pte_drill import (
    DESCRIBE_IMAGE_BANK,
    REPEAT_SENTENCE_BANK,
    DescribeTimingConfig,
    PteDrillManager,
    are_phonetically_close,
    compute_repeat_diff,
    contains_score_language,
    normalize_difficulty,
    normalize_drill_name,
    reconcile_repeat_diff,
)
from trackmate_voice.wakeup import SLEEP_PACKET, WAKEUP_PACKET, WakeEvent, WonderEchoParser


class _FakeServerState:
    def __init__(self, charging: bool = False) -> None:
        self.charging = charging
        self.last_post_path = ''
        self.post_paths: list[str] = []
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
            state.post_paths.append(self.path)
            if self.path != '/api/memory/note':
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

    def test_vad_asr_wake_phrase_matching(self):
        self.assertEqual(normalize_transcript('  Hello, Mate!! '), 'hello mate')
        self.assertEqual(match_wake_phrase('Hello, mate!', DEFAULT_VAD_WAKE_PHRASES), 'HELLO_MATE')
        self.assertEqual(
            match_wake_phrase('Hey mate, what is the weather?', DEFAULT_VAD_WAKE_PHRASES),
            'HEY_MATE',
        )
        self.assertEqual(
            match_wake_phrase('Hello track mate.', DEFAULT_VAD_WAKE_PHRASES),
            'HELLO_TRACKMATE',
        )
        self.assertEqual(
            match_wake_phrase('Hello TrackMate, go to kitchen', DEFAULT_VAD_WAKE_PHRASES),
            'HELLO_TRACKMATE',
        )
        # Must NOT false-trigger on bare "mate", substrings, or ordinary home chatter
        for non_wake in (
            '',
            'hello',
            'mate',
            'checkmate',
            'classmate',
            'pass me the tomato please',
            'we made dinner already',
            'what time is the meeting',
        ):
            self.assertEqual(match_wake_phrase(non_wake, DEFAULT_VAD_WAKE_PHRASES), '', non_wake)

        # Verify pre/post-roll slicing around Silero VAD segment indices
        ring = list(range(100, 200))  # ring_start_sample=100 .. 200
        padded = extract_padded_segment(
            ring_audio=ring,
            ring_start_sample=100,
            seg_start_sample=130,
            seg_samples=ring[30:50],
            pre_roll=10,
            post_roll=5,
        )
        self.assertEqual(padded, list(range(120, 155)))
        # Out-of-range fallback returns original seg_samples safely
        fallback = extract_padded_segment(
            ring_audio=ring,
            ring_start_sample=100,
            seg_start_sample=50,
            seg_samples=[1, 2, 3],
            pre_roll=10,
            post_roll=5,
        )
        self.assertEqual(fallback, [1, 2, 3])

    def test_companion_time_rss_and_timers(self):
        self.assertGreater(len(ALARM_CHIME_PCM), 4000)
        now = get_current_time()
        self.assertTrue(now['ok'])
        self.assertIn(':', now['time_24h'])

        sample_rss = b'''<?xml version="1.0" encoding="UTF-8"?>
        <rss version="2.0"><channel>
          <item><title>Headline One</title><source>NewsA</source><pubDate>Tue</pubDate></item>
          <item><title>Headline Two</title><source>NewsB</source></item>
          <item><title>Headline Three</title></item>
        </channel></rss>'''
        parsed = parse_rss_headlines(sample_rss, max_items=2)
        self.assertEqual(len(parsed), 2)
        self.assertEqual(parsed[0]['title'], 'Headline One')
        self.assertEqual(parsed[0]['source'], 'NewsA')

        fired = []

        async def test_timers():
            async def on_fire(entry):
                fired.append(entry.label)

            mgr = TimerManager(on_fire=on_fire)
            self.assertFalse(mgr.set_timer(0, 'bad')['ok'])
            self.assertFalse(mgr.set_timer(99999, 'too long')['ok'])

            r1 = mgr.set_timer(1, 'tea')
            r2 = mgr.set_timer(60, 'pasta')
            self.assertTrue(r1['ok'] and r2['ok'])
            self.assertEqual(mgr.list_timers()['count'], 2)

            c = mgr.cancel_timer('pasta')
            self.assertTrue(c['ok'])
            self.assertEqual(mgr.list_timers()['count'], 1)

            await asyncio.sleep(1.15)
            self.assertEqual(fired, ['tea'])
            self.assertEqual(mgr.list_timers()['count'], 0)

        asyncio.run(test_timers())

    def test_language_pinning_and_background_speech_config(self):
        # Language pinning & background-speech discipline must appear early (before Guidelines)
        lang_idx = SYSTEM_INSTRUCTION.find('Always reply in English only')
        bg_idx = SYSTEM_INSTRUCTION.find('Speech not addressed to TrackMate')
        guide_idx = SYSTEM_INSTRUCTION.find('Guidelines:')
        self.assertGreater(lang_idx, 0)
        self.assertGreater(bg_idx, lang_idx)
        self.assertLess(bg_idx, guide_idx)
        self.assertIn('with no exceptions', SYSTEM_INSTRUCTION)
        self.assertIn('Never switch languages', SYSTEM_INSTRUCTION)
        self.assertNotIn('unless', SYSTEM_INSTRUCTION[:guide_idx].lower())
        self.assertIn('stay completely silent', SYSTEM_INSTRUCTION)

        # Fake SDK types namespace so build_live_config is verified without network/SDK install
        class _FakeObj:
            def __init__(self, **kw):
                self.__dict__.update(kw)

        fake_types = SimpleNamespace(
            Modality=SimpleNamespace(AUDIO='AUDIO'),
            FunctionDeclaration=lambda **kw: _FakeObj(**kw),
            Tool=lambda **kw: _FakeObj(**kw),
            GoogleSearch=lambda **kw: _FakeObj(**kw),
            PrebuiltVoiceConfig=lambda **kw: _FakeObj(**kw),
            VoiceConfig=lambda **kw: _FakeObj(**kw),
            SpeechConfig=lambda **kw: _FakeObj(**kw),
            Part=lambda **kw: _FakeObj(**kw),
            Content=lambda **kw: _FakeObj(**kw),
            AudioTranscriptionConfig=lambda **kw: _FakeObj(**kw),
            EndSensitivity=SimpleNamespace(END_SENSITIVITY_LOW='END_SENSITIVITY_LOW'),
            AutomaticActivityDetection=lambda **kw: _FakeObj(**kw),
            RealtimeInputConfig=lambda **kw: _FakeObj(**kw),
            LiveConnectConfig=lambda **kw: _FakeObj(**kw),
        )
        cfg = VoiceConfig(gemini_api_key='fake-key')
        self.assertEqual(cfg.speech_language, 'en-US')
        self.assertEqual(cfg.input_languages, ('en-SG', 'en-US'))
        self.assertEqual(cfg.idle_timeout_sec, 45.0)

        live_cfg = build_live_config(cfg, fake_types)
        self.assertEqual(live_cfg.speech_config.language_code, 'en-US')
        self.assertEqual(live_cfg.input_audio_transcription.language_codes, ['en-SG', 'en-US'])
        self.assertEqual(live_cfg.output_audio_transcription.language_codes, ['en-US'])
        self.assertEqual(
            live_cfg.realtime_input_config.automatic_activity_detection.end_of_speech_sensitivity,
            'END_SENSITIVITY_LOW',
        )
        self.assertEqual(
            live_cfg.realtime_input_config.automatic_activity_detection.silence_duration_ms,
            1800,
        )
        decls = live_cfg.tools[0].function_declarations
        by_name = {d.name: d for d in decls}
        self.assertEqual(len(by_name), 31)
        for blocking_tool in (
            'get_status',
            'list_rooms',
            'look_around',
            'get_weather',
            'get_news',
            'get_time',
            'set_timer',
            'list_timers',
            'cancel_timer',
            'start_pte_drill',
            'next_pte_item',
            'retry_pte_item',
            'evaluate_repeat_sentence',
            'stop_pte_drill',
            'start_chess',
            'make_chess_move',
            'undo_chess_move',
            'chess_status',
            'end_chess',
            'start_chess_opponent',
            'confirm_chess_move',
            'adjust_chess_rating',
            'chess_hint',
            'chess_review',
            'list_shows',
            'start_show',
            'stop_show',
        ):
            self.assertEqual(by_name[blocking_tool].behavior, 'BLOCKING')
        self.assertEqual(by_name['evaluate_repeat_sentence'].parameters.get('required'), ['spoken_text'])
        for non_blocking_tool in (
            'go_to_room',
            'stop_robot',
            'find_me',
            'end_conversation',
        ):
            self.assertEqual(by_name[non_blocking_tool].behavior, 'NON_BLOCKING')

    def test_pte_drill_entry_exit_ramping_and_no_score_rules(self):
        # Every curated Repeat Sentence must be strictly 8-14 words
        for tier, sentences in REPEAT_SENTENCE_BANK.items():
            self.assertGreaterEqual(len(sentences), 6)
            for s in sentences:
                wc = len(s.split())
                self.assertGreaterEqual(wc, 8, f'tier {tier} too short: {s}')
                self.assertLessEqual(wc, 14, f'tier {tier} too long: {s}')
        self.assertGreaterEqual(len(DESCRIBE_IMAGE_BANK), 6)

        # Drill alias normalization
        self.assertEqual(normalize_drill_name(''), '')
        self.assertEqual(normalize_drill_name('repeat sentence'), 'repeat_sentence')
        self.assertEqual(normalize_drill_name('Read Aloud'), 'read_aloud')
        self.assertEqual(normalize_drill_name('describe image'), 'describe_image')

        mgr = PteDrillManager()
        # 1. Entry with unspecified drill asks user to choose, defaults to repeat_sentence
        intro = mgr.start_drill('')
        self.assertTrue(intro['ok'] and intro['active'])
        self.assertTrue(intro['ask_user_to_choose'])
        self.assertEqual(intro['default_drill'], 'repeat_sentence')
        self.assertTrue(intro['portal_disclaimer_needed'])

        # 2. Defaulting into Repeat Sentence ramps gently across tiers (1 -> 2 -> 3)
        tiers_seen = []
        sentences_seen = []
        for expected_round in range(1, 6):
            r = mgr.next_item('')
            self.assertEqual(r['drill_type'], 'repeat_sentence')
            self.assertEqual(r['round'], expected_round)
            self.assertFalse(r['portal_disclaimer_needed'])  # once per session only
            tiers_seen.append(r['difficulty_tier'])
            sentences_seen.append(r['sentence'])
            self.assertIn('NEVER state, estimate, or imply a PTE score', r['no_scoring_rule'])
            self.assertFalse(contains_score_language(r['sentence']))
        self.assertEqual(tiers_seen, [1, 1, 2, 2, 3])
        self.assertEqual(len(set(sentences_seen)), 5)

        # 2b. Retry current, previous, and first WITHOUT advancing
        r_cur = mgr.retry_item('current')
        self.assertTrue(r_cur['ok'] and r_cur['is_retry'])
        self.assertEqual(r_cur['sentence'], sentences_seen[-1])
        self.assertEqual(mgr.round_num, 5)

        r_prev = mgr.retry_item('previous')
        self.assertEqual(r_prev['sentence'], sentences_seen[-2])
        self.assertEqual(mgr.round_num, 5)

        r_first = mgr.retry_item('first')
        self.assertEqual(r_first['sentence'], sentences_seen[0])
        self.assertEqual(mgr.round_num, 5)

        # 2c. Deterministic word-level Repeat Sentence diff
        diff_err = mgr.evaluate_repeat('The closest library closes. On Friday afternoon.')
        self.assertFalse(diff_err['exact_match'])
        self.assertIn('early', diff_err['missing_words'])
        self.assertIn({'expected': 'campus', 'heard': 'closest'}, diff_err['substitutions'])
        self.assertIn({'expected': 'afternoons', 'heard': 'afternoon'}, diff_err['substitutions'])
        self.assertIn("DO NOT call it 'perfect'", diff_err['feedback_guidance'])

        diff_ok = compute_repeat_diff(sentences_seen[0], sentences_seen[0])
        self.assertTrue(diff_ok['exact_match'])
        self.assertEqual(diff_ok['missing_words'], [])
        self.assertEqual(diff_ok['substitutions'], [])

        # 2d. ToolDispatcher prefers unbiased local ASR evaluator over biased spoken_text
        async def check_local_priority():
            bridge = TrackMateBridge(bridge_url='http://127.0.0.1:1', api_token='')

            async def fake_local_asr():
                return 'The campus library closes on Friday.'

            disp = ToolDispatcher(
                bridge,
                pte_drill=mgr,
                repeat_audio_evaluator=fake_local_asr,
            )
            # Even if Gemini passed an autocorrected spoken_text matching target,
            # local Moonshine ASR stays authoritative and catches the dropped words.
            res = await disp.execute(
                'evaluate_repeat_sentence',
                {'spoken_text': sentences_seen[0]},
            )
            self.assertEqual(res['source'], 'dual_ear_reconciled')
            self.assertFalse(res['exact_match'])
            self.assertIn('early', res['missing_words'])
            self.assertIn('afternoons', res['missing_words'])

        asyncio.run(check_local_priority())

    def test_pte_dual_ear_reconciliation_guardrails(self):
        coastal_target = 'Coastal cities are investing heavily in public transport to cut congestion.'
        finance_target = 'Before signing any contract, finance carefully checks all project delivery milestones.'

        # Phonetic-closeness helper sanity checks
        self.assertTrue(are_phonetically_close('coastal', 'postal'))
        self.assertTrue(are_phonetically_close('coastal', 'costal'))
        self.assertTrue(are_phonetically_close('congestion', 'condition'))
        self.assertFalse(are_phonetically_close('milestones', 'contracts'))
        self.assertFalse(are_phonetically_close('coastal', 'coordinates'))
        self.assertFalse(are_phonetically_close('campus', 'closest'))
        self.assertFalse(are_phonetically_close('before', 'by'))

        # 1. coastal -> postal + Gemini correct => clarity tip, not an error
        r1 = reconcile_repeat_diff(
            target=coastal_target,
            moonshine_heard='Postal cities are investing heavily in public transport to cut congestion.',
            gemini_heard=coastal_target,
        )
        self.assertFalse(r1['exact_match'])
        self.assertEqual(r1['substitutions'], [])
        self.assertEqual(r1['missing_words'], [])
        self.assertEqual(r1['extra_words'], [])
        self.assertEqual([t['word'] for t in r1['clarity_tips']], ['coastal'])

        # 2. congestion -> condition + Gemini correct => clarity tip, not an error
        r2 = reconcile_repeat_diff(
            target=coastal_target,
            moonshine_heard='Coastal cities are investing heavily in public transport to cut condition.',
            gemini_heard=coastal_target,
        )
        self.assertFalse(r2['exact_match'])
        self.assertEqual(r2['substitutions'], [])
        self.assertEqual([t['word'] for t in r2['clarity_tips']], ['congestion'])

        # 2b. Multiple phonetically close mishearings => capped at 1 clarity tip (the first)
        r2b = reconcile_repeat_diff(
            target=coastal_target,
            moonshine_heard='Costal cities are investing heavily in public transport to cut condition.',
            gemini_heard=coastal_target,
        )
        self.assertFalse(r2b['exact_match'])
        self.assertEqual(r2b['substitutions'], [])
        self.assertEqual(r2b['total_clarity_tips'], 2)
        self.assertEqual([t['word'] for t in r2b['clarity_tips']], ['coastal'])

        # 3. "contracts" for "milestones" (not phonetically close) => confirmed error EVEN IF Gemini autocorrected
        r3 = reconcile_repeat_diff(
            target=finance_target,
            moonshine_heard='Before signing any contract, finance carefully checks all project delivery contracts.',
            gemini_heard=finance_target,
        )
        self.assertFalse(r3['exact_match'])
        self.assertEqual(r3['clarity_tips'], [])
        self.assertIn({'expected': 'milestones', 'heard': 'contracts'}, r3['substitutions'])

        # 4. Missing word with Gemini caption showing full target => confirmed error (never erased)
        r4 = reconcile_repeat_diff(
            target=coastal_target,
            moonshine_heard='Coastal cities are investing heavily to cut congestion.',
            gemini_heard=coastal_target,
        )
        self.assertFalse(r4['exact_match'])
        self.assertEqual(r4['clarity_tips'], [])
        self.assertEqual(r4['missing_words'], ['in', 'public', 'transport'])

        # 5. Reordered words => confirmed error even if Gemini autocorrected
        r5 = reconcile_repeat_diff(
            target=coastal_target,
            moonshine_heard='Coastal cities are heavily investing in public transport to cut congestion.',
            gemini_heard=coastal_target,
        )
        self.assertFalse(r5['exact_match'])
        self.assertEqual(r5['clarity_tips'], [])
        self.assertIn('heavily', r5['confirmed_errors']['reordered_words'])
        self.assertTrue(r5['missing_words'] and r5['extra_words'])

        # 6. Only clarity tips via PteDrillManager => exact_match=False, no "perfect" praise, no score language
        mgr = PteDrillManager()
        mgr.start_drill('repeat_sentence')
        mgr.current_item = {'tier': 2, 'sentence': coastal_target, 'word_count': 11}
        ev = mgr.evaluate_repeat(
            heard='Postal cities are investing heavily in public transport to cut congestion.',
            source='local_moonshine_asr',
            gemini_heard=coastal_target,
        )
        self.assertFalse(ev['exact_match'])
        self.assertEqual(ev['substitutions'], [])
        self.assertEqual([t['word'] for t in ev['clarity_tips']], ['coastal'])
        self.assertIn("DO NOT call it 'perfect'", ev['feedback_guidance'])
        self.assertIn("'coastal' came through a bit unclear", ev['feedback_guidance'])
        self.assertFalse(contains_score_language(ev['clarity_tips'][0]['note']))

        # 7. Shinu's real cases from 16 Dec:
        # (a) Perfect repeat grades exact_match=True
        shinu_perfect = reconcile_repeat_diff(
            target='The campus library closes early on Friday afternoons.',
            moonshine_heard='The campus library closes early on Friday afternoons.',
            gemini_heard='The campus library closes early on Friday afternoons.',
        )
        self.assertTrue(shinu_perfect['exact_match'])
        self.assertEqual(shinu_perfect['substitutions'], [])
        self.assertEqual(shinu_perfect['clarity_tips'], [])

        # (b) "by" for "before" is a real substitution (caught even if Gemini autocorrected)
        shinu_by_before = reconcile_repeat_diff(
            target='Please submit your project report before Tuesday morning.',
            moonshine_heard='Please submit your project report by Tuesday morning.',
            gemini_heard='Please submit your project report before Tuesday morning.',
        )
        self.assertFalse(shinu_by_before['exact_match'])
        self.assertEqual(shinu_by_before['clarity_tips'], [])
        self.assertIn({'expected': 'before', 'heard': 'by'}, shinu_by_before['substitutions'])

        # (c) Digit <-> number-word equivalence ("15" == "fifteen")
        num_eq = reconcile_repeat_diff(
            target='The new train reduces our commute by fifteen minutes.',
            moonshine_heard='The new train reduces our commute by 15 minutes.',
            gemini_heard='The new train reduces our commute by fifteen minutes.',
        )
        self.assertTrue(num_eq['exact_match'])
        self.assertEqual(num_eq['substitutions'], [])
        self.assertEqual(num_eq['clarity_tips'], [])

        # (d) ToolDispatcher falls back to live_user_transcript_getter if spoken_text omitted
        async def check_live_transcript_fallback():
            bridge = TrackMateBridge(bridge_url='http://127.0.0.1:1', api_token='')
            m2 = PteDrillManager()
            m2.start_drill('repeat_sentence')
            m2.current_item = {'tier': 2, 'sentence': coastal_target, 'word_count': 11}

            async def fake_moon():
                return 'Postal cities are investing heavily in public transport to cut congestion.'

            disp = ToolDispatcher(
                bridge,
                pte_drill=m2,
                repeat_audio_evaluator=fake_moon,
                live_user_transcript_getter=lambda: coastal_target,
            )
            res = await disp.execute('evaluate_repeat_sentence', {})
            self.assertEqual(res['substitutions'], [])
            self.assertEqual([t['word'] for t in res['clarity_tips']], ['coastal'])

        asyncio.run(check_live_transcript_fallback())

    def test_pte_shinu_too_long_difficulty_control_and_step_up(self):
        # All Tier 1 sentences must be short (8-9 words)
        for s in REPEAT_SENTENCE_BANK[1]:
            wc = len(s.split())
            self.assertGreaterEqual(wc, 8, s)
            self.assertLessEqual(wc, 9, s)

        self.assertEqual(normalize_difficulty("It's too long"), 'easy')
        self.assertEqual(normalize_difficulty('shorter one'), 'easy')
        self.assertEqual(normalize_difficulty('easier'), 'easy')
        self.assertEqual(normalize_difficulty('harder'), 'harder')
        self.assertEqual(normalize_difficulty('longer one'), 'harder')

        # Shinu's exact case (16 Dec): advance to round 4 (Tier 2), then say "too long"
        mgr = PteDrillManager()
        mgr.start_drill('repeat_sentence')  # round 1 (tier 1)
        mgr.next_item()  # round 2 (tier 1)
        mgr.next_item()  # round 3 (tier 2)
        r4 = mgr.next_item()  # round 4 (tier 2)
        self.assertEqual(r4['round'], 4)
        self.assertEqual(r4['difficulty_tier'], 2)

        # Saying "too long" at round 4 MUST drop straight to Tier 1 (8-9 words), NEVER Tier 3 (13-14 words)
        r5 = mgr.next_item(difficulty='too long')
        self.assertEqual(r5['round'], 5)
        self.assertEqual(r5['difficulty_tier'], 1)
        self.assertTrue(r5['difficulty_locked'])
        self.assertLessEqual(r5['word_count'], 9)

        # Following round with plain next_item() MUST stay at Tier 1 until user asks otherwise
        r6 = mgr.next_item()
        self.assertEqual(r6['round'], 6)
        self.assertEqual(r6['difficulty_tier'], 1)
        self.assertLessEqual(r6['word_count'], 9)

        # "harder" steps up exactly one tier (1 -> 2 -> 3, capped at 3)
        r7 = mgr.next_item(difficulty='harder')
        self.assertEqual(r7['difficulty_tier'], 2)
        r8 = mgr.next_item()
        self.assertEqual(r8['difficulty_tier'], 2)  # stays at 2
        r9 = mgr.next_item(difficulty='longer')
        self.assertEqual(r9['difficulty_tier'], 3)
        r10 = mgr.next_item(difficulty='harder')
        self.assertEqual(r10['difficulty_tier'], 3)  # capped at top tier

        # Starting a fresh drill resets the tier lock
        mgr.stop_drill()
        fresh = mgr.start_drill('repeat_sentence')
        self.assertEqual(fresh['difficulty_tier'], 1)
        self.assertFalse(fresh['difficulty_locked'])

        # System instruction explicitly instructs Gemini to pass difficulty through
        self.assertIn('difficulty="easy"', SYSTEM_INSTRUCTION)
        self.assertIn('difficulty="harder"', SYSTEM_INSTRUCTION)
        self.assertIn('OMIT difficulty on plain', SYSTEM_INSTRUCTION)
        self.assertIn('we are done', SYSTEM_INSTRUCTION)

        # Pre-roll padding keeps 400ms (4 chunks) before first active speech chunk
        quiet = bytes(3200)
        loud = WAKE_CHIME_PCM[:3200]
        trimmed = _trim_pcm_silence([quiet] * 6 + [loud, loud] + [quiet] * 6)
        # 4 pre + 2 loud + 4 post = 10 chunks
        self.assertEqual(len(trimmed), 10 * 3200)

        # AudioSpeaker.is_playing_audio clears before the 400ms echo tail
        import time as _time

        spk = AudioSpeaker(echo_tail_ms=400)
        spk._playing_until = _time.monotonic() - 0.1
        self.assertFalse(spk.is_playing_audio)
        self.assertTrue(spk.is_speaking)

        # 3. Switch to Read Aloud
        ra = mgr.next_item('read_aloud')
        self.assertEqual(ra['drill_type'], 'read_aloud')
        self.assertEqual(ra['round'], 1)
        self.assertIn('never invent', ra['instructions'].lower())

        # 4. Exit cleans all state so nothing leaks into normal conversation
        stopped = mgr.stop_drill()
        self.assertTrue(stopped['ok'])
        self.assertFalse(stopped['active'])
        self.assertFalse(mgr.active)
        self.assertIsNone(mgr.drill_type)
        self.assertEqual(mgr.round_num, 0)
        self.assertIsNone(mgr.current_item)
        self.assertEqual(mgr.describe_phase, 'idle')

        # 5. Score-language detector sanity checks
        for bad in (
            'Your PTE score is 72.',
            'I would rate that 68 out of 90.',
            'That sounds like a Band 7.5 answer.',
            'Great job, you passed!',
            'That is easily 79+.',
        ):
            self.assertTrue(contains_score_language(bad), bad)
        for good in (
            'You dropped two words ("early" and "winter") and paused once before "break".',
            'Clear pronunciation and steady pace throughout — ready for the next sentence?',
            'Good overview and details, though you wrapped up early before a clear conclusion.',
        ):
            self.assertFalse(contains_score_language(good), good)

        # System instruction still pins strict English-only + explicitly forbids PTE scores
        self.assertIn('NEVER state, estimate, or imply a PTE score', SYSTEM_INSTRUCTION)
        self.assertIn('strict English-only (no exceptions)', SYSTEM_INSTRUCTION)

        # Drill entry/exit/switch phrases and bank sentences must NEVER collide with wake phrases
        for drill_phrase in (
            'start PTE drill',
            'PTE practice',
            'Repeat Sentence',
            'Read Aloud',
            'Describe Image',
            'next sentence',
            'stop drill',
            'end drill',
        ):
            self.assertEqual(
                match_wake_phrase(drill_phrase, DEFAULT_VAD_WAKE_PHRASES),
                '',
                f'Drill phrase collided with wake word: {drill_phrase}',
            )
        for sentences in REPEAT_SENTENCE_BANK.values():
            for s in sentences:
                self.assertEqual(
                    match_wake_phrase(s, DEFAULT_VAD_WAKE_PHRASES),
                    '',
                    f'Bank sentence collided with wake word: {s}',
                )

    def test_pte_describe_image_timing_cues_and_cancellation(self):
        async def run_timing():
            cues: list[str] = []

            async def on_cue(text: str):
                cues.append(text)

            mgr = PteDrillManager(
                timing=DescribeTimingConfig(prep_sec=0.04, speak_sec=0.05),
                on_cue=on_cue,
            )
            res = mgr.start_drill('describe_image')
            self.assertEqual(res['drill_type'], 'describe_image')
            self.assertEqual(mgr.describe_phase, 'prep')
            self.assertTrue(mgr.is_describe_timer_running)
            self.assertEqual(cues, [])

            # After prep_sec, Begin cue fires and phase flips to speaking
            await asyncio.sleep(0.06)
            self.assertEqual(len(cues), 1)
            self.assertIn('Begin', cues[0])
            self.assertEqual(mgr.describe_phase, 'speaking')

            # After speak_sec, Time-is-up cue fires and phase returns to idle
            await asyncio.sleep(0.07)
            self.assertEqual(len(cues), 2)
            self.assertIn('Time is up', cues[1])
            self.assertEqual(mgr.describe_phase, 'idle')
            self.assertFalse(mgr.is_describe_timer_running)

            # Stopping mid-prep cancels timer cleanly (no stray cues)
            cues.clear()
            mgr.next_item('describe_image')
            self.assertEqual(mgr.describe_phase, 'prep')
            mgr.stop_drill()
            await asyncio.sleep(0.12)
            self.assertEqual(cues, [])
            self.assertFalse(mgr.active)

        asyncio.run(run_timing())

    def test_chess_fools_mate_and_scholars_mate(self):
        # Fool's mate: Black (Shinu) wins in 4 half-moves
        arb = ChessArbiterManager()
        intro = arb.start_game()
        self.assertTrue(intro['ok'] and intro['ask_players'])
        assign = arb.set_players('John', 'Shinu')
        self.assertEqual(assign['announcement'], 'John White, Shinu Black. White to move.')

        r1 = arb.make_move('f3')
        self.assertTrue(r1['accepted'] and not r1['game_over'])
        self.assertIn('Shinu to move', r1['announcement'])
        r2 = arb.make_move('e5')
        self.assertTrue(r2['accepted'])
        r3 = arb.make_move('g4')
        self.assertTrue(r3['accepted'])
        r4 = arb.make_move('queen to h4')
        self.assertTrue(r4['accepted'] and r4['checkmate'] and r4['game_over'])
        self.assertEqual(r4['result'], '0-1')
        self.assertEqual(r4['winner'], 'Shinu')
        self.assertIn('Checkmate. Shinu wins.', r4['announcement'])
        self.assertIn('[White "John"]', r4['pgn'])
        self.assertIn('[Black "Shinu"]', r4['pgn'])
        self.assertIn('Qh4#', r4['pgn'])

        # Undo after checkmate reopens the game cleanly
        u = arb.undo_move(1)
        self.assertTrue(u['ok'] and u['reopened'] and not u['game_over'])
        self.assertFalse(arb.game_over)
        self.assertEqual(u['player_to_move'], 'Shinu')

        # Scholar's mate: White (John) wins
        arb.start_game('John', 'Shinu')
        for mv in ('e4', 'e5', 'bishop to c4', 'knight c6', 'queen to h5', 'knight f6'):
            res = arb.make_move(mv)
            self.assertTrue(res['accepted'], mv)
        mate = arb.make_move('queen takes f7')
        self.assertTrue(mate['accepted'] and mate['checkmate'] and mate['game_over'])
        self.assertEqual(mate['result'], '1-0')
        self.assertEqual(mate['winner'], 'John')
        self.assertIn('Checkmate. John wins.', mate['announcement'])

    def test_chess_illegal_moves_preserve_position(self):
        import chess

        arb = ChessArbiterManager()
        arb.start_game('John', 'Shinu')

        # 1. Pawn moving 3 squares from start
        fen_before = arb.board.fen()
        bad_pawn = arb.make_move('pawn to e5')
        self.assertFalse(bad_pawn['accepted'])
        self.assertTrue(bad_pawn.get('illegal'))
        self.assertEqual(arb.board.fen(), fen_before)
        self.assertEqual(bad_pawn['player_to_move'], 'John')

        # 2. Moving a pinned piece (leaves king in check)
        arb.board = chess.Board('4k3/8/8/8/4r3/8/4R3/4K3 w - - 0 1')
        fen_pin = arb.board.fen()
        bad_pin = arb.make_move('rook to d2')
        self.assertFalse(bad_pin['accepted'])
        self.assertTrue(bad_pin.get('illegal'))
        self.assertIn('check', bad_pin['reason'].lower())
        self.assertEqual(arb.board.fen(), fen_pin)

        # 3. Castling through check (Black rook on f8 attacks f1)
        arb.board = chess.Board('4kr2/8/8/8/8/8/8/4K2R w K - 0 1')
        fen_castle = arb.board.fen()
        bad_castle = arb.make_move('castle kingside')
        self.assertFalse(bad_castle['accepted'])
        self.assertTrue(bad_castle.get('illegal'))
        self.assertIn('check', bad_castle['reason'].lower())
        self.assertEqual(arb.board.fen(), fen_castle)

        # 4. Mixed SAN + spoken "check" ("Bb4 check") and illegal compact SAN ("Nxg5")
        arb.start_game('Shinu', 'John')
        for mv in ('e4', 'e5', 'Nf3', 'Nc6', 'Bc4', 'Bc5', 'c3', 'Nf6', 'd4', 'exd4', 'cxd4'):
            self.assertTrue(arb.make_move(mv)['accepted'], mv)
        chk = arb.make_move('Bb4 check')
        self.assertTrue(chk['accepted'] and chk['in_check'])
        self.assertEqual(chk['move_san'], 'Bb4+')

        # In check from Bb4+, pseudo-legal Nxg5 is rejected with check reason (not "no board square")
        fen_now = arb.board.fen()
        bad_san_check = arb.make_move('Nxg5')
        self.assertFalse(bad_san_check['accepted'])
        self.assertTrue(bad_san_check.get('illegal'))
        self.assertIn('king in check', bad_san_check['reason'].lower())
        self.assertEqual(arb.board.fen(), fen_now)

        # Unreachable compact SAN ("Nxh1") explains piece cannot reach square
        arb.make_move('Nc3')
        fen_blk = arb.board.fen()
        bad_san_reach = arb.make_move('Nxh1')
        self.assertFalse(bad_san_reach['accepted'])
        self.assertTrue(bad_san_reach.get('illegal'))
        self.assertIn('knight cannot reach h1', bad_san_reach['reason'].lower())
        self.assertEqual(arb.board.fen(), fen_blk)

    def test_chess_castling_en_passant_and_promotion(self):
        import chess

        arb = ChessArbiterManager()
        arb.start_game('John', 'Shinu')

        # Castling kingside & queenside legal cases
        arb.board = chess.Board('r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1')
        r_ks = arb.make_move('short castle')
        self.assertTrue(r_ks['accepted'])
        self.assertEqual(r_ks['move_san'], 'O-O')
        self.assertIn('Castles kingside', r_ks['announcement'])

        r_qs = arb.make_move('long castle')
        self.assertTrue(r_qs['accepted'])
        self.assertEqual(r_qs['move_san'], 'O-O-O')
        self.assertIn('Castles queenside', r_qs['announcement'])

        # En passant capture
        arb.start_game('John', 'Shinu')
        for mv in ('e4', 'a6', 'e5', 'd5'):
            self.assertTrue(arb.make_move(mv)['accepted'], mv)
        ep = arb.make_move('e takes d6')
        self.assertTrue(ep['accepted'])
        self.assertIn('en passant', ep['move_plain'].lower())

        # Promotion with named piece
        arb.start_game('John', 'Shinu')
        arb.board = chess.Board('7k/4P3/8/8/8/8/8/4K3 w - - 0 1')
        named_promo = arb.make_move('e8 knight')
        self.assertTrue(named_promo['accepted'])
        self.assertEqual(named_promo['move_uci'], 'e7e8n')
        self.assertIn('promotes to knight', named_promo['move_plain'].lower())

        # Promotion without named piece MUST ask ("Promote to queen?"), never assume silently
        arb.start_game('John', 'Shinu')
        arb.board = chess.Board('7k/4P3/8/8/8/8/8/4K3 w - - 0 1')
        fen_before = arb.board.fen()
        ask = arb.make_move('pawn to e8')
        self.assertFalse(ask['accepted'])
        self.assertTrue(ask.get('needs_promotion'))
        self.assertEqual(ask['announcement'], 'Promote to queen?')
        self.assertEqual(arb.board.fen(), fen_before)

        # Answering "yes" promotes to queen
        ans_q = arb.make_move('yes')
        self.assertTrue(ans_q['accepted'])
        self.assertEqual(ans_q['move_uci'], 'e7e8q')

        # Undo and answer "no, not queen, rook" -> promotes to rook
        arb.undo_move(1)
        ask2 = arb.make_move('e8')
        self.assertTrue(ask2.get('needs_promotion'))
        ans_r = arb.make_move('no, not queen, rook')
        self.assertTrue(ans_r['accepted'])
        self.assertEqual(ans_r['move_uci'], 'e7e8r')

    def test_chess_ambiguous_knight_prompts_disambiguation(self):
        import chess

        arb = ChessArbiterManager()
        arb.start_game('John', 'Shinu')
        # Classic Nbd7 / Nfd7 ambiguity for Black
        arb.board = chess.Board('rnbqkb1r/ppp2ppp/4pn2/3p4/3P4/2N2N2/PPP1PPPP/R1BQKB1R b KQkq - 0 4')
        fen_before = arb.board.fen()

        amb = arb.make_move('knight d7')
        self.assertFalse(amb['accepted'])
        self.assertTrue(amb.get('needs_disambiguation'))
        self.assertEqual(amb['candidates'], ['b8', 'f6'])
        self.assertEqual(amb['announcement'], 'Knight from b8 or f6?')
        self.assertEqual(arb.board.fen(), fen_before)

        resolved = arb.make_move('from f6')
        self.assertTrue(resolved['accepted'])
        self.assertEqual(resolved['move_uci'], 'f6d7')
        self.assertIn('John to move', resolved['announcement'])

    def test_chess_spoken_forms_queries_undo_resign_draw_stalemate(self):
        import chess

        arb = ChessArbiterManager()
        arb.start_game('John', 'Shinu')

        # Spoken forms: "e four", "knight f three", "bishop takes c6", "castle kingside"
        self.assertTrue(arb.make_move('e four')['accepted'])
        self.assertTrue(arb.make_move('e five')['accepted'])
        r_nf3 = arb.make_move('knight f three')
        self.assertTrue(r_nf3['accepted'])
        self.assertEqual(r_nf3['move_uci'], 'g1f3')
        self.assertEqual(r_nf3['announcement'], 'Knight to f3. Shinu to move.')

        self.assertTrue(arb.make_move('knight c six')['accepted'])
        self.assertTrue(arb.make_move('bishop to b five')['accepted'])
        self.assertTrue(arb.make_move('a six')['accepted'])
        r_bxc6 = arb.make_move('bishop takes c6')
        self.assertTrue(r_bxc6['accepted'])
        self.assertEqual(r_bxc6['move_san'], 'Bxc6')
        self.assertEqual(r_bxc6['announcement'], 'Bishop takes c6. Shinu to move.')

        # Mid-game queries
        self.assertIn('Shinu', arb.get_status('turn')['announcement'])
        self.assertIn('Bishop takes c6', arb.get_status('last_move')['announcement'])
        self.assertIn('not in check', arb.get_status('check')['announcement'])
        self.assertEqual(len(arb.get_status('moves')['moves_plain']), 7)

        # Undo once and undo twice
        u1 = arb.undo_move(1)
        self.assertEqual(u1['undone'], 1)
        self.assertEqual(u1['player_to_move'], 'John')
        u2 = arb.undo_move(2)
        self.assertEqual(u2['undone'], 2)
        self.assertEqual(len(arb.board.move_stack), 4)

        # Resignation requires confirmation & who is resigning
        r_unconf = arb.end_game(action='resign', resigned_by='', confirmed=False)
        self.assertFalse(r_unconf['ok'])
        self.assertTrue(r_unconf['needs_confirmation'])
        self.assertFalse(arb.game_over)

        r_conf = arb.end_game(action='resign', resigned_by='John', confirmed=True)
        self.assertTrue(r_conf['ok'] and r_conf['game_over'])
        self.assertEqual(r_conf['result'], '0-1')
        self.assertEqual(r_conf['announcement'], 'John resigns. Shinu wins.')

        # Agreed draw requires confirmation
        arb.start_game('John', 'Shinu')
        arb.make_move('e4')
        d_unconf = arb.end_game(action='draw', confirmed=False)
        self.assertFalse(d_unconf['ok'])
        self.assertTrue(d_unconf['needs_confirmation'])
        d_conf = arb.end_game(action='draw', confirmed=True)
        self.assertTrue(d_conf['ok'] and d_conf['game_over'])
        self.assertEqual(d_conf['result'], '1/2-1/2')

        # Stalemate detection: Kh8, Kf7, Qg1 -> Qg6 leaves Black with no legal moves and not in check
        arb.start_game('John', 'Shinu')
        arb.board = chess.Board('7k/5K2/8/8/8/8/8/6Q1 w - - 0 1')
        st = arb.make_move('queen to g6')
        self.assertTrue(st['accepted'] and st['game_over'] and st['draw'])
        self.assertEqual(st['termination'], 'stalemate')
        self.assertEqual(st['result'], '1/2-1/2')
        self.assertIn('Stalemate', st['announcement'])

        # ToolDispatcher round-trip & clean exit
        async def check_dispatcher_chess():
            bridge = TrackMateBridge(bridge_url='http://127.0.0.1:1', api_token='')
            disp = ToolDispatcher(bridge)
            s0 = await disp.execute('start_chess', {})
            self.assertTrue(s0['ask_players'])
            s1 = await disp.execute('start_chess', {'white_player': 'John', 'black_player': 'Shinu'})
            self.assertEqual(s1['announcement'], 'John White, Shinu Black. White to move.')
            m1 = await disp.execute('make_chess_move', {'move': 'e four'})
            self.assertTrue(m1['accepted'])
            q1 = await disp.execute('chess_status', {'query': 'last_move'})
            self.assertIn('Pawn to e4', q1['announcement'])
            ex = await disp.execute('end_chess', {'action': 'stop'})
            self.assertTrue(ex['ok'] and not ex['active'])
            self.assertFalse(disp.chess_arbiter.active)

        asyncio.run(check_dispatcher_chess())

    def test_chess_wake_collision_and_side_talk_english_guard(self):
        # No chess entry/exit/move phrase may collide with DEFAULT_VAD_WAKE_PHRASES
        for chess_phrase in (
            'start chess',
            'chess arbitrator',
            'stop chess',
            'end game',
            'checkmate',
            'stalemate',
            'e four',
            'pawn to e4',
            'knight f three',
            'bishop takes c6',
            'queen to d1',
            'castle kingside',
            'castle queenside',
            'short castle',
            'long castle',
            'undo',
            'take back',
            'I resign',
            'we agree a draw',
            'whose turn is it',
            'am I in check',
        ):
            self.assertEqual(
                match_wake_phrase(chess_phrase, DEFAULT_VAD_WAKE_PHRASES),
                '',
                f'Chess phrase collided with wake word: {chess_phrase}',
            )

        # Malayalam / non-move side-talk during a game never applies a move and stays English
        arb = ChessArbiterManager()
        arb.start_game('John', 'Shinu')
        fen_start = arb.board.fen()
        for side_talk in (
            'ente chaya evideya',
            'what is for dinner tonight',
            'shinu pass the water please',
        ):
            res = arb.make_move(side_talk)
            self.assertFalse(res['accepted'])
            self.assertEqual(arb.board.fen(), fen_start)
            self.assertIn('John to move', res['announcement'])

        # System instruction explicitly pins English-only & Malayalam side-talk ignore in chess mode
        self.assertIn('Chess Arbitrator Mode', SYSTEM_INSTRUCTION)
        self.assertIn('Malayalam side-talk is ignored completely', SYSTEM_INSTRUCTION)
        self.assertIn('strictly English-only (no exceptions)', SYSTEM_INSTRUCTION)
        self.assertIn('NEVER judge move legality', SYSTEM_INSTRUCTION)
        self.assertIn('corrects a misheard last move', SYSTEM_INSTRUCTION)

    def test_resumption_config_transient_errors_and_state_survival(self):
        # 1. Transient vs non-transient Live API error classification
        self.assertTrue(is_transient_live_error(RuntimeError('1011 None. This model is currently experiencing high demand.')))
        self.assertTrue(is_transient_live_error(RuntimeError('1006 abnormal connection closed')))
        self.assertTrue(is_transient_live_error(ConnectionResetError('reset by peer')))
        self.assertTrue(is_transient_live_error(TimeoutError('timed out')))
        self.assertFalse(is_transient_live_error(RuntimeError('401 Unauthenticated: invalid API key')))
        self.assertFalse(is_transient_live_error(RuntimeError('1008 Session closed due to client inactivity.')))
        self.assertFalse(is_transient_live_error(RuntimeError('400 INVALID_ARGUMENT')))

        # 2. Chess state survives cloud drop & produces exact "Back — Shinu to move." nudge + re-seed
        arb = ChessArbiterManager()
        pte = PteDrillManager()
        self.assertEqual(build_active_state_context(arb, pte), '')

        arb.start_game('John', 'Shinu')
        arb.make_move('e4')
        res = arb.resume_summary()
        self.assertIsNotNone(res)
        self.assertEqual(res['announcement'], 'Back — Shinu to move.')
        self.assertIn('White=John', res['context'])
        self.assertIn('Black=Shinu', res['context'])
        self.assertIn('FEN=', res['context'])

        nudge = build_reconnect_nudge(arb, pte)
        self.assertIn('Back — Shinu to move.', nudge)

        # 3. PTE drill detach_session preserves Shinu's round, tier lock, and current item
        pte.start_drill('repeat_sentence')
        pte.next_item()  # round 2
        pte.next_item()  # round 3 (tier 2)
        pte.next_item()  # round 4 (tier 2)
        r5 = pte.next_item(difficulty='too long')  # round 5, locked tier 1
        self.assertEqual(r5['round'], 5)
        self.assertEqual(pte.locked_tier, 1)
        prev_sentence = r5['sentence']

        pte.detach_session()
        self.assertTrue(pte.active)
        self.assertEqual(pte.round_num, 5)
        self.assertEqual(pte.locked_tier, 1)
        self.assertEqual(pte.current_item['sentence'], prev_sentence)

        pte_res = pte.resume_summary()
        self.assertIsNotNone(pte_res)
        self.assertIn('Repeat Sentence', pte_res['announcement'])
        self.assertIn('round 5', pte_res['announcement'])
        self.assertIn('locked_tier=1', pte_res['context'])

        # Next item after simulated drop STILL stays locked at Tier 1 (8-9 words)
        r6 = pte.next_item()
        self.assertEqual(r6['round'], 6)
        self.assertEqual(r6['difficulty_tier'], 1)
        self.assertLessEqual(r6['word_count'], 9)

        # 4. build_live_config wires SessionResumptionConfig(handle=...) and active_state_context
        class _FakeObj:
            def __init__(self, **kw):
                self.__dict__.update(kw)

        fake_types = SimpleNamespace(
            Modality=SimpleNamespace(AUDIO='AUDIO'),
            FunctionDeclaration=lambda **kw: _FakeObj(**kw),
            Tool=lambda **kw: _FakeObj(**kw),
            GoogleSearch=lambda **kw: _FakeObj(**kw),
            PrebuiltVoiceConfig=lambda **kw: _FakeObj(**kw),
            VoiceConfig=lambda **kw: _FakeObj(**kw),
            SpeechConfig=lambda **kw: _FakeObj(**kw),
            Part=lambda **kw: _FakeObj(**kw),
            Content=lambda **kw: _FakeObj(**kw),
            AudioTranscriptionConfig=lambda **kw: _FakeObj(**kw),
            EndSensitivity=SimpleNamespace(END_SENSITIVITY_LOW='END_SENSITIVITY_LOW'),
            AutomaticActivityDetection=lambda **kw: _FakeObj(**kw),
            RealtimeInputConfig=lambda **kw: _FakeObj(**kw),
            SessionResumptionConfig=lambda **kw: _FakeObj(**kw),
            LiveConnectConfig=lambda **kw: _FakeObj(**kw),
        )
        cfg = VoiceConfig(gemini_api_key='fake-key')
        ctx = build_active_state_context(arb, pte)
        live_cfg = build_live_config(cfg, fake_types, resumption_handle='handle-xyz', active_state_context=ctx)
        self.assertEqual(live_cfg.session_resumption.handle, 'handle-xyz')
        sys_txt = live_cfg.system_instruction.parts[0].text
        self.assertIn('ACTIVE LOCAL STATE', sys_txt)
        self.assertIn('White=John, Black=Shinu', sys_txt)
        self.assertIn('locked_tier=1', sys_txt)

        # 5. Explicit end_conversation clears BOTH chess and PTE state cleanly
        async def check_explicit_clear():
            bridge = TrackMateBridge(bridge_url='http://127.0.0.1:1', api_token='')
            disp = ToolDispatcher(bridge, pte_drill=pte, chess_arbiter=arb)
            await disp.execute('end_conversation', {})
            self.assertFalse(arb.active)
            self.assertFalse(pte.active)
            self.assertEqual(build_active_state_context(arb, pte), '')

        asyncio.run(check_explicit_clear())

    def test_chess_opponent_elo_mapping_dictate_wait_undo_hint_and_resilience(self):
        import chess
        import chess.engine
        import random

        class _FakeOpt:
            def __init__(self, mn=None, mx=None):
                self.min = mn
                self.max = mx

        class _FakeScore:
            def __init__(self, cp_white: int):
                self._cp = cp_white

            def pov(self, color: chess.Color):
                val = self._cp if color == chess.WHITE else -self._cp
                return SimpleNamespace(score=lambda mate_score=10000: val, mate=lambda: None)

        class _FakeStockfish:
            def __init__(self, *, uci_min: int = 1320, eval_white_cp: int = 0, crash_once: bool = False):
                self.id = {'name': 'MockStockfish'}
                self.options = {
                    'Threads': _FakeOpt(1, 64),
                    'Hash': _FakeOpt(1, 1024),
                    'Skill Level': _FakeOpt(0, 20),
                    'UCI_LimitStrength': _FakeOpt(),
                    'UCI_Elo': _FakeOpt(uci_min, 2850),
                }
                self.configured: list[dict] = []
                self.current_opts: dict = {}
                self.quit_called = False
                self._eval_white_cp = eval_white_cp
                self._crash_once = crash_once

            def configure(self, opts: dict):
                self.configured.append(dict(opts))
                self.current_opts.update(opts)

            def play(self, board: chess.Board, limit):
                if self._crash_once:
                    self._crash_once = False
                    raise chess.engine.EngineTerminatedError('simulated crash')
                mv = next(iter(board.legal_moves))
                return SimpleNamespace(move=mv)

            def analyse(self, board: chess.Board, limit, multipv: int = 1):
                if self._crash_once:
                    self._crash_once = False
                    raise chess.engine.EngineTerminatedError('simulated crash')
                moves = list(board.legal_moves)[:max(1, multipv)]
                out = []
                for idx, mv in enumerate(moves):
                    out.append({'pv': [mv], 'score': _FakeScore(self._eval_white_cp - idx * 40)})
                return out if multipv > 1 else out[0]

            def quit(self):
                self.quit_called = True

        # 1. Elo >= 1320 uses UCI_LimitStrength + UCI_Elo; Elo < 1320 NEVER sets sub-1320 UCI_Elo
        created: list[_FakeStockfish] = []

        def factory_1320(_path: str):
            eng = _FakeStockfish(uci_min=1320)
            created.append(eng)
            return eng

        # Patch binary finder by pointing binary_path to sys.executable (guaranteed executable file)
        import sys as _sys

        eng_ctrl = StockfishOpponentEngine(
            binary_path=_sys.executable,
            engine_factory=factory_1320,
            rng=random.Random(42),
        )
        b = chess.Board()
        mv_hi, meta_hi = eng_ctrl.choose_move(b, elo=1500)
        self.assertIn(mv_hi, b.legal_moves)
        self.assertTrue(meta_hi['used_uci_elo'])
        self.assertEqual(created[0].current_opts.get('UCI_LimitStrength'), True)
        self.assertEqual(created[0].current_opts.get('UCI_Elo'), 1500)

        # Sub-1320 path must NOT set UCI_Elo and must set UCI_LimitStrength=False + Skill Level
        created[0].configured.clear()
        mv_lo, meta_lo = eng_ctrl.choose_move(b, elo=950)
        self.assertIn(mv_lo, b.legal_moves)
        self.assertFalse(meta_lo['used_uci_elo'])
        self.assertTrue(meta_lo['approximate'])
        for cfg_call in created[0].configured:
            self.assertNotIn('UCI_Elo', cfg_call)
        self.assertEqual(created[0].current_opts.get('UCI_LimitStrength'), False)
        self.assertIn('Skill Level', created[0].current_opts)

        # Engine with Debian Stockfish 15.1 min=1350 safely routes 1330 to sub-floor instead of invalid UCI_Elo
        created_15: list[_FakeStockfish] = []
        eng_15 = StockfishOpponentEngine(
            binary_path=_sys.executable,
            engine_factory=lambda _p: (created_15.append(_FakeStockfish(uci_min=1350)) or created_15[-1]),
            rng=random.Random(7),
        )
        _, meta_1330 = eng_15.choose_move(b, elo=1330)
        self.assertFalse(meta_1330['used_uci_elo'])
        self.assertEqual(eng_15.uci_elo_floor, 1350)
        eng_15.close()
        self.assertTrue(created_15[0].quit_called)

        # 2. Opponent start defaults, overrides, stronger/weaker clamping, dictate-then-wait, undo, hint
        opp_instances: list[_FakeStockfish] = []

        def opp_factory(_path: str):
            # eval_white_cp=-200 means Black (engine) is ahead by +200 cp -> declines draw!
            inst = _FakeStockfish(uci_min=1320, eval_white_cp=-200)
            opp_instances.append(inst)
            return inst

        arb = ChessArbiterManager(
            default_elo=1400,
            engine=StockfishOpponentEngine(
                binary_path=_sys.executable,
                engine_factory=opp_factory,
                rng=random.Random(1),
            ),
        )
        # Default start: White=John, Black=TrackMate at 1400
        s0 = arb.start_opponent_game()
        self.assertTrue(s0['ok'] and s0['mode'] == 'opponent')
        self.assertEqual(s0['human_color'], 'white')
        self.assertEqual(s0['elo'], 1400)
        self.assertIn('You are White, I am Black at 1400', s0['announcement'])

        # Voice rating/colour override: Black at 1600 -> TrackMate dictates White's opening move & waits
        s_blk = arb.start_opponent_game(human_color='black', elo=1600)
        self.assertTrue(s_blk['ok'] and s_blk['pending_engine_confirmation'])
        self.assertEqual(s_blk['elo'], 1600)
        self.assertIn('My move:', s_blk['announcement'])
        self.assertIn('from ', s_blk['engine_move_dictation'])

        # Start fresh as White at 1400 for full dictate-then-wait + undo + hint test
        arb.start_opponent_game(human_color='white', elo=1400)
        m1 = arb.make_move('e4')
        self.assertTrue(m1['accepted'] and m1['pending_engine_confirmation'])
        self.assertEqual(len(arb.board.move_stack), 1)  # Engine move held unpushed until "Done"
        self.assertIn('My move:', m1['announcement'])

        # "Repeat" re-dictates without changing board
        rep = arb.confirm_engine_move('repeat')
        self.assertTrue(rep['ok'] and rep['pending_engine_confirmation'])
        self.assertEqual(rep['engine_move_dictation'], m1['engine_move_dictation'])
        self.assertEqual(len(arb.board.move_stack), 1)

        # John's move input MUST NOT be accepted while engine move is pending confirmation!
        blocked = arb.make_move('knight f3')
        self.assertFalse(blocked['accepted'])
        self.assertTrue(blocked['pending_engine_confirmation'])
        self.assertEqual(len(arb.board.move_stack), 1)

        # "Done" commits engine move and hands turn back to John
        done = arb.confirm_engine_move('done')
        self.assertTrue(done['ok'] and done['confirmed'] and not done['pending_engine_confirmation'])
        self.assertEqual(len(arb.board.move_stack), 2)
        self.assertEqual(arb.board.turn, chess.WHITE)

        # Strength adjustment (+100 / -100) and clamping (400..2850)
        self.assertEqual(arb.adjust_rating(direction='stronger')['elo'], 1500)
        self.assertEqual(arb.adjust_rating(direction='weaker')['elo'], 1400)
        self.assertEqual(arb.adjust_rating(elo=9999)['elo'], 2850)
        self.assertEqual(arb.adjust_rating(elo=50)['elo'], 400)
        arb.adjust_rating(elo=1450)

        # Hint runs in a SEPARATE full-strength instance and MUST NOT alter opponent engine options!
        opp_eng = opp_instances[0]
        opp_opts_before = dict(opp_eng.current_opts)
        instances_before = len(opp_instances)
        hint = arb.get_hint()
        self.assertTrue(hint['ok'] and hint['is_hint'])
        self.assertIn('Hint:', hint['announcement'])
        self.assertEqual(len(opp_instances), instances_before + 1)
        self.assertTrue(opp_instances[-1].quit_called)  # Separate hint instance closed cleanly
        self.assertEqual(opp_eng.current_opts, opp_opts_before)  # Opponent options untouched!

        # Draw offer declined when engine is clearly better (+200 cp)
        draw_decl = arb.end_game(action='draw')
        self.assertTrue(draw_decl['ok'] and not draw_decl['draw_accepted'] and not arb.game_over)
        self.assertIn('decline', draw_decl['announcement'].lower())

        # Desync recovery reads back confirmed moves & offers undo
        desync = arb.get_status('desync')
        self.assertTrue(desync['ok'])
        self.assertIn('undo', desync['announcement'].lower())

        # Opponent undo reverts a FULL round (2 half-moves) back to John's turn
        u_round = arb.undo_move()
        self.assertTrue(u_round['ok'] and u_round['undone'] == 2)
        self.assertEqual(len(arb.board.move_stack), 0)
        self.assertEqual(arb.board.turn, chess.WHITE)

        # Regression (18 Dec 22:00 live bug): undo(count=2) while an engine move is PENDING
        # must count the discarded pending move as 1 of the 2 pops and land on WHITE (John), never BLACK!
        arb.make_move('e4')
        arb.confirm_engine_move('done')
        arb.make_move('knight f3')
        arb.confirm_engine_move('done')
        arb.make_move('h3')
        arb.confirm_engine_move('done')
        # Now John mis-announces Nh4 -> engine computes pending reply (unpushed)
        m_nh4 = arb.make_move('knight to h4')
        self.assertTrue(m_nh4['accepted'] and m_nh4['pending_engine_confirmation'])
        u_fix = arb.undo_move(count=2)
        self.assertTrue(u_fix['ok'])
        self.assertEqual(arb.board.turn, chess.WHITE)  # MUST be John's turn!
        self.assertEqual(len(arb.board.move_stack), 6)  # Kept Black's prior confirmed move intact!
        # Now Nf3->h2 succeeds immediately!
        m_nh2 = arb.make_move('knight from f3 to h2')
        self.assertTrue(m_nh2['accepted'])
        self.assertEqual(m_nh2['move_uci'], 'f3h2')
        arb.confirm_engine_move('done')

        # Turn-mismatch guard: if explicit single undo leaves board on TrackMate's turn,
        # make_move refuses with turn_mismatch instead of validating John's move as Black!
        arb.undo_move(single=True)
        self.assertEqual(arb.board.turn, chess.BLACK)
        tm = arb.make_move('pawn to a4')
        self.assertFalse(tm['accepted'])
        self.assertTrue(tm.get('turn_mismatch'))
        self.assertIn('my turn', tm['announcement'].lower())
        arb.undo_move(single=True)  # back to White

        # Undo after checkmate reopens the game in opponent mode
        arb.board = chess.Board()
        for uci in ('f2f3', 'e7e5', 'g2g4', 'd8h4'):
            arb.board.push(chess.Move.from_uci(uci))
            arb.plain_history.append(uci)
            arb.san_history.append(uci)
        arb.game_over = True
        arb.result = '0-1'
        arb.termination = 'checkmate'
        u_mate = arb.undo_move()
        self.assertTrue(u_mate['ok'] and u_mate['reopened'] and not arb.game_over)
        self.assertEqual(len(arb.board.move_stack), 2)

        # Clean stop shuts down Stockfish process
        arb.end_game(action='stop')
        self.assertTrue(opp_eng.quit_called)

        # 3. Engine crash mid-game restarts ONCE automatically; missing binary fails plainly without hurting arbitrator!
        crash_count = []

        def crash_once_factory(_p: str):
            first = len(crash_count) == 0
            inst = _FakeStockfish(uci_min=1320, crash_once=first)
            crash_count.append(inst)
            return inst

        arb_crash = ChessArbiterManager(
            engine=StockfishOpponentEngine(binary_path=_sys.executable, engine_factory=crash_once_factory)
        )
        arb_crash.start_opponent_game()
        recovered = arb_crash.make_move('e4')
        self.assertTrue(recovered['ok'] and recovered['pending_engine_confirmation'])
        self.assertEqual(len(crash_count), 2)  # Crashed once, restarted once cleanly!
        arb_crash.close_engine()

        arb_missing = ChessArbiterManager(
            engine=StockfishOpponentEngine(
                binary_path='/nonexistent/path/stockfish-missing',
                engine_factory=lambda _p: (_ for _ in ()).throw(FileNotFoundError('missing')),
            )
        )
        # Force find_stockfish_binary miss by pointing factory to fail even if host has stockfish
        fail_opp = arb_missing.start_opponent_game()
        self.assertFalse(fail_opp['ok'])
        self.assertTrue(fail_opp['engine_unavailable'])
        self.assertIn('Arbitrator mode still works', fail_opp['announcement'])
        # Arbitrator mode MUST still work cleanly!
        arb_ok = arb_missing.start_game('John', 'Shinu')
        self.assertTrue(arb_ok['ok'] and arb_missing.make_move('e4')['accepted'])

        # 4. Wake-phrase collision guard & Malayalam side-talk during opponent mode
        for opp_phrase in (
            'play chess against me',
            'play me at 1600',
            'play stronger',
            'play weaker',
            'done',
            'played',
            'repeat',
            'board is wrong',
            'that piece is not there',
            'give me a hint',
            'I offer a draw',
            'blunder review',
            'undo once',
        ):
            self.assertEqual(
                match_wake_phrase(opp_phrase, DEFAULT_VAD_WAKE_PHRASES),
                '',
                f'Opponent phrase collided with wake word: {opp_phrase}',
            )

        arb_side = ChessArbiterManager(
            engine=StockfishOpponentEngine(binary_path=_sys.executable, engine_factory=opp_factory)
        )
        arb_side.start_opponent_game()
        fen_start = arb_side.board.fen()
        side_res = arb_side.make_move('ente chaya evideya')
        self.assertFalse(side_res['accepted'])
        self.assertEqual(arb_side.board.fen(), fen_start)
        arb_side.close_engine()

        # Dictation helper always includes explicit from-square and to-square
        dict_text = describe_move_dictation(chess.Board(), chess.Move.from_uci('g1f3'))
        self.assertEqual(dict_text, 'knight from g1 to f3')

        self.assertIn('Chess Opponent Mode', SYSTEM_INSTRUCTION)
        self.assertIn('DICTATE-THEN-WAIT PROTOCOL', SYSTEM_INSTRUCTION)

    def test_voice_show_manager_safety_and_dispatcher(self):
        from trackmate_voice.shows import ShowManager, resolve_show_name

        # Alias resolution covers natural spoken requests
        self.assertEqual(resolve_show_name('radar show'), 'radar')
        self.assertEqual(resolve_show_name('police lights'), 'police')
        self.assertEqual(resolve_show_name('Red Light, Green Light'), 'redlight')
        self.assertEqual(resolve_show_name('fireworks'), 'fireworks')
        self.assertEqual(resolve_show_name('Jingle Bells'), 'christmas')
        self.assertIsNone(resolve_show_name('make coffee'))

        class _FakeProc:
            def __init__(self) -> None:
                self.pid = None
                self._rc = None
                self.terminated = False

            def poll(self):
                return self._rc

            def terminate(self):
                self.terminated = True
                self._rc = 0

            def wait(self, timeout=None):
                self._rc = 0
                return 0

            def kill(self):
                self._rc = -9

        class _FakeBridge:
            def __init__(self, status):
                self.status = status
                self.stopped = False

            def get_status(self):
                return self.status

            def stop_robot(self):
                self.stopped = True
                return {'ok': True}

        launched_cmds: list[list[str]] = []
        cleanup_cmds: list[list[str]] = []

        def fake_popen(cmd, **_kwargs):
            launched_cmds.append(list(cmd))
            return _FakeProc()

        def fake_run(cmd, **_kwargs):
            cleanup_cmds.append(list(cmd))

        # 1. Default show runs lights-only even without --lights-only spoken (quiet motion_note)
        bridge = _FakeBridge({'charging': False, 'battery_mv': 8271, 'battery_pct': 91, 'nav_state': 'idle'})
        mgr = ShowManager(bridge, show_bin='/bin/true', popen_fn=fake_popen, run_fn=fake_run)
        res = mgr.start_show('fireworks')
        self.assertTrue(res['ok'])
        self.assertFalse(res['dance'])
        self.assertEqual(res['motion_note'], '')
        self.assertIn('--lights-only', launched_cmds[-1])
        self.assertNotIn('--dance', launched_cmds[-1])

        # 2. High-voltage float (8271 mV) blocks dance unless unplugged_confirmed=True
        res_float = mgr.start_show('fireworks', dance=True, unplugged_confirmed=False)
        self.assertTrue(res_float['ok'])
        self.assertFalse(res_float['dance'])
        self.assertIn('8.27V', res_float['motion_note'])
        self.assertIn('--lights-only', launched_cmds[-1])

        # 3. Confirmed unplugged at 8271 mV allows dance
        res_ok = mgr.start_show('fireworks', dance=True, unplugged_confirmed=True)
        self.assertTrue(res_ok['ok'])
        self.assertTrue(res_ok['dance'])
        self.assertIn('--dance', launched_cmds[-1])
        self.assertIn('--unplugged', launched_cmds[-1])

        # 4. charging=True ALWAYS blocks dance even if unplugged_confirmed=True
        bridge.status = {'charging': True, 'battery_mv': 8350, 'battery_pct': 97, 'nav_state': 'idle'}
        res_chg = mgr.start_show('christmas', dance=True, unplugged_confirmed=True)
        self.assertTrue(res_chg['ok'])
        self.assertFalse(res_chg['dance'])
        self.assertIn('--lights-only', launched_cmds[-1])

        # 5. ToolDispatcher routes list_shows, start_show, stop_show, and stop_robot stops active show
        dispatcher = ToolDispatcher(bridge, show_manager=mgr)
        listed = asyncio.run(dispatcher.execute('list_shows', {}))
        self.assertTrue(listed['ok'])
        self.assertIn('radar', [s['id'] for s in listed['shows']])

        started = asyncio.run(dispatcher.execute('start_show', {'show': 'radar show'}))
        self.assertTrue(started['ok'])
        self.assertEqual(started['show'], 'radar')

        stop_res = asyncio.run(dispatcher.execute('stop_robot', {}))
        self.assertTrue(stop_res['ok'])
        self.assertTrue(bridge.stopped)
        # Clean SIGTERM exit skips redundant `trackmate-show off` spawn
        self.assertEqual(cleanup_cmds, [])

        # Calling stop_show with no active show still runs fallback `off` to clear stray LEDs
        off_res = asyncio.run(dispatcher.execute('stop_show', {}))
        self.assertTrue(off_res['ok'])
        self.assertTrue(any(c[-1] == 'off' for c in cleanup_cmds))

        # News RSS offset pagination
        rss_xml = (
            b'<rss><channel>'
            b'<item><title>Story 1</title></item>'
            b'<item><title>Story 2</title></item>'
            b'<item><title>Story 3</title></item>'
            b'<item><title>Story 4</title></item>'
            b'<item><title>Story 5</title></item>'
            b'</channel></rss>'
        )
        page2 = parse_rss_headlines(rss_xml, max_items=2, offset=3)
        self.assertEqual([h['title'] for h in page2], ['Story 4', 'Story 5'])

        self.assertIn('Light & Dance Show Mode', SYSTEM_INSTRUCTION)

    def test_memory_digest_formatting_cap_and_silent_failure(self):
        import types
        from trackmate_voice.bridge import TrackMateBridge, format_memory_digest

        # 1. Normal events: last room, last failure, battery trend (rising + charging)
        events = [
            {'type': 'charging_start', 'room': 'study', 'battery_mv': 7950, 'detail': {'source': 'fast_jump'}},
            {
                'type': 'nav_failure',
                'room': 'study',
                'battery_mv': 7820,
                'detail': {'reason': 'obstacle_halt', 'goal_room': 'study', 'outcome': 'stopped'},
            },
            {'type': 'room_arrival', 'room': 'hall', 'battery_mv': 7760, 'detail': {}},
        ]
        digest = format_memory_digest(events, max_chars=300)
        self.assertIn('Last room: Study', digest)
        self.assertIn('Last failure: obstacle halt toward Study (stopped)', digest)
        self.assertIn('Battery: 7.95V (rising, charging)', digest)
        self.assertLessEqual(len(digest), 300)

        # 2. Hard 300-char cap enforced on verbose events
        long_events = [
            {
                'type': 'nav_failure',
                'room': 'study_' + ('x' * 120),
                'battery_mv': 7700,
                'detail': {'reason': 'plan_failure_' + ('y' * 200), 'goal_room': 'study', 'outcome': 'stopped'},
            },
        ]
        capped = format_memory_digest(long_events, max_chars=300)
        self.assertLessEqual(len(capped), 300)
        self.assertTrue(capped.endswith('...'))

        # 3. Bridge down -> get_memory_digest fails silently returning ''
        down_bridge = TrackMateBridge(bridge_url='http://127.0.0.1:1', timeout_sec=0.1)
        self.assertEqual(down_bridge.get_memory_digest(), '')

        # 4. Injected into build_live_config system_instruction
        cfg = VoiceConfig(gemini_api_key='test-key')
        fake_types = types.SimpleNamespace(
            Tool=lambda **kw: kw,
            FunctionDeclaration=lambda **kw: kw,
            Schema=lambda **kw: kw,
            Type=types.SimpleNamespace(OBJECT='OBJECT', STRING='STRING', INTEGER='INTEGER', BOOLEAN='BOOLEAN'),
            GoogleSearch=lambda: 'gs',
            VoiceConfig=lambda **kw: kw,
            PrebuiltVoiceConfig=lambda **kw: kw,
            SpeechConfig=lambda **kw: kw,
            Modality=types.SimpleNamespace(AUDIO='AUDIO'),
            Content=lambda **kw: kw,
            Part=lambda **kw: kw,
            AudioTranscriptionConfig=lambda **kw: kw,
            LiveConnectConfig=lambda **kw: kw,
        )
        live_cfg = build_live_config(cfg, fake_types, memory_digest=digest)
        sys_text = live_cfg['system_instruction']['parts'][0]['text']
        self.assertIn('RECENT MEMORY DIGEST:', sys_text)
        self.assertIn('Last room: Study', sys_text)

    def test_birthday_show_bridge_routing_config_env_and_memory_notes(self):
        import os
        from trackmate_voice.shows import ShowManager, resolve_show_name

        # 1. Birthday show & public-domain tune aliases resolve cleanly
        self.assertEqual(resolve_show_name('Happy Birthday'), 'birthday')
        self.assertEqual(resolve_show_name('birthday show'), 'birthday')
        self.assertEqual(resolve_show_name('ode to joy'), 'disco')
        self.assertEqual(resolve_show_name('twinkle twinkle'), 'rainbow')

        # 2. Bridge-first ShowManager routes start_show / stop_show through bridge API
        class _BridgeWithShows:
            def __init__(self):
                self.started = []
                self.stopped = 0
                self.notes = []

            def start_show(self, name, *, dance=False, tune=None, unplugged_confirmed=False):
                self.started.append((name, dance, tune, unplugged_confirmed))
                return {'ok': True, 'dance': dance, 'message': f'Started {name}'}

            def stop_show(self):
                self.stopped += 1
                return {'ok': True, 'stopped': True}

            def go_to_room(self, room, *, unplugged_confirmed=False):
                return {'ok': True, 'room': room}

            def stop_robot(self):
                return {'ok': True}

            def post_memory_note(self, text, *, event_type='note', room=None, detail=None):
                self.notes.append((event_type, text, room))
                return {'ok': True}

        b = _BridgeWithShows()
        mgr = ShowManager(b, prefer_bridge=True)
        res = mgr.start_show('happy birthday', dance=False, quiet=False)
        self.assertTrue(res['ok'])
        self.assertEqual(res['show'], 'birthday')
        self.assertEqual(b.started, [('birthday', False, True, False)])

        sres = mgr.stop_show()
        self.assertTrue(sres['ok'])
        self.assertEqual(b.stopped, 1)

        # 3. ToolDispatcher logs voice_command notes on go_to_room & stop_robot
        disp = ToolDispatcher(b, show_manager=mgr)
        asyncio.run(disp.execute('go_to_room', {'room': 'study'}))
        asyncio.run(disp.execute('stop_robot', {}))
        self.assertEqual(b.notes[0][0], 'voice_command')
        self.assertEqual(b.notes[0][2], 'study')
        self.assertEqual(b.notes[1][0], 'voice_command')

        # 4. VoiceConfig.from_env handles blank numeric env vars without crashing
        old_vol = os.environ.get('TRACKMATE_SPEAKER_VOLUME')
        try:
            os.environ['TRACKMATE_SPEAKER_VOLUME'] = ''
            cfg = VoiceConfig.from_env()
            self.assertEqual(cfg.speaker_volume_pct, 80)
        finally:
            if old_vol is None:
                os.environ.pop('TRACKMATE_SPEAKER_VOLUME', None)
            else:
                os.environ['TRACKMATE_SPEAKER_VOLUME'] = old_vol

    def test_audit_regressions_estop_order_show_refusal_chess_and_pte(self):
        import chess
        from trackmate_voice.chess_engine import EngineUnavailableError
        from trackmate_voice.shows import MIN_MOTION_BATTERY_PCT, ShowManager

        # 1. E-STOP calls bridge.stop_robot() BEFORE show_manager.stop_show()
        call_order = []

        class _OrderBridge:
            def stop_robot(self):
                call_order.append('stop_robot')
                return {'ok': True}

        class _OrderShowMgr:
            active_show = 'christmas'

            def stop_show(self, *, turn_off_leds=True):
                call_order.append('stop_show')
                return {'ok': True}

        disp = ToolDispatcher(_OrderBridge(), show_manager=_OrderShowMgr())
        asyncio.run(disp.execute('stop_robot', {}))
        self.assertEqual(call_order, ['stop_robot', 'stop_show'])

        # 2. Any bridge show refusal is final (never falls through to CLI --dance) + 20% battery threshold
        self.assertEqual(MIN_MOTION_BATTERY_PCT, 20)
        cli_launched = []

        class _RefusingBridge:
            def start_show(self, name, *, dance=False, tune=None, unplugged_confirmed=False):
                return {'ok': False, 'error': 'Obstacle too close on left (0.35 m < 0.50 m)'}

            def stop_show(self):
                return {'ok': True}

        mgr = ShowManager(
            _RefusingBridge(),
            show_bin='/bin/true',
            popen_fn=lambda cmd, **kw: cli_launched.append(cmd),
            prefer_bridge=True,
        )
        refused = mgr.start_show('christmas', dance=True)
        self.assertFalse(refused['ok'])
        self.assertEqual(cli_launched, [])

        # 3 & 5. Stockfish failure rolls back human move (not stranded) and refuses failed draw eval
        class _FailingEngine:
            uci_elo_floor = 1350

            def __init__(self):
                self.fail_next = False
                self.fail_draw = False

            def start(self):
                pass

            def ensure_available(self):
                return {'uci_elo_min': 1350, 'uci_elo_max': 2850}

            def close(self):
                pass

            def describe_strength(self, elo):
                return (elo, False, 'exact')

            def choose_move(self, board, elo=1400):
                if self.fail_next:
                    raise EngineUnavailableError('simulated stockfish crash')
                mv = next(iter(board.legal_moves))
                return mv, {'elo': elo}

            def evaluate_draw_offer(self, board, engine_color):
                if self.fail_draw:
                    raise EngineUnavailableError('draw eval failed')
                return {'accept': False, 'eval_cp': 100}

        eng = _FailingEngine()
        arb = ChessArbiterManager(engine=eng)
        arb.start_opponent_game(human_color='white', elo=1400)

        # Mid-game Stockfish failure rolls back human move so White can move again
        eng.fail_next = True
        r_fail = arb.make_move('e4')
        self.assertFalse(r_fail['ok'])
        self.assertTrue(r_fail['rolled_back'])
        self.assertEqual(arb.board.turn, chess.WHITE)
        self.assertEqual(len(arb.board.move_stack), 0)

        # Recovery: once engine responds again, human can play e4 without being stranded
        eng.fail_next = False
        r_ok = arb.make_move('e4')
        self.assertTrue(r_ok['ok'])
        self.assertTrue(r_ok['pending_engine_confirmation'])

        # Failed draw evaluation does NOT accept draw or end game
        eng.fail_draw = True
        r_draw = arb.end_game(action='draw')
        self.assertFalse(r_draw['ok'])
        self.assertFalse(r_draw['draw_accepted'])
        self.assertFalse(arb.game_over)

        # 4. PTE retry during Read Aloud stays in Read Aloud (does not replay Repeat Sentence)
        pte = PteDrillManager()
        pte.start_drill('repeat_sentence')
        ra = pte.next_item(drill='read_aloud')
        self.assertEqual(ra['drill_type'], 'read_aloud')
        retried = pte.retry_item('current')
        self.assertTrue(retried['ok'])
        self.assertEqual(retried['drill_type'], 'read_aloud')
        self.assertTrue(retried.get('is_retry'))


if __name__ == '__main__':
    unittest.main()
