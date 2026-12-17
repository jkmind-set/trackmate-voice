import asyncio
import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from types import SimpleNamespace

from trackmate_voice.audio import ALARM_CHIME_PCM, SLEEP_CHIME_PCM, WAKE_CHIME_PCM, AudioSpeaker, rms_level
from trackmate_voice.bridge import TrackMateBridge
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
    build_live_config,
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
        self.assertEqual(len(by_name), 18)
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


if __name__ == '__main__':
    unittest.main()
