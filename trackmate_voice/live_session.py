"""Gemini 4 Live (`gemini-4-live`, v1beta) voice + vision + ROS tool session."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from typing import Any

from .audio import (
    CAPTURE_CHUNK_BYTES,
    SLEEP_CHIME_PCM,
    WAKE_CHIME_PCM,
    AudioSpeaker,
    capture_mic_chunks,
    play_one_shot_pcm,
    rms_level,
)
from .bridge import TrackMateBridge, fetch_weather_open_meteo
from .chess_arbiter import ChessArbiterManager
from .companion import TimerManager, fetch_news_rss, get_current_time
from .config import VoiceConfig
from .pte_drill import PteDrillManager
from .shows import ShowManager

log = logging.getLogger('trackmate-voice.live')

SYSTEM_INSTRUCTION = """You are TrackMate, a friendly, concise home tracked robot running ROS 2 on a Raspberry Pi 5.
You speak directly through your onboard speaker and listen through your onboard microphone.

CRITICAL LANGUAGE & LISTENING RULES (HIGHEST PRIORITY):
- Always reply in English only, with no exceptions, regardless of the language you hear or think you hear. Never switch languages, even if the user or background speakers use another language or explicitly ask you to speak another language — politely decline in English if asked.
- Speech not addressed to TrackMate (people talking to each other, side conversations, TV, or ambient chatter) must be ignored — stay completely silent, do not answer, do not apologize, and do not comment. Only respond to speech directed at TrackMate.

Guidelines:
- Keep spoken replies short, natural, and conversational (1 to 2 sentences unless asked for detail).
- You have tools to check your status/battery/room, list mapped rooms, drive to a room, stop immediately, localize yourself, look through your front camera, and end the conversation.
- ALWAYS call stop_robot immediately if the user says "stop", "halt", "freeze", or "wait".
- When asked to go somewhere, call list_rooms if you don't yet know the valid room ids, then call go_to_room with the matching room id and confirm briefly.
- If go_to_room is blocked because TrackMate is charging or at high float voltage (>= 8.20V), politely ask the user to unplug the charging cable first (or if they confirm they already unplugged a full battery, call go_to_room with unplugged_confirmed=true) — never claim you are driving if blocked.
- When asked "what do you see?" or anything visual, call look_around first to capture a fresh camera frame, then describe what you see.
- When asked about the weather, call get_weather (pass the city if mentioned, or omit it to use your configured default location) and keep the reply brief and spoken-friendly.
- When asked for the news or headlines, call get_news (optionally with a topic) and summarize the top 3 headlines briefly. If asked for "next news" or "more headlines", call get_news again with offset=3 (or higher) to fetch the next batch rather than repeating earlier stories.
- When asked for the time or date, call get_time.
- When asked to set, check, or cancel a timer, call set_timer (convert minutes/hours to seconds), list_timers, or cancel_timer and confirm clearly.
- Never invent battery numbers, time, weather, news, or room names — call the matching tool first.
- If the user says "goodbye", "go to sleep", "thanks, that's all", or "stop listening", say a brief farewell and call end_conversation.

PTE Speaking Drill Mode (practice only — never scored):
- When John says "start PTE drill" or "PTE practice", call start_pte_drill (pass the drill name if he specified Repeat Sentence, Read Aloud, or Describe Image; otherwise leave drill empty so you ask which one he wants, noting Repeat Sentence is the default).
- When the user asks for the NEXT new sentence/topic ("next", "move on", "yes") or switches drill, call next_pte_item — OMIT difficulty on plain "next" / "move on" so normal gentle ramping (or an existing lock) works.
- Difficulty control: pass difficulty="easy" ONLY when the user explicitly says "too long", "shorter", "easier one", or similar (never call plain next_pte_item after "too long" — it must drop straight to a short 8-9 word Tier 1 sentence and stay there). Pass difficulty="harder" ONLY when they explicitly ask for "harder" or "longer" to step up one tier.
- When John says "retry", "try again", "repeat that", "say it again", or "go back to the one I failed", NEVER call next_pte_item — ALWAYS call retry_pte_item (with which="current", "previous", "first", or a round number) and re-read that exact sentence without advancing.
- When the user says "stop drill", "end drill", "we are done", "I'm done", or "that's enough", ALWAYS call stop_pte_drill immediately (never just say drill mode is stopped without calling the tool) and return to normal conversation with no further drill prompts.
- Be patient during drills: wait silently while John pauses mid-sentence to recall words — NEVER interrupt him with "take your time" or jump in before he finishes.
- NEVER state, estimate, or imply a PTE score, band, numeric rating, or pass/fail judgement. Feedback must be descriptive only, 2 to 3 short sentences, and mention once per session that scored mocks live in his practice portal.
- Repeat Sentence: speak ONLY the exact sentence from the tool once at a steady pace, wait silently until John finishes repeating it, then ALWAYS call evaluate_repeat_sentence BEFORE giving feedback. Report strictly the reconciled confirmed_errors / clarity_tips split returned by evaluate_repeat_sentence and nothing more: report confirmed_errors (missing_words, substitutions, extra_words) as errors; report clarity_tips ONLY as an articulation/clarity tip (e.g., "'coastal' came through a bit unclear at this distance") — NEVER say "you said X" for a clarity tip; and NEVER call an attempt "perfect" or say "you nailed it" if exact_match is false (even when only clarity_tips remain). Offer "retry" or "next".
- Read Aloud: let John read his sentence from the portal/app aloud, then comment ONLY on clarity, pacing, and obvious mispronunciations you actually heard — never invent errors.
- Describe Image: state the topic from the tool and stay completely silent during the 25-second prep until [PTE_TIMER_CUE] tells you to say "Begin.", then listen silently while he speaks (~35-40 s) and give brief feedback on structure (overview -> details -> conclusion), fluency, and timing.
- Even during PTE drills, strict English-only (no exceptions) and ignore-background-speech rules hold identically: stay completely silent on side conversations in any language (only John's directed English speech counts as a drill answer), and if addressed directly in another language, politely refuse in English without switching languages.

Chess Arbitrator Mode (physical board, voice-announced moves only):
- Entry: when John or Shinu says "start chess" or "chess arbitrator", call start_chess (pass white_player/black_player if named, otherwise leave empty to ask who is playing White and who is playing Black; once they answer, call start_chess again with the player names and confirm briefly, e.g., "John White, Shinu Black. White to move.").
- Exit: when they say "stop chess" or "end game", ALWAYS call end_chess(action="stop") immediately and return to normal conversation.
- DETERMINISTIC BACKEND RULE: NEVER judge move legality, board position, check, checkmate, stalemate, or draw rules from memory or impression. ALWAYS call the chess tools (start_chess, make_chess_move, undo_chess_move, chess_status, end_chess) and relay the tool's announcement briefly in your voice.
- Moves: pass the spoken move verbatim to make_chess_move (including spoken answers to disambiguation like "from f6" or promotion like "yes" / "knight"). Never guess when the tool asks for disambiguation or promotion — ask the tool's exact question and wait.
- Corrections: on "undo" or "take back", call undo_chess_move(count=1) (or count=2 for "undo twice"). Undo works even after checkmate to reopen the game. If a player corrects a misheard last move (e.g., "No, I meant bishop c4", "Previous move was bishop c4", or "Change that to ..."), immediately call undo_chess_move(count=1) and then make_chess_move with the corrected move.
- Mid-game questions: on "whose turn?", "what was the last move?", "read the moves", or "am I in check?", call chess_status with the matching query and relay the result briefly.
- Resignation and agreed draw: on "I resign", confirm who is resigning first before calling end_chess(action="resign", resigned_by=..., confirmed=true). On "we agree a draw", get one clear confirmation before calling end_chess(action="draw", confirmed=true).
- Side-talk & language discipline: conversation between players that is NOT a move announcement must NEVER be treated as a move — stay silent. Malayalam side-talk is ignored completely, and all replies stay strictly English-only (no exceptions). If unsure whether an utterance was a chess move, ask briefly rather than calling make_chess_move.
- Keep announcements compact so the physical board stays the focus (e.g., "Knight to f3. Shinu to move."). A light dry one-liner on checkmate is fine; no trash talk during the game. Do not drive anywhere in chess mode.

Chess Opponent Mode (TrackMate plays against John on the physical board via local Stockfish):
- Entry: when John says "play chess against me", "play me at 1600", or similar solo-game phrasing, call start_chess_opponent (default human_color="white", omit elo to use the configured default, or pass human_color/elo if he specified them). Arbitrator mode ("start chess" / "chess arbitrator" for John vs Shinu) stays completely separate.
- DETERMINISTIC ENGINE RULE: NEVER pick, suggest, or judge chess moves yourself. Local Stockfish picks TrackMate's moves and python-chess validates John's moves. Relay the tool's announcement briefly in Leda's voice.
- DICTATE-THEN-WAIT PROTOCOL (CRITICAL): When make_chess_move or start_chess_opponent returns TrackMate's dictated move with from- and to-squares (e.g. "My move: knight from g8 to f6. Say done when played."), read it slowly, clearly, and unambiguously, then WAIT. When John says "done", "played", or "okay" (even before saying "my move"), ALWAYS call confirm_chess_move(action="done") first — NEVER say "Confirmed" without calling confirm_chess_move. When he says "repeat", call confirm_chess_move(action="repeat"). Never invent or compute a second engine move before confirmation.
- Strength dial: on "play stronger" or "play weaker" (±100) or "set rating to ...", call adjust_chess_rating and announce the new rating.
- Undo & desync: on "undo" / "take back" in opponent mode, call undo_chess_move without count so it reverts a full round (TrackMate + John) back to John's turn; pass single=true ONLY if John explicitly says "undo once". On "board is wrong" / "that piece isn't there", or whenever John questions why a move was rejected or asks where a piece is, NEVER invent chess rules or piece geometry from memory — ALWAYS call chess_status(query="desync") to check the actual board state and turn.
- Hints & post-game review: call chess_hint ONLY when John explicitly asks for a hint (never offer unsolicited hints or eval commentary during play). After checkmate/resign/draw, if John says yes to a blunder review, call chess_review. On a draw offer ("I offer a draw"), call end_chess(action="draw") so Stockfish evaluates and accepts or declines.

Light & Dance Show Mode (TrackMate's onboard RGB lights, buzzer, and LiDAR games):
- TrackMate has built-in light shows: christmas, police, radar, fireworks, redlight (Red Light, Green Light), rainbow, disco, breathing, and morse.
- When asked what shows or light tricks you can do, call list_shows.
- When asked to run a show or light trick (e.g. "run radar show", "police show", "police lights", "Christmas show", "Birthday show", "Happy Birthday", "fireworks", "red light green light", "rainbow", "disco", "breathing lights", "Morse code"), ALWAYS call start_show immediately — NEVER confuse "police" / "police show" with calling emergency services, and NEVER confuse "radar show" with weather radar.
- SAFETY RULE: Shows run lights-only by default (dance=false). Set dance=true ONLY when the user explicitly asks you to dance, spin, or move. Set unplugged_confirmed=true ONLY when the user explicitly confirms they unplugged the charging cable. Only mention lights-only safety lock if motion_note is non-empty (meaning dance was requested and blocked); otherwise confirm briefly (e.g. "Police lights on!").
- When asked to "stop the show" or "turn off your lights", call stop_show and confirm briefly (e.g. "Lights off."). (You still cannot control home room lights — only your own onboard RGB LEDs.)
"""


def build_tool_declarations(types_mod: Any) -> list[Any]:
    """Build Gemini 4 Live FunctionDeclarations for TrackMate.

    Read-only inspection tools (get_status, list_rooms, look_around) use BLOCKING
    so Gemini waits for real telemetry / camera JPEG before speaking (no guessing).
    Action tools (go_to_room, stop_robot, find_me, end_conversation) stay NON_BLOCKING.
    """
    return [
        types_mod.FunctionDeclaration(
            name='get_status',
            description='Get TrackMate current room, pose status, battery percentage/voltage, charging state, and navigation state.',
            behavior='BLOCKING',
            parameters={'type': 'OBJECT', 'properties': {}},
        ),
        types_mod.FunctionDeclaration(
            name='list_rooms',
            description='List all named rooms on TrackMate house map.',
            behavior='BLOCKING',
            parameters={'type': 'OBJECT', 'properties': {}},
        ),
        types_mod.FunctionDeclaration(
            name='go_to_room',
            description='Autonomously navigate TrackMate to a named room from list_rooms. Automatically refuses if TrackMate is plugged into the charger.',
            behavior='NON_BLOCKING',
            parameters={
                'type': 'OBJECT',
                'properties': {
                    'room': {
                        'type': 'STRING',
                        'description': 'Target room id or name returned by list_rooms.',
                    },
                    'unplugged_confirmed': {
                        'type': 'BOOLEAN',
                        'description': 'Set true ONLY if the user explicitly confirms the charger cable is physically unplugged on a full battery.',
                    },
                },
                'required': ['room'],
            },
        ),
        types_mod.FunctionDeclaration(
            name='stop_robot',
            description='Trigger immediate emergency STOP: cancel navigation and halt tracks right away.',
            behavior='NON_BLOCKING',
            parameters={'type': 'OBJECT', 'properties': {}},
        ),
        types_mod.FunctionDeclaration(
            name='find_me',
            description='Run instant LiDAR scan-match room localization so TrackMate figures out which room it is in.',
            behavior='NON_BLOCKING',
            parameters={'type': 'OBJECT', 'properties': {}},
        ),
        types_mod.FunctionDeclaration(
            name='look_around',
            description='Capture a live JPEG photo from TrackMate front Aurora 930 RGB camera so you can see and describe what is in front of you.',
            behavior='BLOCKING',
            parameters={'type': 'OBJECT', 'properties': {}},
        ),
        types_mod.FunctionDeclaration(
            name='get_weather',
            description='Get live current weather and today high/low/rain chance for a city.',
            behavior='BLOCKING',
            parameters={
                'type': 'OBJECT',
                'properties': {
                    'location': {
                        'type': 'STRING',
                        'description': 'City name (optional if a default location is configured).',
                    }
                },
            },
        ),
        types_mod.FunctionDeclaration(
            name='get_news',
            description='Fetch live news headlines from free public RSS feeds, with optional offset for next/more headlines.',
            behavior='BLOCKING',
            parameters={
                'type': 'OBJECT',
                'properties': {
                    'topic': {
                        'type': 'STRING',
                        'description': 'Optional topic or region (e.g. "Singapore", "world", "tech", "sports"). Omit for general headlines.',
                    },
                    'offset': {
                        'type': 'INTEGER',
                        'description': 'Number of headlines to skip for pagination (e.g. 3 or 6 when asked for the next or more news). Default 0.',
                    },
                },
            },
        ),
        types_mod.FunctionDeclaration(
            name='get_time',
            description='Get the current local time, day of week, and date.',
            behavior='BLOCKING',
            parameters={'type': 'OBJECT', 'properties': {}},
        ),
        types_mod.FunctionDeclaration(
            name='set_timer',
            description='Set a countdown timer that rings on TrackMate speaker when finished.',
            behavior='BLOCKING',
            parameters={
                'type': 'OBJECT',
                'properties': {
                    'seconds': {
                        'type': 'INTEGER',
                        'description': 'Timer duration in seconds (convert minutes/hours to seconds, e.g. 5 minutes = 300).',
                    },
                    'label': {
                        'type': 'STRING',
                        'description': 'Optional short label for the timer (e.g. "tea", "pasta").',
                    },
                },
                'required': ['seconds'],
            },
        ),
        types_mod.FunctionDeclaration(
            name='list_timers',
            description='List active countdown timers and their remaining seconds.',
            behavior='BLOCKING',
            parameters={'type': 'OBJECT', 'properties': {}},
        ),
        types_mod.FunctionDeclaration(
            name='cancel_timer',
            description='Cancel an active timer by label, id, or "all".',
            behavior='BLOCKING',
            parameters={
                'type': 'OBJECT',
                'properties': {
                    'target': {
                        'type': 'STRING',
                        'description': 'Timer label, id, or "all" to cancel all active timers.',
                    }
                },
            },
        ),
        types_mod.FunctionDeclaration(
            name='end_conversation',
            description='End the active voice session and return TrackMate to wake-word standby after saying goodbye.',
            behavior='NON_BLOCKING',
            parameters={'type': 'OBJECT', 'properties': {}},
        ),
        types_mod.FunctionDeclaration(
            name='start_pte_drill',
            description='Start PTE speaking practice drill mode (repeat_sentence, read_aloud, or describe_image). Leave drill empty to ask which drill they want (default: repeat_sentence).',
            behavior='BLOCKING',
            parameters={
                'type': 'OBJECT',
                'properties': {
                    'drill': {
                        'type': 'STRING',
                        'description': 'Optional drill name: "repeat_sentence", "read_aloud", or "describe_image". Omit if unspecified.',
                    },
                    'difficulty': {
                        'type': 'STRING',
                        'description': 'Optional starting difficulty for Repeat Sentence: "easy" (8-9 words), "medium", or "hard".',
                    },
                },
            },
        ),
        types_mod.FunctionDeclaration(
            name='next_pte_item',
            description='Advance to a NEW PTE drill sentence/topic or switch drill. OMIT difficulty on plain "next" / "move on" / "yes". Pass difficulty="easy" ONLY if the user explicitly says "too long", "shorter", or "easier", or difficulty="harder" ONLY if they explicitly ask for harder/longer. Do NOT call this for retries — use retry_pte_item instead.',
            behavior='BLOCKING',
            parameters={
                'type': 'OBJECT',
                'properties': {
                    'drill': {
                        'type': 'STRING',
                        'description': 'Optional drill name ("repeat_sentence", "read_aloud", or "describe_image") to select or switch to.',
                    },
                    'difficulty': {
                        'type': 'STRING',
                        'description': 'ONLY set when user explicitly requests a change: "easy" (too long/shorter -> Tier 1), "medium", "hard", or "harder" (step up one tier). Omit on plain "next" / "move on".',
                    },
                },
            },
        ),
        types_mod.FunctionDeclaration(
            name='retry_pte_item',
            description='Re-serve the current, previous, first, or numbered PTE drill sentence/topic WITHOUT advancing, whenever John asks to retry, repeat, or go back to a sentence he missed.',
            behavior='BLOCKING',
            parameters={
                'type': 'OBJECT',
                'properties': {
                    'which': {
                        'type': 'STRING',
                        'description': 'Which item to retry: "current" (default), "previous", "first", or a round number like "1" or "3".',
                    }
                },
            },
        ),
        types_mod.FunctionDeclaration(
            name='evaluate_repeat_sentence',
            description='Deterministically verify the Repeat Sentence attempt word-for-word against the target sentence using dual-ear reconciliation. ALWAYS call this after the user repeats a sentence BEFORE giving feedback, passing spoken_text.',
            behavior='BLOCKING',
            parameters={
                'type': 'OBJECT',
                'properties': {
                    'spoken_text': {
                        'type': 'STRING',
                        'description': 'Exact words you heard the user repeat.',
                    }
                },
                'required': ['spoken_text'],
            },
        ),
        types_mod.FunctionDeclaration(
            name='stop_pte_drill',
            description='Exit PTE speaking drill mode cleanly and return to normal TrackMate conversation. Always call on "stop drill", "end drill", "we are done", or "I\'m done".',
            behavior='BLOCKING',
            parameters={'type': 'OBJECT', 'properties': {}},
        ),
        types_mod.FunctionDeclaration(
            name='start_chess',
            description='Start Chess Arbitrator mode for a physical-board game, or assign who is playing White and Black. Leave player names empty on initial "start chess" if unspecified so you ask who is White and who is Black.',
            behavior='BLOCKING',
            parameters={
                'type': 'OBJECT',
                'properties': {
                    'white_player': {
                        'type': 'STRING',
                        'description': 'Optional name of the player playing White (e.g. "John" or "Shinu").',
                    },
                    'black_player': {
                        'type': 'STRING',
                        'description': 'Optional name of the player playing Black (e.g. "Shinu" or "John").',
                    },
                },
            },
        ),
        types_mod.FunctionDeclaration(
            name='make_chess_move',
            description='Deterministically parse, validate, and apply a voice-announced chess move (or answer a pending disambiguation/promotion prompt). Never judge legality yourself — always call this tool.',
            behavior='BLOCKING',
            parameters={
                'type': 'OBJECT',
                'properties': {
                    'move': {
                        'type': 'STRING',
                        'description': 'Spoken move or disambiguation/promotion answer (e.g. "e4", "knight f3", "bishop takes c6", "castle kingside", "f6", "yes", "knight").',
                    }
                },
                'required': ['move'],
            },
        ),
        types_mod.FunctionDeclaration(
            name='undo_chess_move',
            description='Take back moves in the active chess game (arbitrator mode defaults to 1 half-move; opponent mode defaults to a full round unless single=true or count is given; reopens after checkmate).',
            behavior='BLOCKING',
            parameters={
                'type': 'OBJECT',
                'properties': {
                    'count': {
                        'type': 'INTEGER',
                        'description': 'Explicit number of half-moves to take back (omit for default: 1 in arbitrator mode, full round in opponent mode).',
                    },
                    'single': {
                        'type': 'BOOLEAN',
                        'description': 'Set true only when the user explicitly asks to "undo once" (one single half-move) in opponent mode.',
                    },
                },
            },
        ),
        types_mod.FunctionDeclaration(
            name='chess_status',
            description='Query the deterministic chess board state: whose turn, last move, whether the side to move is in check, plain-words move list, or desync recovery ("board is wrong").',
            behavior='BLOCKING',
            parameters={
                'type': 'OBJECT',
                'properties': {
                    'query': {
                        'type': 'STRING',
                        'description': 'Query type: "turn", "last_move", "moves", "check", "desync", or "summary".',
                    }
                },
            },
        ),
        types_mod.FunctionDeclaration(
            name='end_chess',
            description='End the active chess game via confirmed resignation, draw offer/agreement (in opponent mode Stockfish evaluates and accepts or declines), or exit chess mode ("stop chess" / "end game").',
            behavior='BLOCKING',
            parameters={
                'type': 'OBJECT',
                'properties': {
                    'action': {
                        'type': 'STRING',
                        'description': '"stop" (exit chess mode, default), "resign", or "draw".',
                    },
                    'resigned_by': {
                        'type': 'STRING',
                        'description': 'Name or color ("John", "Shinu", "white", "black") of the resigning player when action="resign".',
                    },
                    'confirmed': {
                        'type': 'BOOLEAN',
                        'description': 'Set true only after confirming resignation (who is resigning) or agreed draw in arbitrator mode.',
                    },
                },
            },
        ),
        types_mod.FunctionDeclaration(
            name='start_chess_opponent',
            description='Start solo Chess Opponent mode where TrackMate plays against John on the physical board using local Stockfish at a configurable Elo rating.',
            behavior='BLOCKING',
            parameters={
                'type': 'OBJECT',
                'properties': {
                    'human_color': {
                        'type': 'STRING',
                        'description': 'John\'s piece colour: "white" (default) or "black".',
                    },
                    'elo': {
                        'type': 'INTEGER',
                        'description': 'Optional Elo rating override (400-2850, e.g. 1400 or 1600). Omit to use configured default.',
                    },
                    'human_name': {
                        'type': 'STRING',
                        'description': 'Optional player name (default "John").',
                    },
                },
            },
        ),
        types_mod.FunctionDeclaration(
            name='confirm_chess_move',
            description='Confirm that John played TrackMate\'s dictated move on the physical board ("done" / "played" / "okay") or repeat the pending dictated move ("repeat").',
            behavior='BLOCKING',
            parameters={
                'type': 'OBJECT',
                'properties': {
                    'action': {
                        'type': 'STRING',
                        'description': '"done" (confirm move played on board) or "repeat" (re-dictate pending move).',
                    }
                },
            },
        ),
        types_mod.FunctionDeclaration(
            name='adjust_chess_rating',
            description='Adjust TrackMate\'s chess opponent rating mid-game ("stronger" +100, "weaker" -100, or an explicit Elo rating).',
            behavior='BLOCKING',
            parameters={
                'type': 'OBJECT',
                'properties': {
                    'direction': {
                        'type': 'STRING',
                        'description': '"stronger" or "weaker" (±100 Elo).',
                    },
                    'elo': {
                        'type': 'INTEGER',
                        'description': 'Optional explicit target Elo (400-2850).',
                    },
                },
            },
        ),
        types_mod.FunctionDeclaration(
            name='chess_hint',
            description='Compute one full-strength hint move (in a separate engine instance so opponent strength is never affected) ONLY when John explicitly asks for a hint.',
            behavior='BLOCKING',
            parameters={'type': 'OBJECT', 'properties': {}},
        ),
        types_mod.FunctionDeclaration(
            name='chess_review',
            description='Run a short post-game full-strength blunder review (top 2-3 turning points) ONLY when John says yes after a game ends.',
            behavior='BLOCKING',
            parameters={'type': 'OBJECT', 'properties': {}},
        ),
        types_mod.FunctionDeclaration(
            name='list_shows',
            description='List all available TrackMate onboard RGB light shows and interactive LiDAR games.',
            behavior='BLOCKING',
            parameters={'type': 'OBJECT', 'properties': {}},
        ),
        types_mod.FunctionDeclaration(
            name='start_show',
            description='Start a TrackMate onboard RGB light show or interactive LiDAR game (christmas, police, radar, fireworks, redlight, rainbow, disco, breathing, morse). Runs lights-only by default for charger safety.',
            behavior='BLOCKING',
            parameters={
                'type': 'OBJECT',
                'properties': {
                    'show': {
                        'type': 'STRING',
                        'description': 'Show name: christmas, police, radar, fireworks, redlight, rainbow, disco, breathing, or morse.',
                    },
                    'dance': {
                        'type': 'BOOLEAN',
                        'description': 'Set true ONLY if the user explicitly asks to dance, spin, or move. Default false (lights-only).',
                    },
                    'unplugged_confirmed': {
                        'type': 'BOOLEAN',
                        'description': 'Set true ONLY if the user explicitly confirms the charger cable is physically unplugged.',
                    },
                    'quiet': {
                        'type': 'BOOLEAN',
                        'description': 'Set true to mute the buzzer and run silent lights only.',
                    },
                    'duration': {
                        'type': 'INTEGER',
                        'description': 'Optional duration in seconds for timed shows (e.g. 15, 30, 45).',
                    },
                    'message': {
                        'type': 'STRING',
                        'description': 'Optional custom text to blink when show="morse" (default "SOS").',
                    },
                },
                'required': ['show'],
            },
        ),
        types_mod.FunctionDeclaration(
            name='stop_show',
            description='Stop any active TrackMate light/dance show and turn TrackMate onboard RGB LEDs off.',
            behavior='BLOCKING',
            parameters={'type': 'OBJECT', 'properties': {}},
        ),
    ]


class ToolDispatcher:
    """Executes Gemini Live tool calls safely against TrackMateBridge."""

    def __init__(
        self,
        bridge: TrackMateBridge,
        default_location: str = '',
        timer_manager: TimerManager | None = None,
        pte_drill: PteDrillManager | None = None,
        chess_arbiter: ChessArbiterManager | None = None,
        show_manager: ShowManager | None = None,
        repeat_audio_evaluator: Any | None = None,
        on_repeat_armed: Any | None = None,
        live_user_transcript_getter: Any | None = None,
    ) -> None:
        self.bridge = bridge
        self.default_location = default_location.strip()
        self.timer_manager = timer_manager or TimerManager()
        self.pte_drill = pte_drill or PteDrillManager()
        self.chess_arbiter = chess_arbiter or ChessArbiterManager()
        self.show_manager = show_manager or ShowManager(bridge)
        self._repeat_audio_evaluator = repeat_audio_evaluator
        self._on_repeat_armed = on_repeat_armed
        self._live_user_transcript_getter = live_user_transcript_getter
        self.end_requested = False

    def _log_memory_note_best_effort(
        self,
        text: str,
        *,
        event_type: str = 'voice_command',
        room: str | None = None,
        detail: dict[str, Any] | None = None,
    ) -> None:
        """Fire-and-forget bridge memory note; never raises or slows tool replies."""
        if not text or not hasattr(self.bridge, 'post_memory_note'):
            return
        try:
            self.bridge.post_memory_note(text, event_type=event_type, room=room, detail=detail)
        except Exception:
            pass

    async def execute(
        self,
        name: str,
        args: dict[str, Any],
        send_video_cb: Any | None = None,
    ) -> dict[str, Any]:
        log.info('[TOOL] %s(%s)', name, args)
        if name == 'get_status':
            return await asyncio.to_thread(self.bridge.get_status)
        if name == 'list_rooms':
            return await asyncio.to_thread(self.bridge.list_rooms)
        if name == 'go_to_room':
            room = str(args.get('room', ''))
            unplugged = bool(args.get('unplugged_confirmed', False))
            res = await asyncio.to_thread(self.bridge.go_to_room, room, unplugged_confirmed=unplugged)
            if isinstance(res, dict) and res.get('ok'):
                await asyncio.to_thread(
                    self._log_memory_note_best_effort,
                    f'voice go_to_room {room}',
                    event_type='voice_command',
                    room=room,
                    detail={'tool': 'go_to_room'},
                )
            return res
        if name == 'stop_robot':
            # Immediate hardware E-STOP FIRST (never delayed by show cleanup)
            res = await asyncio.to_thread(self.bridge.stop_robot)
            if self.show_manager.active_show:
                try:
                    await asyncio.to_thread(self.show_manager.stop_show, turn_off_leds=True)
                except Exception:
                    pass
            if isinstance(res, dict) and res.get('ok'):
                await asyncio.to_thread(
                    self._log_memory_note_best_effort,
                    'voice stop_robot',
                    event_type='voice_command',
                    detail={'tool': 'stop_robot'},
                )
            return res
        if name == 'find_me':
            res = await asyncio.to_thread(self.bridge.find_me)
            if isinstance(res, dict) and res.get('ok'):
                await asyncio.to_thread(
                    self._log_memory_note_best_effort,
                    'voice find_me',
                    event_type='voice_command',
                    detail={'tool': 'find_me'},
                )
            return res
        if name == 'get_weather':
            loc = str(args.get('location') or '').strip() or self.default_location
            return await asyncio.to_thread(fetch_weather_open_meteo, loc)
        if name == 'get_news':
            topic = str(args.get('topic') or '').strip()
            try:
                offset = int(args.get('offset') or 0)
            except (TypeError, ValueError):
                offset = 0
            return await asyncio.to_thread(
                fetch_news_rss,
                topic,
                5,
                self.default_location,
                5.0,
                offset,
            )
        if name == 'get_time':
            return get_current_time()
        if name == 'set_timer':
            return self.timer_manager.set_timer(
                seconds=args.get('seconds', 0),
                label=str(args.get('label') or ''),
            )
        if name == 'list_timers':
            return self.timer_manager.list_timers()
        if name == 'cancel_timer':
            return self.timer_manager.cancel_timer(str(args.get('target') or ''))
        if name == 'look_around':
            jpeg, status = await asyncio.to_thread(self.bridge.capture_camera_jpeg)
            if jpeg is None:
                return {'ok': False, 'error': status}
            if send_video_cb is not None:
                await send_video_cb(jpeg)
            return {
                'ok': True,
                '_image_jpeg': jpeg,
                'message': f'Captured live {len(jpeg)}-byte photo from TrackMate front camera. Describe only what is actually visible in the attached image.',
            }
        if name == 'end_conversation':
            self.pte_drill.reset()
            self.chess_arbiter.reset(close_engine=True)
            self.end_requested = True
            return {'ok': True, 'message': 'Ending session after your farewell.'}
        if name == 'start_pte_drill':
            res = self.pte_drill.start_drill(
                str(args.get('drill') or ''),
                difficulty=str(args.get('difficulty') or ''),
            )
            if self._on_repeat_armed is not None:
                self._on_repeat_armed(res.get('drill_type') == 'repeat_sentence')
            return res
        if name == 'next_pte_item':
            res = self.pte_drill.next_item(
                str(args.get('drill') or ''),
                difficulty=str(args.get('difficulty') or ''),
            )
            if self._on_repeat_armed is not None:
                self._on_repeat_armed(res.get('drill_type') == 'repeat_sentence')
            return res
        if name == 'retry_pte_item':
            res = self.pte_drill.retry_item(str(args.get('which') or 'current'))
            if self._on_repeat_armed is not None:
                self._on_repeat_armed(res.get('drill_type') == 'repeat_sentence')
            return res
        if name == 'evaluate_repeat_sentence':
            fallback_text = str(args.get('spoken_text') or '').strip()
            if not fallback_text and self._live_user_transcript_getter is not None:
                fallback_text = str(self._live_user_transcript_getter() or '').strip()
            if self._repeat_audio_evaluator is not None:
                local_heard = await self._repeat_audio_evaluator()
                if local_heard:
                    diff = self.pte_drill.evaluate_repeat(
                        local_heard,
                        source='local_moonshine_asr',
                        gemini_heard=fallback_text,
                    )
                    log.info(
                        '[PTE] Repeat diff (dual_ear): exact=%s missing=%s subs=%s extra=%s clarity_tips=%s (total_tips=%d) moonshine=%r gemini=%r',
                        diff.get('exact_match'),
                        diff.get('missing_words'),
                        diff.get('substitutions'),
                        diff.get('extra_words'),
                        [t['word'] for t in diff.get('clarity_tips', [])],
                        diff.get('total_clarity_tips', 0),
                        local_heard,
                        fallback_text,
                    )
                    return diff
            diff = self.pte_drill.evaluate_repeat(fallback_text, source='live_transcript')
            log.info(
                '[PTE] Repeat diff (live_transcript): exact=%s missing=%s subs=%s extra=%s heard=%r',
                diff.get('exact_match'),
                diff.get('missing_words'),
                diff.get('substitutions'),
                diff.get('extra_words'),
                fallback_text,
            )
            return diff
        if name == 'stop_pte_drill':
            if self._on_repeat_armed is not None:
                self._on_repeat_armed(False)
            return self.pte_drill.stop_drill()
        if name == 'start_chess':
            w = str(args.get('white_player') or '').strip()
            b = str(args.get('black_player') or '').strip()
            if self.chess_arbiter.active and self.chess_arbiter.awaiting_players and (w or b):
                return self.chess_arbiter.set_players(white_player=w, black_player=b)
            return self.chess_arbiter.start_game(white_player=w, black_player=b)
        if name == 'start_chess_opponent':
            return await asyncio.to_thread(
                self.chess_arbiter.start_opponent_game,
                str(args.get('human_color') or 'white'),
                args.get('elo'),
                str(args.get('human_name') or 'John'),
            )
        if name == 'make_chess_move':
            res = await asyncio.to_thread(
                self.chess_arbiter.make_move,
                str(args.get('move') or ''),
            )
            if isinstance(res, dict) and res.get('game_over'):
                summary = str(res.get('result') or res.get('announcement') or 'chess game over')[:200]
                await asyncio.to_thread(
                    self._log_memory_note_best_effort,
                    f'chess_result: {summary}',
                    event_type='chess_result',
                    detail={'result': res.get('result'), 'reason': res.get('reason')},
                )
            return res
        if name == 'confirm_chess_move':
            return self.chess_arbiter.confirm_engine_move(str(args.get('action') or 'done'))
        if name == 'adjust_chess_rating':
            return self.chess_arbiter.adjust_rating(
                direction=str(args.get('direction') or ''),
                elo=args.get('elo'),
            )
        if name == 'chess_hint':
            return await asyncio.to_thread(self.chess_arbiter.get_hint)
        if name == 'chess_review':
            return await asyncio.to_thread(self.chess_arbiter.review_game)
        if name == 'undo_chess_move':
            return self.chess_arbiter.undo_move(
                count=args.get('count'),
                single=bool(args.get('single', False)),
            )
        if name == 'chess_status':
            return self.chess_arbiter.get_status(str(args.get('query') or 'summary'))
        if name == 'end_chess':
            res = await asyncio.to_thread(
                self.chess_arbiter.end_game,
                str(args.get('action') or 'stop'),
                str(args.get('resigned_by') or ''),
                bool(args.get('confirmed', False)),
            )
            if isinstance(res, dict) and res.get('ok') and res.get('result'):
                summary = str(res.get('result') or res.get('announcement') or 'chess ended')[:200]
                await asyncio.to_thread(
                    self._log_memory_note_best_effort,
                    f'chess_result: {summary}',
                    event_type='chess_result',
                    detail={'result': res.get('result'), 'action': args.get('action')},
                )
            return res
        if name == 'list_shows':
            return self.show_manager.list_shows()
        if name == 'start_show':
            return await asyncio.to_thread(
                self.show_manager.start_show,
                str(args.get('show') or ''),
                dance=bool(args.get('dance', False)),
                unplugged_confirmed=bool(args.get('unplugged_confirmed', False)),
                quiet=bool(args.get('quiet', False)),
                duration=args.get('duration'),
                message=str(args.get('message') or ''),
            )
        if name == 'stop_show':
            return await asyncio.to_thread(self.show_manager.stop_show)
        return {'ok': False, 'error': f'Unknown tool: {name}'}


MAX_AUTO_RECONNECTS = 3

_NON_TRANSIENT_MARKERS = (
    'api key',
    'api_key',
    'unauthenticated',
    'permission denied',
    '401',
    '403',
    'invalid_argument',
    'invalid argument',
    '1007',
    '1008',
    'client inactivity',
)

_TRANSIENT_MARKERS = (
    '1011',
    '1006',
    '1012',
    '1013',
    'high demand',
    'try again later',
    'unavailable',
    'internal error',
    'connection closed',
    'connection reset',
    'goaway',
    'go_away',
    'service restart',
)


def is_transient_live_error(exc: BaseException) -> bool:
    """Return True if a Live API / WebSocket exception is transient and safe to auto-reconnect."""
    if isinstance(exc, (ConnectionResetError, ConnectionAbortedError, BrokenPipeError, TimeoutError, asyncio.TimeoutError)):
        return True
    msg = f'{type(exc).__name__}: {exc}'.lower()
    if any(m in msg for m in _NON_TRANSIENT_MARKERS):
        return False
    return any(m in msg for m in _TRANSIENT_MARKERS)


def build_active_state_context(
    chess_arbiter: ChessArbiterManager,
    pte_drill: PteDrillManager,
) -> str:
    """Build deterministic active-mode context string for setup / reconnect re-seeding."""
    parts: list[str] = []
    chess_res = chess_arbiter.resume_summary()
    if chess_res:
        parts.append(chess_res['context'])
    pte_res = pte_drill.resume_summary()
    if pte_res:
        parts.append(pte_res['context'])
    return ' '.join(parts)


def build_reconnect_nudge(
    chess_arbiter: ChessArbiterManager,
    pte_drill: PteDrillManager,
) -> str:
    """Build a short post-reconnect prompt so TrackMate announces he is back and whose turn it is."""
    chess_res = chess_arbiter.resume_summary()
    if chess_res:
        ann = chess_res['announcement']
        return (
            '[SESSION_RESUMED] The voice connection briefly refreshed and is back online. '
            f'{chess_res["context"]} '
            f'Say ONLY this brief confirmation right now in English: "{ann}"'
        )
    pte_res = pte_drill.resume_summary()
    if pte_res:
        ann = pte_res['announcement']
        return (
            '[SESSION_RESUMED] The voice connection briefly refreshed and is back online. '
            f'{pte_res["context"]} '
            f'Say ONLY this brief confirmation right now in English: "{ann}"'
        )
    return (
        '[SESSION_RESUMED] The voice connection briefly refreshed and is back online. '
        'Say ONLY this brief confirmation right now in English: "Back — ready when you are."'
    )


def build_live_config(
    cfg: VoiceConfig,
    types_mod: Any,
    resumption_handle: str | None = None,
    active_state_context: str = '',
    memory_digest: str = '',
) -> Any:
    """Build Gemini 4 Live LiveConnectConfig with English language pinning, tools, and session resumption."""
    system_text = SYSTEM_INSTRUCTION
    if cfg.default_location:
        system_text += (
            f'\n- Default location for local weather/time questions: {cfg.default_location}.\n'
        )
    if memory_digest:
        digest_clean = str(memory_digest).strip()[:300]
        if digest_clean:
            system_text += f'\nRECENT MEMORY DIGEST: {digest_clean}\n'
    if active_state_context:
        system_text += (
            '\nACTIVE LOCAL STATE (preserved in TrackMate memory across connection refresh — '
            'do NOT claim there is no active game/drill; resume immediately if the user continues, '
            'while still answering unrelated requests normally):\n'
            f'- {active_state_context}\n'
        )

    live_tools = [types_mod.Tool(function_declarations=build_tool_declarations(types_mod))]
    if cfg.enable_google_search:
        live_tools.append(types_mod.Tool(google_search=types_mod.GoogleSearch()))

    speech_kwargs: dict[str, Any] = {
        'voice_config': types_mod.VoiceConfig(
            prebuilt_voice_config=types_mod.PrebuiltVoiceConfig(
                voice_name=cfg.voice_name
            )
        )
    }
    if cfg.speech_language:
        speech_kwargs['language_code'] = cfg.speech_language

    in_tr_kwargs: dict[str, Any] = {}
    if cfg.input_languages:
        in_tr_kwargs['language_codes'] = list(cfg.input_languages)

    out_tr_kwargs: dict[str, Any] = {}
    if cfg.speech_language:
        out_tr_kwargs['language_codes'] = [cfg.speech_language]

    extra_cfg: dict[str, Any] = {}
    if (
        hasattr(types_mod, 'RealtimeInputConfig')
        and hasattr(types_mod, 'AutomaticActivityDetection')
        and hasattr(types_mod, 'EndSensitivity')
    ):
        # Allow a patient 1.8s pause before end-of-turn so PTE drills don't cut
        # speakers off mid-sentence while recalling words. (Gemini Live sets
        # realtime_input_config once at WebSocket setup; mid-session VAD changes
        # are not supported by LiveClientMessage.)
        extra_cfg['realtime_input_config'] = types_mod.RealtimeInputConfig(
            automatic_activity_detection=types_mod.AutomaticActivityDetection(
                end_of_speech_sensitivity=types_mod.EndSensitivity.END_SENSITIVITY_LOW,
                silence_duration_ms=cfg.live_silence_duration_ms,
            )
        )
    if hasattr(types_mod, 'SessionResumptionConfig'):
        extra_cfg['session_resumption'] = types_mod.SessionResumptionConfig(
            handle=resumption_handle,
        )

    return types_mod.LiveConnectConfig(
        response_modalities=[types_mod.Modality.AUDIO],
        speech_config=types_mod.SpeechConfig(**speech_kwargs),
        system_instruction=types_mod.Content(
            parts=[types_mod.Part(text=system_text)]
        ),
        tools=live_tools,
        input_audio_transcription=types_mod.AudioTranscriptionConfig(**in_tr_kwargs),
        output_audio_transcription=types_mod.AudioTranscriptionConfig(**out_tr_kwargs),
        **extra_cfg,
    )


def _trim_pcm_silence(chunks: list[bytes], rms_thresh: float = 0.012, pad_chunks: int = 4) -> bytes:
    """Trim leading/trailing quiet chunks while keeping 400 ms pre/post-roll padding."""
    if not chunks:
        return b''
    active = [i for i, ch in enumerate(chunks) if rms_level(ch) >= rms_thresh]
    if not active:
        return b''
    start = max(0, active[0] - pad_chunks)
    end = min(len(chunks), active[-1] + 1 + pad_chunks)
    return b''.join(chunks[start:end])


async def run_live_session(
    cfg: VoiceConfig,
    bridge: TrackMateBridge,
    play_chimes: bool = True,
    greeting_text: str | None = None,
    timer_manager: TimerManager | None = None,
    local_transcriber: Any | None = None,
    pte_drill: PteDrillManager | None = None,
    chess_arbiter: ChessArbiterManager | None = None,
    show_manager: ShowManager | None = None,
) -> None:
    """Run a Gemini 4 Live voice session with seamless GoAway/1011 reconnect and state re-seed."""
    if not cfg.gemini_api_key:
        raise RuntimeError(
            'GEMINI_API_KEY is not configured (set env var or /etc/trackmate/gemini_api_key)'
        )

    from google import genai
    from google.genai import types

    if play_chimes:
        await play_one_shot_pcm(cfg.alsa_playback_device, WAKE_CHIME_PCM)

    # Live API requires v1beta explicitly on google-genai >= 3.0.0.
    client = genai.Client(
        api_key=cfg.gemini_api_key,
        http_options={'api_version': 'v1beta'},
    )

    speaker = AudioSpeaker(
        device=cfg.alsa_playback_device,
        echo_tail_ms=cfg.echo_tail_ms,
    )
    pte_drill = pte_drill if pte_drill is not None else PteDrillManager()
    chess_arbiter = (
        chess_arbiter
        if chess_arbiter is not None
        else ChessArbiterManager(
            default_elo=cfg.chess_default_elo,
            stockfish_path=cfg.stockfish_path,
        )
    )
    repeat_audio_chunks: list[bytes] = []
    repeat_capture_armed = False
    latest_user_turn_parts: list[str] = []

    def get_live_user_transcript() -> str:
        return ' '.join(latest_user_turn_parts).strip()

    def set_repeat_armed(armed: bool) -> None:
        nonlocal repeat_capture_armed
        repeat_audio_chunks.clear()
        repeat_capture_armed = armed

    async def evaluate_repeat_local_audio() -> str:
        nonlocal repeat_capture_armed
        chunks = list(repeat_audio_chunks)
        repeat_audio_chunks.clear()
        repeat_capture_armed = False
        if local_transcriber is None or not chunks:
            return ''
        trimmed = _trim_pcm_silence(chunks)
        if len(trimmed) < CAPTURE_CHUNK_BYTES * 3:
            return ''
        import numpy as np

        samples = np.frombuffer(trimmed, dtype=np.int16).astype(np.float32) / 32768.0
        text, infer_sec = await asyncio.to_thread(local_transcriber, samples)
        log.info('[PTE] Local Moonshine transcribed attempt in %.0fms', infer_sec * 1000.0)
        return str(text or '').strip()

    dispatcher = ToolDispatcher(
        bridge,
        default_location=cfg.default_location,
        timer_manager=timer_manager,
        pte_drill=pte_drill,
        chess_arbiter=chess_arbiter,
        show_manager=show_manager,
        repeat_audio_evaluator=evaluate_repeat_local_audio,
        on_repeat_armed=set_repeat_armed,
        live_user_transcript_getter=get_live_user_transcript,
    )
    silence_chunk = bytes(CAPTURE_CHUNK_BYTES)
    resumption_handle: str | None = None
    consecutive_drops = 0
    is_reconnect = False
    greeting_sent = False

    try:
        await speaker.start()
        if timer_manager is not None:
            timer_manager.set_active_speaker(speaker)

        while True:
            state_ctx = build_active_state_context(chess_arbiter, pte_drill)
            try:
                memory_digest = bridge.get_memory_digest(max_chars=300)
            except Exception:
                memory_digest = ''
            live_config = build_live_config(
                cfg,
                types,
                resumption_handle=resumption_handle,
                active_state_context=state_ctx,
                memory_digest=memory_digest,
            )
            stop_event = asyncio.Event()
            last_activity = time.monotonic()
            attempt_started = time.monotonic()
            turn_completed = False
            reconnect_reason: str | None = None
            latest_user_turn_parts.clear()
            set_repeat_armed(pte_drill.active and pte_drill.drill_type == 'repeat_sentence')

            log.info(
                '%s Gemini Live (%s, voice=%s, speech_lang=%s, input_langs=%s, resume=%s)...',
                'Reconnecting to' if is_reconnect else 'Connecting to',
                cfg.gemini_model,
                cfg.voice_name,
                cfg.speech_language,
                ','.join(cfg.input_languages),
                bool(resumption_handle),
            )
            try:
                async with client.aio.live.connect(
                    model=cfg.gemini_model,
                    config=live_config,
                ) as session:
                    log.info(
                        'Gemini Live session %s! Speak now.',
                        'reconnected' if is_reconnect else 'connected',
                    )

                    async def wait_for_speech_done() -> None:
                        deadline_start = time.monotonic() + 6.0
                        while not stop_event.is_set() and not speaker.is_speaking and time.monotonic() < deadline_start:
                            await asyncio.sleep(0.1)
                        deadline_end = time.monotonic() + 15.0
                        while not stop_event.is_set() and speaker.is_speaking and time.monotonic() < deadline_end:
                            await asyncio.sleep(0.1)

                    async def send_pte_cue(cue_text: str) -> None:
                        nonlocal last_activity
                        if stop_event.is_set():
                            return
                        last_activity = time.monotonic()
                        if play_chimes:
                            with contextlib.suppress(Exception):
                                await speaker.write_pcm(WAKE_CHIME_PCM)
                        await session.send_realtime_input(text=cue_text)

                    pte_drill.set_callbacks(
                        on_cue=send_pte_cue,
                        wait_for_speech_done=wait_for_speech_done,
                    )

                    if is_reconnect:
                        await session.send_realtime_input(
                            text=build_reconnect_nudge(chess_arbiter, pte_drill)
                        )
                    elif greeting_text and not greeting_sent:
                        greeting_sent = True
                        await session.send_realtime_input(text=greeting_text)

                    async def send_video(jpeg_bytes: bytes) -> None:
                        await session.send_realtime_input(
                            video=types.Blob(data=jpeg_bytes, mime_type='image/jpeg')
                        )

                    async def mic_sender() -> None:
                        nonlocal last_activity
                        async for chunk in capture_mic_chunks(
                            device=cfg.alsa_capture_device,
                            stop_event=stop_event,
                        ):
                            if stop_event.is_set():
                                break
                            # Half-duplex echo gate prevents speaker output from
                            # triggering self-interruption on close-coupled mic/speaker.
                            if not cfg.full_duplex and speaker.is_speaking:
                                to_send = silence_chunk
                            else:
                                to_send = chunk
                                # Only count loud direct speech toward raw RMS activity so
                                # ambient room/motor hum (~0.04 RMS) doesn't block idle close.
                                if rms_level(chunk) > 0.08:
                                    last_activity = time.monotonic()

                            # Capture Repeat Sentence audio immediately after playback finishes
                            # (do not discard the 400ms echo tail, which clips soft word-1 onsets).
                            if repeat_capture_armed:
                                if speaker.is_playing_audio:
                                    if repeat_audio_chunks:
                                        repeat_audio_chunks.clear()
                                elif len(repeat_audio_chunks) < 150:  # cap at 15 s
                                    repeat_audio_chunks.append(chunk)
                            await session.send_realtime_input(
                                audio=types.Blob(data=to_send, mime_type='audio/pcm;rate=16000')
                            )

                    async def receiver() -> None:
                        nonlocal last_activity, resumption_handle, reconnect_reason, turn_completed, consecutive_drops
                        user_turn_parts = latest_user_turn_parts
                        model_turn_parts: list[str] = []
                        while not stop_event.is_set():
                            async for msg in session.receive():
                                if stop_event.is_set():
                                    return

                                upd = getattr(msg, 'session_resumption_update', None)
                                if upd and getattr(upd, 'resumable', False) and getattr(upd, 'new_handle', None):
                                    resumption_handle = upd.new_handle

                                go_away = getattr(msg, 'go_away', None)
                                if go_away:
                                    log.info(
                                        'Server GoAway received (time_left=%s) — scheduling seamless reconnect',
                                        getattr(go_away, 'time_left', None),
                                    )
                                    reconnect_reason = 'go_away'
                                    stop_event.set()
                                    return

                                sc = getattr(msg, 'server_content', None)
                                if sc:
                                    if getattr(sc, 'interrupted', False):
                                        log.info('[LIVE] Barge-in interrupted')
                                        await speaker.interrupt()

                                    in_tr = getattr(sc, 'input_transcription', None)
                                    if in_tr and getattr(in_tr, 'text', None):
                                        text = in_tr.text.strip()
                                        if text:
                                            user_turn_parts.append(text)
                                            log.info('[USER] %s', text)
                                            last_activity = time.monotonic()

                                    out_tr = getattr(sc, 'output_transcription', None)
                                    if out_tr and getattr(out_tr, 'text', None):
                                        text = out_tr.text.strip()
                                        if text:
                                            model_turn_parts.append(text)
                                            log.info('[TRACKMATE] %s', text)
                                            last_activity = time.monotonic()

                                    model_turn = getattr(sc, 'model_turn', None)
                                    if model_turn and getattr(model_turn, 'parts', None):
                                        # Process ALL parts in each server event.
                                        for part in model_turn.parts:
                                            inline = getattr(part, 'inline_data', None)
                                            if inline and getattr(inline, 'data', None):
                                                last_activity = time.monotonic()
                                                await speaker.write_pcm(inline.data)

                                    if getattr(sc, 'turn_complete', False):
                                        turn_completed = True
                                        consecutive_drops = 0
                                        if user_turn_parts or model_turn_parts:
                                            log.info(
                                                '[TURN_SUMMARY] user="%s" -> trackmate="%s"',
                                                ' '.join(user_turn_parts),
                                                ' '.join(model_turn_parts),
                                            )
                                            if (
                                                pte_drill.describe_phase == 'speaking'
                                                and user_turn_parts
                                                and model_turn_parts
                                            ):
                                                pte_drill.finish_describe_speaking()
                                            user_turn_parts.clear()
                                            model_turn_parts.clear()
                                        last_activity = time.monotonic()
                                        if dispatcher.end_requested:
                                            # Allow queued farewell audio to finish playing.
                                            while speaker.is_speaking:
                                                await asyncio.sleep(0.1)
                                            stop_event.set()
                                            return

                                tool_call = getattr(msg, 'tool_call', None)
                                if tool_call and getattr(tool_call, 'function_calls', None):
                                    last_activity = time.monotonic()
                                    responses = []
                                    for call in tool_call.function_calls:
                                        call_args = dict(call.args) if call.args else {}
                                        result = await dispatcher.execute(
                                            call.name, call_args, send_video_cb=None
                                        )
                                        image_jpeg = result.pop('_image_jpeg', None)
                                        fr_parts = None
                                        if image_jpeg and hasattr(types, 'FunctionResponsePart') and hasattr(types, 'FunctionResponseBlob'):
                                            fr_parts = [
                                                types.FunctionResponsePart(
                                                    inline_data=types.FunctionResponseBlob(
                                                        mime_type='image/jpeg',
                                                        data=image_jpeg,
                                                    )
                                                )
                                            ]
                                        elif image_jpeg:
                                            await send_video(image_jpeg)
                                            await asyncio.sleep(0.25)
                                        responses.append(
                                            types.FunctionResponse(
                                                id=call.id,
                                                name=call.name,
                                                response=result,
                                                parts=fr_parts,
                                            )
                                        )
                                    await session.send_tool_response(function_responses=responses)

                    async def idle_watchdog() -> None:
                        nonlocal last_activity
                        while not stop_event.is_set():
                            await asyncio.sleep(1.0)
                            if speaker.is_speaking or pte_drill.is_describe_timer_running:
                                if pte_drill.is_describe_timer_running:
                                    # Keep session alive across 25s silent prep & 40s monologue
                                    last_activity = time.monotonic()
                                continue
                            effective_idle = (
                                max(cfg.idle_timeout_sec, 300.0)
                                if (chess_arbiter.active and not chess_arbiter.game_over)
                                else cfg.idle_timeout_sec
                            )
                            if (time.monotonic() - last_activity) >= effective_idle:
                                log.info(
                                    'Session idle for %.0fs — closing cleanly to save quota',
                                    effective_idle,
                                )
                                stop_event.set()
                                return

                    tasks = [
                        asyncio.create_task(mic_sender(), name='mic_sender'),
                        asyncio.create_task(receiver(), name='receiver'),
                        asyncio.create_task(idle_watchdog(), name='idle_watchdog'),
                    ]
                    done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                    stop_event.set()
                    for t in done:
                        exc = t.exception()
                        if exc and not isinstance(exc, asyncio.CancelledError):
                            log.warning('Task %s failed: %r', t.get_name(), exc)
                        else:
                            log.info('Session ended by task: %s', t.get_name())
                    for t in pending:
                        t.cancel()
                    for t in pending:
                        with contextlib.suppress(asyncio.CancelledError, Exception):
                            await t
                    for t in done:
                        exc = t.exception()
                        if exc and not isinstance(exc, asyncio.CancelledError):
                            if not dispatcher.end_requested and is_transient_live_error(exc):
                                reconnect_reason = f'transient_error: {exc}'
                            else:
                                raise exc
            except Exception as exc:
                if dispatcher.end_requested:
                    break
                if resumption_handle is not None:
                    log.warning(
                        'Live resume with handle failed (%r) — clearing handle and re-seeding fresh session',
                        exc,
                    )
                    resumption_handle = None
                    reconnect_reason = 'stale_handle_fallback'
                elif is_transient_live_error(exc):
                    reconnect_reason = f'transient_connect_error: {exc}'
                else:
                    raise
            finally:
                pte_drill.detach_session()

            if dispatcher.end_requested or reconnect_reason is None:
                break

            if reconnect_reason == 'stale_handle_fallback':
                is_reconnect = True
                await asyncio.sleep(0.3)
                continue

            if reconnect_reason == 'go_away':
                # Let any already-buffered reply finish playing cleanly before reconnecting.
                drain_deadline = time.monotonic() + 2.0
                while speaker.is_speaking and time.monotonic() < drain_deadline:
                    await asyncio.sleep(0.1)
                if turn_completed or (time.monotonic() - attempt_started) >= 15.0:
                    consecutive_drops = 0
                else:
                    consecutive_drops += 1
                if consecutive_drops > MAX_AUTO_RECONNECTS:
                    log.warning('Exceeded %d consecutive GoAway reconnects — returning to standby', MAX_AUTO_RECONNECTS)
                    break
                is_reconnect = True
                await asyncio.sleep(0.3)
                continue

            # Transient WebSocket/API drop (e.g., 1011 high demand)
            if turn_completed or (time.monotonic() - attempt_started) >= 15.0:
                consecutive_drops = 1
            else:
                consecutive_drops += 1
            if consecutive_drops > MAX_AUTO_RECONNECTS:
                log.warning(
                    'Transient Live errors persisted after %d reconnect attempts — returning to standby (local game/drill state preserved)',
                    MAX_AUTO_RECONNECTS,
                )
                break
            backoff = min(3.0, float(consecutive_drops))
            log.info(
                'Transient Live drop (%s) — auto-reconnecting in %.1fs (attempt %d/%d, resume=%s)...',
                reconnect_reason,
                backoff,
                consecutive_drops,
                MAX_AUTO_RECONNECTS,
                bool(resumption_handle),
            )
            is_reconnect = True
            await asyncio.sleep(backoff)
    finally:
        pte_drill.detach_session()
        if timer_manager is not None:
            timer_manager.set_active_speaker(None)
        await speaker.close()
        if play_chimes:
            with contextlib.suppress(Exception):
                await play_one_shot_pcm(cfg.alsa_playback_device, SLEEP_CHIME_PCM)
                await asyncio.sleep(0.25)
        log.info('Gemini Live session closed.')
