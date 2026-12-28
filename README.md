# TrackMate Voice Companion (Onboard Mic + Speaker · Gemini 4 Live)

Real-time onboard voice + vision companion for **[TrackMate](https://github.com/jkmind-set/trackmate-ros2)** running on the Raspberry Pi 5 host using the **Gemini 4 Live API** (`gemini-4-live`, `google-genai >= 3.2.0`, `v1beta`).

Say **"Hello Mate"** or **"Hello TrackMate"** to wake TrackMate offline (zero idle API cost via **Silero VAD + local Moonshine Base EN ASR**, ~2–4% idle Pi 5 CPU, zero cloud keys or expiration), talk naturally in the **Leda** voice, send him to any mapped room, ask for battery/status, trigger instant **STOP**, or ask *"What do you see?"* using his live Aurora 930 RGB camera.

---

## Architecture

```text
  USB Mic & Speaker (ALSA card 2 · plughw:2,0)
       │
       ├── Silero VAD (~2% idle CPU) ─▶ Moonshine Base EN ASR ($0, offline)
       │                                 └─▶ "Hello Mate" / "Hello TrackMate" ─▶ Gemini 4 Live
       ├── arecord 16 kHz PCM ──▶ [Half-Duplex Echo Gate] ──▶ Gemini 4 Live (v1beta, Leda)
       └── aplay   24 kHz PCM ◀────────────────────────────── Gemini 4 Live audio out
                                                                   │
                                                         BLOCKING / NON_BLOCKING tools
                                                                   ▼
                                           TrackMate Bridge (:8090) + Camera (:8080)
                                    (get_status, list_rooms, go_to_room, stop_robot,
                                     find_me, look_around, end_conversation)
```

### Why Host-Side on Pi 5 (Outside Docker, Separate from Jetson)?
- **Pi 5 remains the overall boss** for Nav2, LiDAR, drive STM32, safety guards/veto (no arm motion while driving), battery, voice, and chess; direct Pi 5 ALSA `/dev/snd` and WonderEchoPro serial access avoids Docker audio complexity.
- Runs in a clean Python 3.11 `.venv` using native `arecord`/`aplay` subprocess streaming (no `pyaudio`/`portaudio` C builds).
- Completely isolated from Nav2/ROS 2 and from the live **Jetson Orin Nano Super** vision + arm-motion coprocessor (`trackmate-jetson`, L4T R39.2.2 / **ROS 2 Jazzy native**, dedicated 1 Gbps Ethernet `Pi 5 ↔ Jetson`, Aurora 930 USB 3 → Jetson) — a cloud WebSocket drop or Jetson reboot can never affect robot navigation, driving safety, voice, or offline chess.

---

## Tools Exposed to Gemini 4 Live

| Tool | Action |
|---|---|
| `get_status` | Reads `GET :8090/api/status` (current room, battery %, charging, nav state) |
| `list_rooms` | Reads `GET :8090/api/rooms` |
| `go_to_room(room, unplugged_confirmed?)` | Validates room name, enforces `8200 mV` float-rail charging guard (accepts `unplugged_confirmed=true` only for `float_rail`, never active charging), calls `POST :8090/api/go/<room>` |
| `stop_robot` | Immediate E-STOP via `POST :8090/api/stop` (also stops any active light show) |
| `find_me` | Triggers LiDAR scan-match localization (`POST :8090/api/localize`) |
| `look_around` | Grabs a single JPEG from `:8080/snapshot?topic=/ascamera/camera_publisher/rgb0/image` and injects it into the live session's video input on demand (zero continuous video token cost) |
| `list_shows` / `start_show` / `stop_show` | Controls TrackMate's onboard RGB lights, public-domain buzzer tunes & interactive LiDAR games (`christmas`, `birthday`, `police`, `radar`, `fireworks`, `redlight`, `rainbow`, `disco`, `breathing`, `morse`) via unified bridge `/api/show/*` (with `trackmate-show` CLI fallback) — lights-only safe default, `8200 mV` float-rail lock, `0.50 m` dance clearance guard, quiet hours `22:00–07:00 SGT`, fast spoken stop (`BLOCKING`) |
| `get_weather` / `get_news(topic?, offset?)` / `get_time` | Live Open-Meteo weather, paginated Google News RSS headlines (`offset` for next stories), and local clock (`BLOCKING`) |
| `set_timer` / `list_timers` / `cancel_timer` | Local countdown timers that ring on TrackMate's speaker (`BLOCKING`, persists across standby) |
| `start_pte_drill` / `next_pte_item` / `retry_pte_item` / `evaluate_repeat_sentence` / `stop_pte_drill` | Practice-only PTE speaking drills (Repeat Sentence with deterministic dual-ear Moonshine/Gemini reconciliation + retry/go-back, Read Aloud, Describe Image with 25 s prep / 40 s speak cues, `BLOCKING`, strictly score-free) |
| `start_chess` / `make_chess_move` / `undo_chess_move` / `chess_status` / `end_chess` | Deterministic offline `python-chess` arbitrator for physical-board voice games (`BLOCKING`, validates legality/endings, logs PGN on game end) |
| `start_chess_opponent` / `confirm_chess_move` / `adjust_chess_rating` / `chess_hint` / `chess_review` | Local offline Stockfish chess opponent (`BLOCKING`, configurable Elo, dictate-then-wait physical board sync, separate full-strength hint & post-game blunder review) |
| `end_conversation` | Cleanly closes the live session after saying goodbye |

### Session Memory Digest & Event Logging
- On wake/session start, TrackMate fetches `GET :8090/api/memory/recent` (authenticated with the master bridge token) and injects a concise `<= 300`-character digest (last room, last nav failure, battery trend) into Gemini's system context — failing silently if the bridge is unreachable.
- Major voice commands (`go_to_room`, `stop_robot`, `find_me`) and completed chess games log lightweight `voice_command` / `chess_result` notes to `POST :8090/api/memory/note` (fail-silent, never blocks replies).

---

## PTE Speaking Drill Mode (Practice Only — Never Scored)

During any normal Gemini Live voice session, say **"start PTE drill"** or **"PTE practice"** to practice English speaking fluency reps with TrackMate:

- **Choose a drill** (defaults to **Repeat Sentence** if unspecified):
  1. **Repeat Sentence** — TrackMate reads one curated 8–14 word sentence (gently ramping across 3 difficulty tiers), waits for you to repeat it, gives brief word-level accuracy + fluency feedback, and offers the next sentence.
  2. **Read Aloud check** — Read a sentence from your practice portal/app aloud; TrackMate comments only on clarity, pacing, and obvious mispronunciations it actually heard (never invents errors).
  3. **Describe Image structure** — TrackMate presents a chart/diagram/photo topic, enforces **25 seconds** of silent prep before chiming & saying **"Begin."**, listens for **35–40 seconds**, then gives brief feedback on structure (overview → details → conclusion), fluency, and timing.
- **Retry / difficulty / switch**: say *"retry"*, *"repeat that"*, or *"go back to the first one"* to re-attempt without advancing; say *"too long"*, *"shorter"*, or *"easier"* to drop immediately to short 8–9 word Tier 1 sentences (and stay there until you say *"harder"* / *"longer"*); or say *"next sentence"* / *"switch to Describe Image"*.
- **Exit cleanly**: say **"stop drill"** or **"end drill"** to return to normal TrackMate conversation (all drill state and timers clear immediately; normal 45 s idle close and `end_conversation` still apply).
- **No-scoring boundary**: TrackMate is a fluency practice partner only — it **never states or implies a PTE score, band, or pass/fail judgement**, and reminds you once per session that scored mocks live in your practice portal.

---

## Chess Arbitrator Mode (v1 — Physical Board, Voice Moves)

Play chess on a physical board while TrackMate tracks the position deterministically offline (`python-chess`, `chess==2.0.0`, zero cloud chess cost) and announces moves, checks, illegal moves, and game endings concisely in Leda's voice:

- **Start / assign players**: say **"Start chess"** or **"Chess arbitrator"**. TrackMate asks who is playing White and who is playing Black, then confirms (e.g., *"John White, Shinu Black. White to move."*).
- **Spoken moves**: say squares (*"e4"*, *"e four"*, *"pawn to e4"*), pieces (*"knight f3"*, *"bishop takes c6"*, *"queen to d1"*), castling (*"castle kingside"* / *"short castle"*, *"castle queenside"* / *"long castle"*), or promotions (*"e8 queen"* — if you omit the piece, TrackMate asks *"Promote to queen?"* rather than assuming). Ambiguous moves prompt for the origin square (*"Knight from b8 or f6?"*).
- **Corrections & queries**: say **"Undo"** / **"Take back"** (or *"undo twice"*) to revert half-moves — even after checkmate to reopen the game. Ask *"Whose turn?"*, *"What was the last move?"*, *"Read the moves"*, or *"Am I in check?"* at any time.
- **Endings & PGN export**: detects checkmate, stalemate, insufficient material, threefold repetition, and the 50-move rule automatically, plus confirmed resignation (*"I resign"*) and confirmed agreed draw (*"We agree a draw"*). On game end, the clean PGN move list (headers + moves only — never side-talk) is logged to `journalctl -u trackmate-voice.service`.
- **Exit cleanly**: say **"Stop chess"** or **"End game"** to clear chess state and return to normal conversation.
- **v1 Scope Notes**:
  - **Voice-announced moves only** — no camera board recognition in v1.
  - **Session-scoped only** — game state lives in memory in the running voice service (surviving transient Gemini Live `GoAway` / `1011` reconnects via automatic resumption + deterministic re-seed until explicitly stopped or goodbye) and does **not** persist across a service restart.
  - **No chess clock in v1** — timing is out of scope for v1 and noted as a possible v2 addition.
  - **Side-talk & English lock**: casual conversation and Malayalam side-talk between moves are ignored; all replies remain strictly English-only.

### Chess Opponent Mode (Local Offline Stockfish)

Play solo against TrackMate on your physical board while Arbitrator mode (John vs Shinu) stays completely separate and unchanged:

- **Engine**: Local Debian `stockfish` (`15.1-4`, `/usr/games/stockfish`, ~45 MB installed, never committed to Git), started lazily on the first opponent game with `Threads=1` and `Hash=32 MB` (~147 MB RSS, `0%` idle CPU) and shut down cleanly on game end or service stop. If Stockfish is missing or fails to start, Opponent mode says so plainly and Arbitrator mode continues working unaffected.
- **Start & rating dial**: say **"Play chess against me"** (defaults to you as White, TrackMate as Black at `TRACKMATE_CHESS_ELO=1400`) or override by voice (*"Play me at 1600"*, *"I'll play Black"*). Adjust mid-game with **"Play stronger"** / **"Play weaker"** (±100 Elo).
  - **Rating emulation**: At or above Stockfish's calibrated `UCI_Elo` floor (`1320` on Stockfish 16+, `1350` on Debian Bookworm's Stockfish 15.1), TrackMate uses `UCI_LimitStrength=true` + `UCI_Elo`. **Below that floor (approximate below 1320/1350)**, TrackMate never sets a sub-floor `UCI_Elo` — it uses `Skill Level` + depth cap + a human-like MultiPV blunder mix. Treat the rating number as a dial to tune by feel rather than an exact FIDE/Lichess rating.
- **Dictate-then-wait board sync**: After your move, TrackMate dictates his move unambiguously with from- and to-squares (*"My move: knight from g8 to f6. Say done when played."*) and **waits**. Say **"Done"** (*"played"* / *"okay"*) once moved on the physical board, or **"Repeat"** to hear it again. TrackMate refuses to apply your next move until you confirm his move.
- **Undo, desync, hints, draws & post-game review**:
  - **"Undo"** reverts a full round (TrackMate's move + yours) back to your turn; say **"Undo once"** for a single half-move.
  - **"Board is wrong"** / **"That piece isn't there"** reads back recent confirmed moves and offers undo.
  - **"Give me a hint"** runs a **separate** short-lived full-strength Stockfish instance (so opponent strength is never contaminated) and gives one labelled hint + short reason. No unsolicited hints or eval commentary during play.
  - **"I offer a draw"** lets Stockfish evaluate and accept or decline; after checkmate/resign/draw, say yes when offered a **short blunder review** (top 2–3 turning points) and the clean PGN logs to `journalctl`.

### Roadmap Note — Future Camera Board Vision & Onboard Arm Integration (Not Built Yet)

In TrackMate's dual-compute architecture (see `docs/HARDWARE.md` in `trackmate-ros2`), the **Jetson Orin Nano Super** (`trackmate-jetson`, L4T R39.2.2 / **ROS 2 Jazzy native**) owns Aurora 930 Pro vision + robotic arm motion (**MoveIt / vision-guided grasping** for the ordered **Yahboom DOFBOT SE Standard Kit**, not yet delivered/installed; **arm STM32** is muscle only via **serial to Jetson**) over dedicated 1 Gbps Ethernet ROS 2 (`Pi 5 ↔ Jetson`). The arm mounts **on TrackMate** (never desk-mounted) on the top plate of the stacked-plate rebuild with **Aurora 930 Pro eye-in-hand on top above the gripper**. **Pi 5** remains overall boss for Nav2, LiDAR, safety/veto (**no arm motion while driving**), battery, voice, and chess, so a Jetson crash only stops vision and arm motion. For physical chess board play (`< 30 cm` grasp radius), TrackMate drives to reposition between moves while the arm stays stationary.

Once the eye-in-hand camera view and Jetson vision pipeline are active, board vision should use **change detection rather than piece classification**: a known starting position plus `python-chess` legal moves tightly constrain what a changed-squares diff can mean, so TrackMate can propose the detected move and wait for voice confirmation before applying it. Prerequisites to verify then: desk-side top-down-ish angle, board filling the frame, high-contrast pieces, and fixed lighting.

---

## Quick Setup on TrackMate Pi 5

```bash
# 1. Create isolated Python 3.11 venv
cd ~/trackmate-voice
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2. Store secrets outside Git (chmod 600)
sudo install -d -m 0750 -o pi -g pi /etc/trackmate
# Write your Gemini API key into /etc/trackmate/gemini_api_key (chmod 600)
# Mirror TrackMate's bridge token into /etc/trackmate/bridge_token (chmod 600)
sudo install -m 0600 -o pi -g pi deploy/voice.env.example /etc/trackmate/voice.env
```

### Bench / CLI Modes

```bash
# Verify onboard speaker + mic loopback (3 s recording)
.venv/bin/python -m trackmate_voice --mode test-audio

# Verify WonderEchoPro hardware wake-word packet on /dev/ttyUSB1
.venv/bin/python -m trackmate_voice --mode test-wonderecho

# Start an immediate Gemini 4 Live voice session right now
.venv/bin/python -m trackmate_voice --mode session --greeting "Say a brief hello and introduce yourself."

# Bench local Silero VAD + Moonshine ASR wake detection (prints heard bursts + latency)
.venv/bin/python -m trackmate_voice --mode test-vad-asr

# Production Silero VAD + Moonshine ASR + WonderEchoPro hybrid loop (zero idle API cost)
.venv/bin/python -m trackmate_voice --mode vad-asr
```

### Run Tests Locally

```bash
python3 -m unittest discover -s tests -v
```

### Manual Verification: Language Drift & Background Speech (2-Minute Test)

1. Tail live timestamped transcripts on TrackMate:
   ```bash
   ssh pi@<trackmate-host> "journalctl -u trackmate-voice.service -f"
   ```
2. Wake TrackMate (**"Hello Mate"**) and ask a quick question (*"What time is it?"*) so the session is open.
3. Have **two people converse naturally near TrackMate for ~2 minutes** — mix English and another language (e.g., Malayalam/Hindi/Spanish phrases), talking **to each other** rather than TrackMate.
   - **Pass (background discipline):** TrackMate stays silent (no unsolicited interjections or *"I didn't catch that"* replies).
4. Directly address TrackMate (*"TrackMate, what's your battery?"* or *"How's the weather?"*).
   - **Pass (English lock):** TrackMate replies clearly in **English** with real tool data.
5. Inspect `[USER]`, `[TRACKMATE]`, and `[TURN_SUMMARY]` timestamps in `journalctl` to confirm what the model heard and verify zero language flips.

---

## Security & Safety

- **No secrets in Git**: `GEMINI_API_KEY` and `TRACKMATE_API_TOKEN` are loaded from `0600` files in `/etc/trackmate/` and never logged.
- **English-only & background-speech discipline**: `SYSTEM_INSTRUCTION`, `SpeechConfig.language_code` (`en-US`), and `AudioTranscriptionConfig.language_codes` (`en-SG,en-US`) strictly pin replies to English with no exceptions and instruct TrackMate to ignore side conversations not addressed to him.
- **Charging & stunt safety guards**: `go_to_room` and dance shows check `GET :8090/api/status` fail-closed and refuse motion whenever `charging: true` (including the `8200 mV` float-rail lock, requiring explicit unplug confirmation for freshly unplugged full packs); dance shows additionally enforce Nav2/joystick idle, battery `>= 20%`, and `>= 0.50 m` all-sector LiDAR clearance, while buzzer tunes respect quiet hours (`22:00–07:00 SGT`).
- **In-earshot trust boundary**: Local wake-word detection (**Silero VAD + Moonshine Base EN ASR** for *"Hello Mate"* / *"Hello TrackMate"*, plus optional WonderEchoPro hardware trigger) has no speaker-ID / voiceprint verification, so anyone within earshot can issue voice commands. Stop or disable `trackmate-voice.service` if you ever want voice control off.
- **Session cost & timeout guard**: Idle sessions automatically close after `45 s` (well below Gemini Live's `120 s` inactivity timeout) and reopen only on wake word.
- **Echo protection**: Half-duplex echo gating mutes outbound mic audio while TrackMate is speaking (`+400 ms` tail) so the speaker doesn't self-interrupt Gemini.
