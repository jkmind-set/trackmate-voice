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

### Why Host-Side (Outside Docker)?
- Direct Pi 5 ALSA `/dev/snd` and WonderEchoPro serial access with zero Docker audio headaches.
- Runs in a clean Python 3.11 `.venv` using native `arecord`/`aplay` subprocess streaming (no `pyaudio`/`portaudio` C builds).
- Completely isolated from Nav2/ROS 2 — a cloud WebSocket disconnect can never affect robot navigation.

---

## Tools Exposed to Gemini 4 Live

| Tool | Action |
|---|---|
| `get_status` | Reads `GET :8090/api/status` (current room, battery %, charging, nav state) |
| `list_rooms` | Reads `GET :8090/api/rooms` |
| `go_to_room(room)` | Validates room name, calls `POST :8090/api/go/<room>` with Bearer token |
| `stop_robot` | Immediate E-STOP via `POST :8090/api/stop` |
| `find_me` | Triggers LiDAR scan-match localization (`POST :8090/api/localize`) |
| `look_around` | Grabs a single JPEG from `:8080/snapshot?topic=/ascamera/camera_publisher/rgb0/image` and injects it into the live session's video input on demand (zero continuous video token cost) |
| `end_conversation` | Cleanly closes the live session after saying goodbye |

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
- **Charging drive guard**: `go_to_room` checks `GET :8090/api/status` first and **refuses to move** whenever `charging: true`, preventing TrackMate from driving off with his charging cable attached.
- **In-earshot trust boundary**: WonderEchoPro's wake word ("Hello Hiwonder") is the only trigger — there is no speaker-ID / voiceprint verification, so anyone within earshot (family, guests, or a TV saying the wake phrase) can issue voice commands. Stop or disable `trackmate-voice.service` if you ever want voice control off.
- **Session cost & timeout guard**: Idle sessions automatically close after `45 s` (well below Gemini Live's `120 s` inactivity timeout) and reopen only on wake word.
- **Echo protection**: Half-duplex echo gating mutes outbound mic audio while TrackMate is speaking (`+400 ms` tail) so the speaker doesn't self-interrupt Gemini.
