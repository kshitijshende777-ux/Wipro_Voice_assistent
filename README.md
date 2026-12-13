# Real-time Multimodal Voice Agent

Talk to your webcam. The agent watches a live video stream and listens continuously. It is designed to minimise time to first audio byte (TTFAB) and supports interruption (barge-in). Performance depends on network conditions and provider latency; use live benchmarks before making latency claims.

| Phase | What | Write-up |
|---|---|---|
| 1 | Streaming ingestion (one duplex WebSocket) + Silero VAD | [docs/phase1.md](docs/phase1.md) |
| 2 | Dynamic visual buffering + token-budgeted context packing | [docs/phase2.md](docs/phase2.md) |
| 3 | Pipelined streaming ASR → VLM → TTS, TTFAB benchmarks | [docs/phase3.md](docs/phase3.md) |
| 4 | Barge-in cancellation + final optimisation | [docs/phase4.md](docs/phase4.md) |
| | **Full report** | [docs/REPORT.md](docs/REPORT.md) |
| | Demo video shot list | [docs/demo_script.md](docs/demo_script.md) |

## Quick start on Windows

You need **Python 3.10–3.13** ([python.org](https://www.python.org/downloads/), tick *"Add python.exe to PATH"* when installing) and **Chrome or Edge**.

**Easiest:** unzip the folder, then double-click **`run.bat`**. The first run installs everything (a few minutes). Your browser then opens at <http://localhost:8000>: click **Start** and allow camera and microphone. To stop, close the black window.

**Same thing in PowerShell**, if you prefer typing:

```powershell
cd C:\path\to\voice-agent                 # the unzipped folder
py -3 -m venv .venv                       # one time: create a private Python environment
.\.venv\Scripts\Activate.ps1              # if this is blocked, run once:
                                          #   Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install -r requirements.txt           # one time: install dependencies
Copy-Item .env.example .env               # one time: create your settings file
python -m uvicorn app.server:app --port 8000
```

Then open <http://localhost:8000>. **Use headphones**: otherwise the agent can hear itself through your speakers.

### Adding your API keys

Without keys everything still runs, using **built-in simulated** speech recognition, vision model and voice. The simulated voice is a murmur, and replies say they are simulated. It is useful for trying the pipeline and for benchmarks, not for real answers.

For real answers, get free keys and paste them into the file **`.env`** in the project folder (open it with Notepad: `notepad .env`):

| Key | What it does | Get it at |
|---|---|---|
| `GROQ_API_KEY` | Vision LLM that looks at the camera and answers (also a speech-recognition fallback) | <https://console.groq.com/keys> |
| `CARTESIA_API_KEY` | Streaming text-to-speech voice | <https://play.cartesia.ai/keys> |
| `DEEPGRAM_API_KEY` | Streaming speech recognition (fastest) | <https://console.deepgram.com> |

```
GROQ_API_KEY=gsk_your_key_here
CARTESIA_API_KEY=sk_car_your_key_here
DEEPGRAM_API_KEY=your_key_here
```

Save, then restart (close the window and double-click `run.bat` again). The page shows which providers are active, for example `deepgram:nova-3 · groq:qwen/qwen3.8-27b · cartesia:sonic-3.5`. Any key you leave empty falls back to its simulated provider, so you can add them one at a time. Never share or commit `.env`.

### Docker (optional, any OS)

```bash
docker compose up --build        # reads .env, serves http://localhost:8000
```

## Architecture

```
 Browser                                   Server (Python asyncio, one Session per client)
 ┌──────────────────────┐  one WebSocket  ┌─────────────────────────────────────────────────────────┐
 │ mic → AudioWorklet    │ ─ PCM16 20 ms ─▶│ transport ─▶ EventBus ─┬▶ VADStage ── start/pause/resume/end
 │ webcam → JPEG 4 fps   │ ─ JPEG ───────▶ │  (seq, loss concealment)├▶ VisionStage ─ keyframes (Phase 2)
 │                       │                 │                         └▶ TurnManager (Phases 3–4)
 │ PCM player worklet    │ ◀─ TTS PCM ──── │     ASR (stream) ─┐                              │
 │   flush() on cancel   │ ◀─ JSON events ─│     visual pack ──┴▶ VLM stream ─▶ chunker ─▶ TTS stream
 └──────────────────────┘                 │                         release gate + pacing ◀───┘
                                           └─────────────────────────────────────────────────────────┘
```

Every stage is an independent asyncio task. Stages only publish and consume typed events (`app/events.py`) through per-subscriber bounded queues, each with an explicit overflow policy. Ingestion never waits for inference, and inference never waits for playback. Each turn is one cancellable task tree.

**Latency tricks** (details in [docs/REPORT.md](docs/REPORT.md)):
- **Speculative end of turn:** start thinking after 96 ms of silence, but only start talking once 320 ms of silence confirms the turn.
- **Eager VLM:** the VLM starts on the streaming ASR's interim transcript, and restarts only if the final transcript differs.
- **Visual context ready early:** the visual context is pre-built while you are still talking.
- **Early first phrase:** the first phrase is sent to TTS as soon as possible.
- **Warm connections:** persistent keep-alive connections to every provider.

## Benchmarks

```powershell
python scripts\run_all_benchmarks.py            # everything, about 10 minutes; or double-click benchmark.bat
python scripts\run_all_benchmarks.py --quick    # about 3 minutes
```

This writes `benchmarks/SUMMARY.md` plus raw JSON. Individual tools:

| Script | Measures |
|---|---|
| `scripts/vad_eval.py` | VAD precision/recall, false triggers and end-of-turn lag on noisy, labelled speech |
| `scripts/vision_eval.py` | visual event recall against tokens for 4 frame-selection policies |
| `scripts/benchmark.py` | TTFAB per turn with a stage breakdown; barge-in onset-to-stop; false barge-ins from noise |
| `scripts/accuracy_eval.py` | visual-verbal accuracy: does the spoken answer name what the camera showed (needs a Groq key) |
| `scripts/sim_client.py` | transport stress: packet loss, jitter, bursts |

Live metrics: <http://localhost:8000/metrics> (p50/p90/p99 histograms for every stage).

### Token-budget tuning (Groq)

Set `VLM_MAX_IMAGES=1` in `.env` to send only the newest frame and reduce image-token use; use `2` to retain a context mosaic when available. Set `EAGER_LLM=0` to avoid speculative duplicate VLM requests when rate limits are tight. These settings trade visual history and potentially latency for lower request volume; they do not increase provider quota. `LLM_MAX_TOKENS` caps generated output, not input tokens.

## Tests

```powershell
pip install -r requirements-dev.txt
python -m pytest
```

32 tests cover the protocol, bus, VAD, visual buffer and selector, the orchestrator (release gate, speculative drop, eager restart, barge-in), and the Groq/Deepgram/Cartesia clients against local fakes of their wire protocols. Tests never call paid APIs.

## Layout

```
app/
  server.py, session.py, protocol.py, bus.py, events.py, metrics.py, config.py
  audio/vad.py        Silero VAD + turn segmenter (start / pause / resume / end, barge-in mode)
  vision/             features, keyframe buffer, context selector, stage
  agent.py            TurnManager: pipelined turn, release gate, pacing, barge-in
  textchunk.py        token stream → TTS phrases
  providers/          groq.py, deepgram.py, cartesia.py, mock.py (simulated), selection
web/                  browser client (capture + playback worklets, live metrics)
scripts/              benchmarks, evals, simulators
tests/                pytest suite
benchmarks/           saved results
docs/                 per-phase write-ups, report, demo script
run.bat / benchmark.bat / run.sh   one-click launchers
```
