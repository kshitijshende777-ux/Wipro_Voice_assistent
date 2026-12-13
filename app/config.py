"""Central configuration, read once from environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_dotenv(path: Path | None = None) -> None:
    """Tiny .env loader (no extra dependency). Real environment variables win."""
    p = path or ROOT / ".env"
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip()
        if v[:1] in "\"'" and v[-1:] == v[:1]:
            v = v[1:-1]
        else:
            v = "" if v.startswith("#") else v.split(" #", 1)[0].strip()   # allow trailing comments
        if k and v and k not in os.environ:
            os.environ[k] = v


load_dotenv()


def _f(name: str, default: float) -> float:
    return float(os.getenv(name, default))


def _i(name: str, default: int) -> int:
    return int(os.getenv(name, default))


@dataclass(frozen=True)
class VADConfig:
    model_path: Path = Path(os.getenv("VAD_MODEL", ROOT / "models" / "silero_vad.onnx"))
    sample_rate: int = 16000
    window: int = 512                      # silero v5 window at 16 kHz (32 ms)
    start_threshold: float = _f("VAD_START_THRESHOLD", 0.5)
    end_threshold: float = _f("VAD_END_THRESHOLD", 0.35)   # hysteresis
    min_speech_ms: int = _i("VAD_MIN_SPEECH_MS", 160)       # debounce speech start
    min_silence_ms: int = _i("VAD_MIN_SILENCE_MS", 320)     # end-of-utterance hangover
    pre_roll_ms: int = _i("VAD_PRE_ROLL_MS", 300)           # audio kept before onset
    spec_silence_ms: int = _i("VAD_SPEC_SILENCE_MS", 96)   # speculative end-of-turn
    barge_in_min_speech_ms: int = _i("BARGE_IN_MIN_SPEECH_MS", 96)
    barge_in_threshold: float = _f("BARGE_IN_THRESHOLD", 0.6)


@dataclass(frozen=True)
class TransportConfig:
    audio_queue_max: int = _i("AUDIO_QUEUE_MAX", 200)   # ~4 s of 20 ms frames
    video_queue_max: int = _i("VIDEO_QUEUE_MAX", 4)     # drop-oldest: video is lossy by design
    heartbeat_s: float = _f("HEARTBEAT_S", 5.0)
    idle_timeout_s: float = _f("IDLE_TIMEOUT_S", 20.0)


@dataclass(frozen=True)
class Settings:
    vad: VADConfig = field(default_factory=VADConfig)
    transport: TransportConfig = field(default_factory=TransportConfig)
    debug_previews: bool = os.getenv("DEBUG_PREVIEWS", "1") == "1"


settings = Settings()
