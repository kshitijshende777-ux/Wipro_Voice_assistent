"""Provider selection from environment.

  ASR_PROVIDER = auto | deepgram | groq | sim     (auto: deepgram > groq > sim)
  LLM_PROVIDER = auto | groq | sim                (auto: groq > sim)
  TTS_PROVIDER = auto | cartesia | sim            (auto: cartesia > sim)
"""
from __future__ import annotations

import logging
import os

log = logging.getLogger(__name__)
_LLM = None


def _choice(var: str, options: list[tuple[str, str]]) -> str:
    want = os.getenv(var, "auto").lower()
    if want != "auto":
        return want
    for name, key in options:
        if os.getenv(key):
            return name
    return "sim"


def make_asr():
    kind = _choice("ASR_PROVIDER", [("deepgram", "DEEPGRAM_API_KEY"), ("groq", "GROQ_API_KEY")])
    if kind == "deepgram":
        from .deepgram import DeepgramASR
        return DeepgramASR()
    if kind == "groq":
        from .groq import GroqWhisperASR
        return GroqWhisperASR()
    from .mock import MockASR
    return MockASR()


def get_llm():
    """Process-wide LLM client (shared keep-alive connection pool)."""
    global _LLM
    if _LLM is None:
        kind = _choice("LLM_PROVIDER", [("groq", "GROQ_API_KEY")])
        if kind == "groq":
            from .groq import GroqLLM
            _LLM = GroqLLM()
        else:
            from .mock import MockLLM
            _LLM = MockLLM()
    return _LLM


def make_tts():
    kind = _choice("TTS_PROVIDER", [("cartesia", "CARTESIA_API_KEY")])
    if kind == "cartesia":
        from .cartesia import CartesiaTTS
        return CartesiaTTS()
    from .mock import MockTTS
    return MockTTS()


def describe() -> dict:
    return {"asr": make_asr().name, "llm": get_llm().name, "tts": make_tts().name}
