"""Phrase chunker between the token stream and TTS.

The first chunk is cut as early as possible (first clause, or 5 words) since
it alone decides TTFAB; later chunks follow sentence boundaries so prosody
stays natural.
"""
from __future__ import annotations

import re

_CLAUSE = re.compile(r"[,;:—]\s*$")
_SENT = re.compile(r"[.!?](\"|')?\s*$")


class PhraseChunker:
    def __init__(self, first_words: int = 5, max_words: int = 18):
        self.buf = ""
        self.first = True
        self.first_words, self.max_words = first_words, max_words

    def add(self, tok: str) -> list[str]:
        self.buf += tok
        out = []
        words = len(self.buf.split())
        # only cut on a token that ended with whitespace or punctuation
        at_boundary = tok[-1:].isspace() or _SENT.search(self.buf) or _CLAUSE.search(self.buf)
        if not at_boundary or not self.buf.strip():
            return out
        if self.first:
            cut = bool(_SENT.search(self.buf) or _CLAUSE.search(self.buf)) or words >= self.first_words
        else:
            cut = (_SENT.search(self.buf) and words >= 4) or (_CLAUSE.search(self.buf) and words >= 10) \
                or words >= self.max_words
        if cut:
            out.append(self.buf)
            self.buf, self.first = "", False
        return out

    def flush(self) -> str | None:
        s, self.buf = self.buf, ""
        return s if s.strip() else None
