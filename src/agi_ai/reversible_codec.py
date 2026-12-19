"""Versioned raw-text adapter for the reversible SentencePiece profile."""
from __future__ import annotations

PROFILE_SCHEMA = "agi-reversible-sentencepiece-v1"
ESC = "\ue000"
ESCAPES = {ESC: "e", "\u2581": "s", "\n": "n", "\r": "r", "\t": "t"}
UNESCAPES = {value: key for key, value in ESCAPES.items()}


def escape(text: str) -> str:
    return "".join(ESC + ESCAPES[c] if c in ESCAPES else c for c in text)


def unescape(text: str) -> str:
    stream = iter(text)
    parts = []
    for c in stream:
        if c != ESC:
            parts.append(c)
            continue
        code = next(stream, None)
        if code not in UNESCAPES:
            raise ValueError("Invalid or incomplete whitespace escape")
        parts.append(UNESCAPES[code])
    return "".join(parts)
