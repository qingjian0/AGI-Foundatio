import pytest

from agi_ai.reversible_codec import ESC, escape, unescape


def test_unicode_round_trip():
    for raw in ("", "中文  café\r\n\t▁", ESC + "s", "".join(map(chr, range(128)))):
        encoded = escape(raw)
        assert unescape(encoded).encode() == raw.encode()
        assert not set(encoded).intersection("\r\n\t▁")
    for invalid in (ESC, ESC + "?"):
        with pytest.raises(ValueError):
            unescape(invalid)
