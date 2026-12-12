"""Reusable multi-key UTF-8 pointer-label utilities for retrieval benchmark v0.3."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib


@dataclass(frozen=True)
class Fact:
    key: str
    value: str
    value_start_byte: int
    value_end_byte: int


def parse_facts_and_query(prompt: str) -> tuple[list[Fact], str, str]:
    """Parse canonical F:...;Q=... and alternate FACTS[...] QUERY[...] forms."""
    raw = prompt.encode("utf-8")
    if prompt.startswith("F:") and prompt.endswith(" <A>"):
        body = prompt[2:-4]
        if ";Q=" not in body:
            raise ValueError("canonical prompt is missing ;Q=")
        facts_text, query = body.rsplit(";Q=", 1)
        fmt = "canonical"
        base_offset = len("F:".encode())
    elif prompt.startswith("FACTS[") and prompt.endswith(" <A>"):
        body = prompt[len("FACTS["):-4]
        if "] QUERY[" not in body or not body.endswith("]"):
            raise ValueError("alternate prompt is malformed")
        facts_text, query = body[:-1].split("] QUERY[", 1)
        fmt = "alternate"
        base_offset = len("FACTS[".encode())
    else:
        raise ValueError("unsupported prompt format")

    facts = []
    cursor = base_offset
    for item in facts_text.split(";"):
        if "=" not in item:
            raise ValueError("fact is missing '='")
        key, value = item.split("=", 1)
        if not key or not value:
            raise ValueError("fact key and value must be non-empty")
        value_start = cursor + len((key + "=").encode("utf-8"))
        value_end = value_start + len(value.encode("utf-8"))
        facts.append(Fact(key, value, value_start, value_end))
        cursor += len(item.encode("utf-8")) + 1
    if not facts or not query:
        raise ValueError("facts and query key must be non-empty")
    keys = [fact.key for fact in facts]
    if len(keys) != len(set(keys)):
        raise ValueError("fact keys must be unique")
    return facts, query, fmt


def target_source_span(prompt: str, target_key: str, target_index: int | None = None) -> tuple[int, int]:
    """Return (UTF-8 byte start, byte length) for the value belonging to target_key."""
    facts, query, _ = parse_facts_and_query(prompt)
    if query != target_key:
        raise ValueError("target key does not match query key")
    matches = [(i, fact) for i, fact in enumerate(facts) if fact.key == target_key]
    if len(matches) != 1:
        raise ValueError("target key must resolve to exactly one fact")
    index, fact = matches[0]
    if target_index is not None and index != target_index:
        raise ValueError("target index does not match parsed fact position")
    return fact.value_start_byte, fact.value_end_byte - fact.value_start_byte


def absent_key_for_prompt(prompt: str, reserved_keys: set[str] | None = None) -> str:
    """Create an absent key matching the facts namespace and three-digit format."""
    facts, _, _ = parse_facts_and_query(prompt)
    keys = [fact.key for fact in facts]
    if not all(len(key) >= 4 and key[-3:].isdigit() for key in keys):
        raise ValueError("facts must use a shared prefix plus three-digit numeric suffix")
    prefixes = {key[:-3] for key in keys}
    if len(prefixes) != 1:
        raise ValueError("facts must share one key namespace prefix")
    prefix = next(iter(prefixes))
    used = set(keys)
    digest = hashlib.sha256(prompt.encode("utf-8")).digest()
    # Match the existing 64-key vocabulary so absence cannot be inferred from an unseen suffix range.
    start = int.from_bytes(digest[:4], "big") % 64
    for offset in range(64):
        candidate = f"{prefix}{(start + offset) % 64:03d}"
        if candidate not in used and candidate not in (reserved_keys or set()):
            return candidate
    raise ValueError("no absent key available in namespace")


def append_unknown_query(prompt: str, absent_key: str | None = None, reserved_keys: set[str] | None = None) -> str:
    """Replace the query with a same-namespace key guaranteed absent from the facts."""
    facts, _, fmt = parse_facts_and_query(prompt)
    if absent_key is None:
        absent_key = absent_key_for_prompt(prompt, reserved_keys=reserved_keys)
    if absent_key in {fact.key for fact in facts} or absent_key in (reserved_keys or set()):
        raise ValueError("unknown query key must be absent")
    if fmt == "canonical":
        return prompt.rsplit(";Q=", 1)[0] + f";Q={absent_key} <A>"
    return prompt.rsplit(" QUERY[", 1)[0] + f" QUERY[{absent_key}] <A>"


def format_prediction(position: int, value: str) -> str:
    if position < 0 or position >= 32:
        raise ValueError("fact position must be in [0, 31]")
    return f"P{position:02X}V{value}"


def parse_prediction_v03(prediction: str) -> tuple[int | None, str | None]:
    if prediction == "UNKNOWN":
        return None, None
    if not prediction.startswith("P") or "V" not in prediction:
        return None, None
    position_text, value = prediction[1:].split("V", 1)
    if len(position_text) != 2:
        return None, None
    try:
        position = int(position_text, 16)
    except ValueError:
        return None, None
    if not 0 <= position < 32:
        return None, None
    return position, value
