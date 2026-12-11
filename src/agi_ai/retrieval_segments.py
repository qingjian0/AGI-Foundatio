"""Parse structured key/value facts into UTF-8 byte spans for segmented retrieval."""
from __future__ import annotations

from dataclasses import dataclass
import re

_PROMPT = re.compile(r"^F:(?P<facts>[0-9A-F]=[0-9]+(?:;[0-9A-F]=[0-9]+)*);Q=(?P<query>[0-9A-F]) <A>$")


@dataclass(frozen=True)
class FactSpan:
    index: int
    key: str
    value: str
    fact_start: int
    key_start: int
    key_end: int
    value_start: int
    value_end: int
    fact_end: int


@dataclass(frozen=True)
class ParsedRetrievalPrompt:
    query_key: str
    query_start: int
    query_end: int
    facts: tuple[FactSpan, ...]


def parse_retrieval_prompt(prompt: str) -> ParsedRetrievalPrompt:
    """Parse F:key=value;...;Q=key <A>, returning half-open UTF-8 byte spans."""
    match = _PROMPT.fullmatch(prompt)
    if match is None:
        raise ValueError("prompt does not match the structured retrieval contract")

    facts_text = match.group("facts")
    query_key = match.group("query")
    fact_records = facts_text.split(";")
    facts: list[FactSpan] = []
    seen: set[str] = set()
    cursor = len(b"F:")

    for index, raw_fact in enumerate(fact_records):
        key, value = raw_fact.split("=", 1)
        if key in seen:
            raise ValueError(f"duplicate fact key: {key}")
        seen.add(key)
        fact_start = cursor
        key_start = cursor
        key_end = key_start + len(key.encode("utf-8"))
        value_start = key_end + 1
        value_end = value_start + len(value.encode("utf-8"))
        fact_end = value_end
        facts.append(FactSpan(
            index=index, key=key, value=value,
            fact_start=fact_start, key_start=key_start, key_end=key_end,
            value_start=value_start, value_end=value_end, fact_end=fact_end,
        ))
        cursor = fact_end + (1 if index + 1 < len(fact_records) else 0)

    raw_prompt = prompt.encode("utf-8")
    query_marker = raw_prompt.find(b";Q=")
    if query_marker < 0:
        raise ValueError("missing query marker")
    query_start = query_marker + len(b";Q=")
    query_end = query_start + len(query_key.encode("utf-8"))
    return ParsedRetrievalPrompt(
        query_key=query_key, query_start=query_start, query_end=query_end,
        facts=tuple(facts),
    )
