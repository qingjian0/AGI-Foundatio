"""Deterministic symbolic oracle for validating synthetic benchmark contracts."""
from __future__ import annotations

import re

from agi_ai.benchmark import TaskExample


def solve_example(example: TaskExample) -> str:
    """Solve an example from its prompt only; never read its target or metadata."""
    prompt = example.prompt

    if example.task == "explicit_kv_retrieval":
        facts = re.findall(r"<WRITE><KEY>(.)<VALUE>(.)</WRITE>", prompt)
        query = re.search(r"<QUERY>(.)<ANSWER>$", prompt)
        if query is None or not facts:
            raise ValueError("malformed explicit key/value retrieval prompt")
        mapping: dict[str, str] = {}
        for key, value in facts:
            if key in mapping:
                raise ValueError("duplicate explicit key in memory")
            mapping[key] = value
        if query.group(1) not in mapping:
            raise ValueError("queried explicit key is absent from memory")
        return mapping[query.group(1)]

    if example.task == "copy_lookup":
        match = re.fullmatch(r"[PQ]([A-H])\|", prompt)
        if match is None:
            raise ValueError("malformed copy-lookup prompt")
        return match.group(1)

    if example.task == "associative_retrieval":
        facts = re.search(r"<FACTS> (.*?) <QUERY>", prompt)
        query = re.search(r"<QUERY> (K\d{2}) <ANSWER>$", prompt)
        if facts is None or query is None:
            raise ValueError("malformed associative-retrieval prompt")
        mapping = {}
        for fact in facts.group(1).split(";"):
            match = re.fullmatch(r"(K\d{2})=([A-HJ-NP-Z2-9])", fact)
            if match is None or match.group(1) in mapping:
                raise ValueError("malformed or duplicate associative fact")
            mapping[match.group(1)] = match.group(2)
        if query.group(1) not in mapping:
            raise ValueError("queried key is absent from facts")
        return mapping[query.group(1)]

    if example.task == "delayed_retrieval":
        query = re.search(r"<QUERY> retrieve (K\d+) <ANSWER>$", prompt)
        facts = re.search(r"<FACTS> (.*?) <QUERY>", prompt)
        if query is None or facts is None:
            raise ValueError("malformed delayed-retrieval prompt")
        key = query.group(1)
        for fact in facts.group(1).split(" ; "):
            if fact.startswith(key + "="):
                return fact.split("=", 1)[1]
        raise ValueError("queried key is absent from facts")

    if example.task == "compositional_rules":
        match = re.search(
            r"A=(\d); B=(\d); C=(\d) <RULE> Z=(AND\(OR\(A,B\),C\)|XOR\(AND\(A,B\),C\))",
            prompt,
        )
        if match is None:
            raise ValueError("malformed compositional-rules prompt")
        a, b, c = (int(match.group(i)) for i in (1, 2, 3))
        rule = match.group(4)
        value = ((a | b) & c) if rule.startswith("AND") else ((a & b) ^ c)
        return str(value)

    if example.task == "causal_intervention":
        match = re.search(
            r"exogenous U is fixed at (\d) <INTERVENTION> do\(X=(\d)\)", prompt
        )
        if match is None:
            raise ValueError("malformed causal-intervention prompt")
        u, intervention = (int(match.group(i)) for i in (1, 2))
        return str(intervention & u)

    if example.task == "grid_planning":
        match = re.search(
            r"width=(\d+); height=(\d+); obstacles=none; "
            r"start=(\d+),(\d+); goal=(\d+),(\d+)",
            prompt,
        )
        if match is None:
            raise ValueError("malformed grid-planning prompt")
        _, _, sx, sy, gx, gy = (int(match.group(i)) for i in range(1, 7))
        horizontal = ("R" if gx > sx else "L") * abs(gx - sx)
        vertical = ("D" if gy > sy else "U") * abs(gy - sy)
        return horizontal + vertical or "STAY"

    if example.task == "selective_unknown":
        query = re.search(r"<QUERY> ([\w]+\.(?:color|mass)) <CONFIDENCE>", prompt)
        if query is None:
            raise ValueError("malformed selective-unknown prompt")
        queried_fact = query.group(1)
        facts = prompt.split("<FACTS> ", 1)[1].split(" <QUERY>", 1)[0]
        return "blue" if queried_fact in facts else "UNKNOWN"

    raise ValueError(f"unsupported task: {example.task}")
