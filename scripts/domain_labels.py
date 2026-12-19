"""Conservative metadata-only domain labeling for corpus staging.

Labels are emitted only from explicit, machine-readable taxonomy metadata.
No source-id, dataset-name, or free-text keyword guessing is used.
"""
from __future__ import annotations

import re
from typing import Any

_FIELDS = (
    "domain_label", "primary_category", "arxiv_category", "categories",
    "category", "subjects", "subject", "mesh_terms", "discipline", "field",
)
_MATH_PREFIXES = ("math.",)
_SCIENCE_PREFIXES = ("physics.", "q-bio.", "q-fin.", "stat.", "cs.", "eess.")
_MATH_TERMS = {
    "mathematics", "mathematical logic", "logic", "mathematical sciences",
    "math", "math_logic",
}
_SCIENCE_TERMS = {
    "science", "technology", "science and technology", "computer science",
    "physics", "biology", "medicine", "engineering", "scientific research",
    "science_technology", "scitech",
}


def _values(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple, set)):
        return [item for item in value if isinstance(item, str)]
    if isinstance(value, dict):
        return [str(key) for key, enabled in value.items() if enabled]
    return []


def classify_domain_from_metadata(metadata: dict[str, Any]) -> dict[str, Any] | None:
    """Return an auditable label only when explicit taxonomy is decisive."""
    evidence: list[tuple[str, str, str]] = []
    for field in _FIELDS:
        for raw in _values(metadata.get(field)):
            token = re.sub(r"\s+", " ", raw.strip().lower().replace("-", "_"))
            if not token:
                continue
            if token == "math_logic" or token in _MATH_TERMS:
                evidence.append(("math_logic", field, raw))
            elif token == "science_technology" or token in _SCIENCE_TERMS:
                evidence.append(("science_technology", field, raw))
            else:
                arxiv = token.replace("_", ".")
                if arxiv.startswith(_MATH_PREFIXES):
                    evidence.append(("math_logic", field, raw))
                elif arxiv.startswith(_SCIENCE_PREFIXES):
                    evidence.append(("science_technology", field, raw))
    labels = {item[0] for item in evidence}
    if len(labels) != 1:
        return None
    label = next(iter(labels))
    selected = [item for item in evidence if item[0] == label]
    return {
        "domain_label": label,
        "domain_label_method": "explicit_taxonomy_metadata_v1",
        "domain_label_confidence": 1.0,
        "domain_label_evidence": [
            {"field": field, "value": value} for _, field, value in selected
        ],
    }
