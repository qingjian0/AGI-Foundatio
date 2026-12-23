"""Fail-closed URL provenance validation for staged corpus records."""
from __future__ import annotations

import hashlib
import ipaddress
import json
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_URL_POLICY_PATH = ROOT / "corpus" / "source-url-policy-v1.json"
POLICY_SCHEMA_VERSION = "agi-corpus-source-url-policy-v1"
_ALLOWED_MODES = {"public_web_url", "https_public_web_url", "https_host_allowlist"}
_RESERVED_SUFFIXES = (".invalid", ".example", ".test", ".localhost", ".local", ".internal")
_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")


def _normalize_suffix(value: Any) -> str | None:
    if not isinstance(value, str) or not value or value.strip() != value:
        return None
    try:
        host = value.rstrip(".").encode("idna").decode("ascii").lower()
    except UnicodeError:
        return None
    labels = host.split(".")
    if len(labels) < 2 or len(host) > 253 or any(not _LABEL_RE.fullmatch(x) for x in labels):
        return None
    return host


def load_url_policy(path: Path = DEFAULT_URL_POLICY_PATH) -> tuple[dict[str, Any], str]:
    """Load the versioned policy and return its parsed form plus raw-file SHA-256."""
    raw = Path(path).read_bytes()
    try:
        policy = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid source URL policy JSON: {exc}") from exc
    if not isinstance(policy, dict) or policy.get("schema_version") != POLICY_SCHEMA_VERSION:
        raise ValueError("unsupported source URL policy schema_version")
    if not isinstance(policy.get("policy_version"), str) or not policy["policy_version"]:
        raise ValueError("source URL policy_version is required")
    rules = policy.get("sources")
    if not isinstance(rules, dict) or not rules:
        raise ValueError("source URL policy must contain source rules")
    for source_id, rule in rules.items():
        if not isinstance(source_id, str) or not source_id or not isinstance(rule, dict):
            raise ValueError("invalid source URL policy rule")
        if rule.get("mode") not in _ALLOWED_MODES:
            raise ValueError(f"{source_id}: unsupported URL policy mode")
        if not isinstance(rule.get("require_url"), bool):
            raise ValueError(f"{source_id}: require_url must be boolean")
        suffixes = rule.get("allowed_host_suffixes", [])
        if rule["mode"] == "https_host_allowlist":
            if not isinstance(suffixes, list) or not suffixes:
                raise ValueError(f"{source_id}: HTTPS host allowlist must be non-empty")
        elif suffixes not in (None, []):
            raise ValueError(f"{source_id}: host suffixes only apply to allowlist mode")
        for suffix in suffixes or []:
            if _normalize_suffix(suffix) is None:
                raise ValueError(f"{source_id}: invalid host suffix {suffix!r}")
    return policy, hashlib.sha256(raw).hexdigest()


def _extract_record_url(row: dict[str, Any]) -> Any:
    for key in ("url", "item_url", "source_url"):
        value = row.get(key)
        if value not in (None, ""):
            return value
    for metadata_key in ("source_metadata", "metadata", "meta"):
        metadata = row.get(metadata_key)
        if isinstance(metadata, dict):
            for key in ("url", "item_url", "source_url"):
                value = metadata.get(key)
                if value not in (None, ""):
                    return value
    return None


def validate_record_url(
    source_id: str,
    row: dict[str, Any],
    policy: dict[str, Any],
) -> tuple[bool, str, str | None]:
    """Return (accepted, reason, normalized host); this function makes no network calls."""
    rules = policy.get("sources")
    if not isinstance(rules, dict) or source_id not in rules:
        return False, "unknown_source_policy", None
    rule = rules[source_id]
    value = _extract_record_url(row)
    if value is None:
        if rule["require_url"]:
            return False, "missing_url", None
        return True, "url_not_required", None
    if not isinstance(value, str) or not value or value.strip() != value:
        return False, "invalid_url_value", None
    if any(ord(char) < 0x20 for char in value) or "\\" in value:
        return False, "invalid_url_characters", None
    try:
        parsed = urlsplit(value)
        scheme = parsed.scheme.lower()
        raw_host = parsed.hostname
        port = parsed.port
    except ValueError:
        return False, "malformed_url", None
    mode = rule["mode"]
    allowed_schemes = {"http", "https"} if mode == "public_web_url" else {"https"}
    if scheme not in allowed_schemes:
        return False, "scheme_not_allowed", None
    if not parsed.netloc or not raw_host:
        return False, "absolute_url_required", None
    if parsed.username is not None or parsed.password is not None:
        return False, "credentials_not_allowed", None
    if port is not None and port != (443 if scheme == "https" else 80):
        return False, "nonstandard_port", None
    try:
        host = raw_host.rstrip(".").encode("idna").decode("ascii").lower()
    except UnicodeError:
        return False, "invalid_hostname", None
    labels = host.split(".")
    if not host or len(host) > 253 or len(labels) < 2 or any(not _LABEL_RE.fullmatch(x) for x in labels):
        return False, "invalid_hostname", host or None
    try:
        ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        return False, "ip_literal_not_allowed", host
    if host == "localhost" or any(host.endswith(suffix) for suffix in _RESERVED_SUFFIXES):
        return False, "reserved_hostname", host
    if mode == "https_host_allowlist":
        suffixes = [_normalize_suffix(x) for x in rule["allowed_host_suffixes"]]
        if not any(host == suffix or host.endswith("." + suffix) for suffix in suffixes):
            return False, "host_not_allowed", host
    return True, "accepted", host
