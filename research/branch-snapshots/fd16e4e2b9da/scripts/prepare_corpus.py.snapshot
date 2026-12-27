"""Prepare the exact-byte AGI corpus from approved source JSONL staging files.

Input files are named <source_id>.jsonl. Each row contains source_id,
document_id, text, license, url and optional language. Files are streamed,
normalized, globally exact-deduplicated through SQLite, quota-limited per
source, then merged with UTF-8-safe weighted round-robin blocks. Raw corpora remain
outside Git.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
import tempfile
import unicodedata
from contextlib import ExitStack
from pathlib import Path
from typing import Any, BinaryIO
from urllib.parse import urlsplit

try:
    from scripts.corpus_provenance import decode_json_object, read_json_document
    from scripts.verify_hf_staging import verify_export_manifest
    from scripts.corpus_url_policy import load_url_policy, validate_record_url
    from scripts.validate_corpus_plan import APPROVALS, MIXTURE, REGISTRY, validate_plan
    from scripts.validate_source_review_decisions import PACKET as SOURCE_REVIEW_PACKET
    from scripts.validate_source_review_decisions import validate_packet
except ModuleNotFoundError:
    from corpus_provenance import decode_json_object, read_json_document
    from verify_hf_staging import verify_export_manifest
    from corpus_url_policy import load_url_policy, validate_record_url
    from validate_corpus_plan import APPROVALS, MIXTURE, REGISTRY, validate_plan
    from validate_source_review_decisions import PACKET as SOURCE_REVIEW_PACKET
    from validate_source_review_decisions import validate_packet


def canonical_license(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    raw = value.strip().lower().replace("_", "-")
    if raw.startswith("license:"):
        raw = raw.split(":", 1)[1].strip()

    # Parse a real Creative Commons host and exact versioned license path.
    # A matching substring in an unrelated URL (or a longer path) is not evidence.
    cc_urls = {
        "/licenses/by/4.0": "cc-by-4.0",
        "/licenses/by-sa/4.0": "cc-by-sa-4.0",
        "/licenses/by-nc/4.0": "cc-by-nc-4.0",
        "/licenses/by-nc-sa/4.0": "cc-by-nc-sa-4.0",
        "/licenses/by-nd/4.0": "cc-by-nd-4.0",
        "/licenses/by-nc-nd/4.0": "cc-by-nc-nd-4.0",
        "/publicdomain/zero/1.0": "cc0-1.0",
    }
    license_ids = set()
    for candidate in re.findall(r"https?://[^\s<>\x22\x27]+", raw):
        # Metadata often puts a URL inside prose or parentheses.
        try:
            parsed = urlsplit(candidate.rstrip(".,;)"))
        except ValueError:
            continue
        if parsed.netloc not in {"creativecommons.org", "www.creativecommons.org"}:
            continue
        path = parsed.path.rstrip("/")
        for prefix, license_id in cc_urls.items():
            suffix = path[len(prefix):] if path.startswith(prefix) else None
            if suffix == "" or (suffix and re.fullmatch(r"/(?:deed|legalcode)(?:\.[a-z-]+)?", suffix)):
                license_ids.add(license_id)
    if len(license_ids) == 1:
        return next(iter(license_ids))
    if len(license_ids) > 1:
        return ""

    normalized = "-".join(raw.split()).strip("- .;,")
    aliases = {
        "public-domain-us": "public-domain-us",
        "us-public-domain": "public-domain-us",
        "public-domain-(us)": "public-domain-us",
        "public-domain-united-states": "public-domain-us",
        "cc0": "cc0-1.0",
        "cc0-1.0": "cc0-1.0",
        "cc-by-4.0": "cc-by-4.0",
        "cc-by-v4.0": "cc-by-4.0",
        "cc-by-sa-4.0": "cc-by-sa-4.0",
        "cc-by-nc-4.0": "cc-by-nc-4.0",
        "cc-by-nc-sa-4.0": "cc-by-nc-sa-4.0",
        "cc-by-nd-4.0": "cc-by-nd-4.0",
        "cc-by-nc-nd-4.0": "cc-by-nc-nd-4.0",
        "mit-license": "mit",
        "apache-license-2.0": "apache-2.0",
        "apache-2.0-license": "apache-2.0",
        "bsd-2-clause-license": "bsd-2-clause",
        "bsd-3-clause-license": "bsd-3-clause",
        "isc-license": "isc",
        "zlib-license": "zlib",
    }
    return aliases.get(normalized, normalized)

def normalize_text(value: str) -> str:
    normalized = unicodedata.normalize("NFC", value)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    return normalized.strip()


def truncate_utf8(payload: bytes, limit: int) -> bytes:
    """Return a valid UTF-8 prefix no longer than limit bytes."""
    if limit <= 0:
        return b""
    prefix = payload[:limit]
    while prefix:
        try:
            prefix.decode("utf-8")
            return prefix
        except UnicodeDecodeError as error:
            prefix = prefix[:error.start]
    return b""


def _approved_source_map(approvals: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        row["source_id"]: row
        for row in approvals.get("approved_sources", [])
        if isinstance(row, dict) and row.get("source_id")
    }


def _write_exact_quota(
    spool: BinaryIO,
    text: str,
    remaining: int,
) -> int:
    """Write UTF-8 record plus newline separator, exactly capped at quota."""
    if remaining <= 0:
        return 0
    payload = (text + "\n").encode("utf-8")
    if len(payload) <= remaining:
        spool.write(payload)
        return len(payload)
    prefix = truncate_utf8(payload, remaining)
    spool.write(prefix)
    padding = remaining - len(prefix)
    if padding:
        spool.write(b" " * padding)
    return remaining


def _iter_jsonl(path: Path, digest=None):
    with path.open("rb") as handle:
        for line_number, line in enumerate(handle, start=1):
            if digest is not None:
                digest.update(line)
            if not line.strip():
                continue
            try:
                row = decode_json_object(line, label=f"{path}:{line_number}")
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {error}") from error
            if not isinstance(row, dict):
                raise TypeError(f"{path}:{line_number}: each JSONL row must be an object")
            yield line_number, row


def _mix_spools(
    spool_paths: dict[str, Path],
    quotas: dict[str, int],
    output_path: Path,
    block_bytes: int,
) -> None:
    """Interleave strict UTF-8 blocks without changing any source's byte quota.

    Finish a code point in the current source before switching to another:
    a block can exceed the nominal size by at most three bytes. Never read
    beyond its quota and never publish a partially written or invalid corpus.
    """
    if block_bytes < 1:
        raise ValueError("block_bytes must be positive")
    if set(spool_paths) != set(quotas) or any(quota < 0 for quota in quotas.values()):
        raise ValueError("spool paths and non-negative quotas must match")
    for source_id, path in spool_paths.items():
        actual = path.stat().st_size
        if actual != quotas[source_id]:
            raise RuntimeError(
                f"spool size mismatch for {source_id}: {actual} != {quotas[source_id]}"
            )

    written = {source_id: 0 for source_id in spool_paths}
    with tempfile.TemporaryDirectory(prefix=".agi-mix-", dir=output_path.parent) as tmp:
        staged_output = Path(tmp) / "corpus.bin"
        with ExitStack() as stack:
            handles = {
                source_id: stack.enter_context(path.open("rb"))
                for source_id, path in spool_paths.items()
            }
            output = stack.enter_context(staged_output.open("wb"))
            while True:
                active = [
                    source_id for source_id in handles
                    if written[source_id] < quotas[source_id]
                ]
                if not active:
                    break
                source_id = min(
                    active,
                    key=lambda key: (written[key] / quotas[key], key),
                )
                remaining = quotas[source_id] - written[source_id]
                count = min(block_bytes, remaining)
                handle = handles[source_id]
                chunk = handle.read(count)
                if len(chunk) != count:
                    raise RuntimeError(
                        f"spool size mismatch for {source_id}: expected {count}, got {len(chunk)}"
                    )
                # Decode each complete output block strictly. If it ends inside
                # a multibyte code point, extend it within the same source.
                # UTF-8 code points are at most four bytes long.
                for extra in range(4):
                    try:
                        chunk.decode("utf-8", errors="strict")
                        break
                    except UnicodeDecodeError as error:
                        can_extend = (
                            error.reason == "unexpected end of data"
                            and error.end == len(chunk)
                            and len(chunk) < remaining
                            and extra < 3
                        )
                        if not can_extend:
                            raise ValueError(
                                f"invalid UTF-8 in spool {source_id} at byte "
                                f"{written[source_id] + error.start}; cannot mix exact quota"
                            ) from error
                        tail = handle.read(1)
                        if len(tail) != 1:
                            raise RuntimeError(f"spool size mismatch for {source_id}")
                        chunk += tail
                output.write(chunk)
                written[source_id] += len(chunk)
            # Each byte has been consumed from exactly one source and every
            # block decoded strictly in isolation; concatenation is valid UTF-8.
            if written != quotas:
                raise RuntimeError("mixed source byte counts differ from exact quotas")
            if any(handle.read(1) for handle in handles.values()):
                raise RuntimeError("source spool grew beyond its exact quota during mixing")
        staged_output.replace(output_path)


def prepare_corpus(
    inbox: Path,
    output_path: Path,
    manifest_path: Path,
    *,
    registry_path: Path = REGISTRY,
    mixture_path: Path = MIXTURE,
    approvals_path: Path = APPROVALS,
    block_bytes: int = 64 * 1024,
    review_packet_path: Path | None = None,
) -> dict[str, Any]:
    url_policy, url_policy_sha256 = load_url_policy()
    registry, registry_digest = read_json_document(registry_path)
    mixture, mixture_digest = read_json_document(mixture_path)
    approvals, approvals_digest = read_json_document(approvals_path)
    if (
        review_packet_path is None
        and registry_path == REGISTRY
        and mixture_path == MIXTURE
        and approvals_path == APPROVALS
    ):
        review_packet_path = SOURCE_REVIEW_PACKET
    review_packet = None
    review_audit = None
    if review_packet_path is not None:
        review_packet, review_digest = read_json_document(review_packet_path)
        review_audit = validate_packet(
            registry,
            mixture,
            review_packet,
            approvals,
            registry_blob_sha1=registry_digest["git_blob_sha1"],
            mixture_blob_sha1=mixture_digest["git_blob_sha1"],
            strict_approved=True,
        )
        if review_audit["status"] != "all_active_sources_approved":
            raise ValueError(
                "source review evidence gate failed: "
                + "; ".join(review_audit["errors"] or review_audit["pending_source_ids"])
            )
    audit = validate_plan(registry, mixture, approvals, strict_approved=True)
    if audit["status"] == "failed":
        raise ValueError("invalid source plan: " + "; ".join(audit["errors"]))

    source_map = {row["source_id"]: row for row in registry["sources"]}
    allocations = {
        item["source_id"]: {
            "category": category["category"],
            "target_bytes": int(item["target_bytes"]),
        }
        for category in mixture["categories"]
        for item in category["allocations"]
    }
    approved = _approved_source_map(approvals)
    used_sources = sorted(allocations)
    if block_bytes < 1:
        raise ValueError("block_bytes must be positive")
    if not inbox.is_dir():
        raise FileNotFoundError(f"staging inbox not found: {inbox}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite existing corpus: {output_path}")

    expected_bytes = sum(item["target_bytes"] for item in allocations.values())
    input_hashes: dict[str, str] = {}
    source_stats: dict[str, dict[str, Any]] = {}
    duplicate_count = 0
    rejected_count = 0
    accepted_count = 0

    with tempfile.TemporaryDirectory(prefix="agi-corpus-", dir=output_path.parent) as tmp:
        tmp_dir = Path(tmp)
        database_path = tmp_dir / "dedup.sqlite3"
        spool_paths = {
            source_id: tmp_dir / f"{source_id}.bytes"
            for source_id in used_sources
        }
        with sqlite3.connect(database_path) as database:
            database.execute(
                "CREATE TABLE seen (digest TEXT PRIMARY KEY, source_id TEXT, document_id TEXT)"
            )
            for source_id in used_sources:
                source = source_map[source_id]
                input_path = inbox / f"{source_id}.jsonl"
                if not input_path.is_file():
                    raise FileNotFoundError(f"missing staged source input: {input_path}")
                export_report = None
                if review_audit is not None or input_path.with_suffix(input_path.suffix + ".manifest.json").exists():
                    export_report = verify_export_manifest(input_path, source, approvals)
                digest = hashlib.sha256()
                quota = allocations[source_id]["target_bytes"]
                written = 0
                rows_seen = 0
                rows_accepted = 0
                rows_rejected = 0
                rows_url_rejected = 0
                rows_duplicate = 0
                if export_report is None:
                    with input_path.open("rb") as raw_handle:
                        for raw_chunk in iter(lambda: raw_handle.read(8 * 1024 * 1024), b""):
                            digest.update(raw_chunk)
                    input_hashes[source_id] = digest.hexdigest()
                else:
                    input_hashes[source_id] = export_report["staging_sha256"]
                consumed_digest = hashlib.sha256() if export_report is not None else None

                with spool_paths[source_id].open("wb") as spool:
                    for line_number, row in _iter_jsonl(input_path, consumed_digest):
                        if written == quota and export_report is not None:
                            # Hash every byte used/read, including rows past quota.
                            continue
                        rows_seen += 1
                        if row.get("source_id") != source_id:
                            raise ValueError(
                                f"{input_path}:{line_number}: source_id must be {source_id}"
                            )
                        text = row.get("text")
                        if not isinstance(text, str):
                            rows_rejected += 1
                            rejected_count += 1
                            continue
                        normalized = normalize_text(text)
                        encoded = normalized.encode("utf-8")
                        if len(encoded) < int(mixture["data_policy"]["minimum_record_bytes"]):
                            rows_rejected += 1
                            rejected_count += 1
                            continue

                        url_ok, _url_reason, _url_host = validate_record_url(source_id, row, url_policy)
                        if not url_ok:
                            rows_rejected += 1
                            rows_url_rejected += 1
                            rejected_count += 1
                            continue

                        if source.get("record_license_required"):
                            license_id = canonical_license(row.get("license"))
                            allowed = {
                                canonical_license(value)
                                for value in source.get("allowed_record_licenses", [])
                            }
                            if not license_id or license_id not in allowed:
                                rows_rejected += 1
                                rejected_count += 1
                                continue

                        if source.get("required_domain_label"):
                            evidence = row.get("domain_label_evidence")
                            confidence = row.get("domain_label_confidence")
                            method = row.get("domain_label_method")
                            auditable_label = (
                                row.get("domain_label") == source["required_domain_label"]
                                and isinstance(method, str) and bool(method)
                                and isinstance(confidence, (int, float)) and confidence >= 0.8
                                and isinstance(evidence, list) and bool(evidence)
                            )
                            if not auditable_label:
                                rows_rejected += 1
                                rejected_count += 1
                                continue

                        record_digest = hashlib.sha256(encoded).hexdigest()
                        try:
                            database.execute(
                                "INSERT INTO seen(digest, source_id, document_id) VALUES (?, ?, ?)",
                                (record_digest, source_id, str(row.get("document_id", ""))),
                            )
                        except sqlite3.IntegrityError:
                            rows_duplicate += 1
                            duplicate_count += 1
                            continue

                        remaining = quota - written
                        if remaining <= 0:
                            break
                        consumed = _write_exact_quota(spool, normalized, remaining)
                        written += consumed
                        rows_accepted += 1
                        accepted_count += 1
                        if written == quota and export_report is None:
                            break

                if consumed_digest is not None and consumed_digest.hexdigest() != input_hashes[source_id]:
                    raise ValueError(f"{source_id} staging bytes changed after manifest verification")
                if written != quota:
                    raise RuntimeError(
                        f"{source_id} quota underfilled: wrote {written:,} / {quota:,} bytes; "
                        f"accepted rows={rows_accepted}, rejected={rows_rejected}, url_rejected={rows_url_rejected}"
                    )
                source_stats[source_id] = {
                    "category": allocations[source_id]["category"],
                    "target_bytes": quota,
                    "written_bytes": written,
                    "rows_seen": rows_seen,
                    "rows_accepted": rows_accepted,
                    "rows_rejected": rows_rejected,
                    "rows_url_rejected": rows_url_rejected,
                    "rows_duplicate": rows_duplicate,
                    "input_sha256": input_hashes[source_id],
                    "dataset_id": source["dataset_id"],
                    "revision": source["revision"],
                    "license_status": source["license_status"],
                    "approval_id": approved[source_id]["approval_id"],
                }
                if export_report is not None:
                    source_stats[source_id]["export_verification"] = export_report
                if review_audit is not None:
                    source_stats[source_id].update({
                        "approval_evidence_snapshot_sha256": approved[source_id]["evidence_snapshot_sha256"],
                        "approval_evidence_snapshot_uri": approved[source_id]["evidence_snapshot_uri"],
                        "source_card_url": approved[source_id]["source_card_url"],
                        "license_terms_url": approved[source_id]["license_terms_url"],
                    })
            database.commit()

        _mix_spools(spool_paths, {key: value["target_bytes"] for key, value in allocations.items()},
                    output_path, block_bytes)

    final_size = output_path.stat().st_size
    if final_size != expected_bytes:
        output_path.unlink(missing_ok=True)
        raise RuntimeError(f"final corpus size {final_size} != target {expected_bytes}")
    final_digest = hashlib.sha256()
    with output_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            final_digest.update(chunk)

    manifest = {
        "manifest_version": "agi-corpus-release-v1",
        "status": "prepared",
        "corpus_path_label": output_path.name,
        "target_bytes": expected_bytes,
        "actual_bytes": final_size,
        "unit": "utf8_byte_tokens",
        "encoding": "UTF-8",
        "sha256": final_digest.hexdigest(),
        "mixture_version": mixture["schema_version"],
        "source_registry_version": registry["schema_version"],
        "source_url_policy_version": url_policy["policy_version"],
        "source_url_policy_sha256": url_policy_sha256,
        "split_policy": mixture["data_policy"]["global_split"],
        "deduplication": mixture["data_policy"]["deduplication"],
        "source_approvals": sorted(
            approved[source_id]["approval_id"] for source_id in used_sources
        ),
        "accepted_records": accepted_count,
        "rejected_records": rejected_count,
        "duplicate_records": duplicate_count,
        "source_stats": source_stats,
    }
    if review_audit is not None and review_packet_path is not None:
        manifest["source_registry_sha256"] = registry_digest["sha256"]
        manifest["mixture_sha256"] = mixture_digest["sha256"]
        manifest["source_approvals_sha256"] = approvals_digest["sha256"]
        manifest["source_review_packet_sha256"] = review_digest["sha256"]
        manifest["source_review_packet_git_blob_sha1"] = review_digest["git_blob_sha1"]
        manifest["source_review_audit_schema"] = review_audit["schema_version"]
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inbox", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--review-packet", type=Path, default=SOURCE_REVIEW_PACKET)
    parser.add_argument("--block-bytes", type=int, default=64 * 1024)
    args = parser.parse_args()
    manifest = prepare_corpus(
        args.inbox, args.output, args.manifest, block_bytes=args.block_bytes,
        review_packet_path=args.review_packet,
    )
    print(json.dumps({
        "status": manifest["status"],
        "bytes": manifest["actual_bytes"],
        "sha256": manifest["sha256"],
        "accepted_records": manifest["accepted_records"],
        "rejected_records": manifest["rejected_records"],
        "duplicate_records": manifest["duplicate_records"],
        "manifest": str(args.manifest),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
