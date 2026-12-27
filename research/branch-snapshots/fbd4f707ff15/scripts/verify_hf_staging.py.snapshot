"""Offline verification of export-sidecar identity, approved pin and staged bytes.

A sidecar is an integrity/coverage claim, not a signature or independent proof
of upstream origin/rights. Never contacts Hugging Face or approves a source.
"""
from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path
from typing import Any

try:
    from scripts.corpus_provenance import decode_json_object, parse_json_document, read_json_document
    from scripts import export_hf_dataset as exporter
except ModuleNotFoundError:
    from corpus_provenance import decode_json_object, parse_json_document, read_json_document
    import export_hf_dataset as exporter

COUNTS = ("scanned_records", "exported_records", "exported_text_bytes", "skipped_records")
SKIPS = ("skipped_language", "skipped_score", "skipped_empty", "skipped_byte_cap")


def _nonnegative(value: Any, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"invalid integer {name}")
    return value


def _embedded(manifest, name):
    doc = manifest.get(name+"_document_utf8")
    digest = manifest.get(name+"_fingerprints")
    if doc is None and digest is None:
        return None, None
    if not isinstance(doc, str):
        raise ValueError(f"{name} exact document is missing")
    parsed, actual = parse_json_document(doc.encode("utf-8"), label=name)
    if digest != actual:
        raise ValueError(f"{name} fingerprint differs")
    return parsed, actual


def verify_export_manifest(path: Path, source: dict, approvals: dict) -> dict:
    """Validate the entire JSONL, including rows past any eventual assembly quota."""
    sidecar = path.with_suffix(path.suffix + ".manifest.json")
    m, fingerprint = read_json_document(sidecar)
    expected = dict(
        manifest_version=exporter.EXPORT_MANIFEST_VERSION,
        source_id=source["source_id"], dataset_id=source["dataset_id"],
        revision=source["revision"], config_selector=source.get("config"),
        split=source.get("split", "train"), staging_path=path.name,
        manifest_path=sidecar.name, approval_required=True,
        approval_binding=exporter.approval_binding(source, approvals),
    )
    for k,v in expected.items():
        if m.get(k)!=v:
            raise ValueError(f"staging manifest {k} does not match current source/approval")
    if m["approval_required"] is not True:
        raise ValueError("approval required")
    selector=source.get("config")
    multi=selector==exporter.MULTILINGUAL_SELECTOR
    inventory, inventory_hash=_embedded(m,"config_inventory")
    plan, plan_hash=_embedded(m,"config_plan")
    if multi:
        eligible=m.get("resolved_configs")
        if not isinstance(eligible,list) or not eligible or eligible!=exporter.resolve_multilingual_configs(eligible):
            raise ValueError("invalid resolved multilingual configs")
        if (source["dataset_id"],source["revision"])==exporter.PINNED_FINEWEB2_INVENTORY[:2]:
            _, pinned_hash=read_json_document(exporter.PINNED_FINEWEB2_INVENTORY[2])
            if inventory_hash!=pinned_hash:
                raise ValueError("pinned inventory differs or missing")
        if inventory is not None:
            exporter.validate_config_inventory_document(inventory,source,eligible)
        if plan is not None:
            limits=exporter.validate_config_plan_document(plan,source,eligible)
        else:
            limits=[dict(config=n,max_records=None,max_scanned_records=None,max_text_bytes=None) for n in eligible]
    else:
        if m.get("resolved_configs") is not None or inventory is not None or plan is not None:
            raise ValueError("unexpected multilingual evidence on one-config export")
        eligible=[selector or "default"]
        limits=[dict(config=n,max_records=None,max_scanned_records=None,max_text_bytes=None) for n in eligible]
    selected=[r["config"] for r in limits]
    if m.get("config_limits")!=limits or m.get("selected_configs")!=selected:
        raise ValueError("config selection/limits differ from verified plan")
    maximum=_nonnegative(m.get("max_records"),"max_records")
    if plan is not None and maximum and maximum<sum(r["max_records"] for r in limits):
        raise ValueError("global limit cannot cover verified config plan")
    stats=m.get("config_statistics")
    if not isinstance(stats,list) or len(stats)!=len(selected):
        raise ValueError("config statistics missing")
    overall=Counter()
    number_started=number_nonempty=0
    for row,limit in zip(stats,limits,strict=True):
        if not isinstance(row,dict) or row.get("config")!=limit["config"]:
            raise ValueError("config statistics order differs")
        for k in COUNTS+SKIPS:
            _nonnegative(row.get(k),k)
        if row["scanned_records"]!=row["exported_records"]+row["skipped_records"] or row["skipped_records"]!=sum(row[k] for k in SKIPS):
            raise ValueError("config scan/skip arithmetic differs")
        for key,cap in (("exported_records","max_records"),("scanned_records","max_scanned_records"),("exported_text_bytes","max_text_bytes")):
            if limit[cap] is not None and row[key]>limit[cap]:
                raise ValueError("config cap exceeded")
        status=row.get("status")
        if status not in ("exhausted","global_limit","global_limit_not_started","config_record_limit","config_scan_limit","config_byte_limit"):
            raise ValueError("invalid config stop status")
        if status=="global_limit_not_started":
            if any(row[k] for k in COUNTS+SKIPS) or not maximum or overall["exported_records"]!=maximum:
                raise ValueError("invalid not-started coverage")
        else:
            number_started+=1
            if maximum and overall["exported_records"]>=maximum:
                raise ValueError("config started after global cap")
        if status=="global_limit" and (not maximum or overall["exported_records"]+row["exported_records"]!=maximum):
            raise ValueError("global stop status does not match cap")
        for stop,field,cap in (("config_record_limit","exported_records","max_records"),("config_scan_limit","scanned_records","max_scanned_records"),("config_byte_limit","exported_text_bytes","max_text_bytes")):
            if status==stop and (limit[cap] is None or row[field]!=limit[cap]):
                raise ValueError("config stop status does not match cap")
        number_nonempty+=row["exported_records"]>0
        overall.update({k:row[k] for k in COUNTS})
    if maximum and overall["exported_records"]>maximum:
        raise ValueError("global record cap exceeded")
    for k in COUNTS:
        if _nonnegative(m.get(k),k)!=overall[k]:
            raise ValueError("global config totals differ")
    actual_coverage=dict(eligible=len(eligible),selected=len(selected),started=number_started,with_exported_records=number_nonempty)
    coverage=m.get("config_coverage")
    if not isinstance(coverage,dict) or any(_nonnegative(coverage.get(k),k)!=v for k,v in actual_coverage.items()) or set(coverage)!=set(actual_coverage):
        raise ValueError("config coverage differs")

    order={n:i for i,n in enumerate(selected)}
    counts=Counter(); sizes=Counter(); digest=hashlib.sha256(); last=-1
    with path.open("rb") as f:
        for raw in f:
            digest.update(raw)
            if not raw.strip():
                raise ValueError("blank staging row")
            row=decode_json_object(raw,label="staging row")
            if row.get("source_id")!=source["source_id"]:
                raise ValueError("row source_id differs")
            provenance=row.get("source_provenance")
            if not isinstance(provenance,dict):
                raise ValueError("row provenance missing")
            name=provenance.get("config")
            expect=dict(dataset_id=source["dataset_id"],revision=source["revision"],config=name,split=source.get("split","train"))
            if not isinstance(name,str) or name not in order or provenance!=expect:
                raise ValueError("row provenance differs from pinned source/config")
            if order[name]<last:
                raise ValueError("row config order differs")
            last=order[name]
            text=row.get("text")
            if not isinstance(text,str) or not text.strip():
                raise ValueError("invalid staged text")
            counts[name]+=1; sizes[name]+=len(text.encode("utf-8"))
    if digest.hexdigest()!=m.get("staging_sha256"):
        raise ValueError("staged SHA-256 differs")
    for row in stats:
        n=row["config"]
        if counts[n]!=row["exported_records"] or sizes[n]!=row["exported_text_bytes"]:
            raise ValueError("actual staged row/byte counts differ from config statistics")
    return dict(manifest_version=exporter.EXPORT_MANIFEST_VERSION,
                manifest_sha256=fingerprint["sha256"], staging_sha256=digest.hexdigest(),
                approval_binding=expected["approval_binding"],
                config_coverage=actual_coverage, exported_records=overall["exported_records"],
                exported_text_bytes=overall["exported_text_bytes"],
                config_inventory_fingerprints=inventory_hash, config_plan_fingerprints=plan_hash)
