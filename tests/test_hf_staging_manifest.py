"""Every upstream row and approval in this file is a synthetic fixture."""
import copy
import hashlib
import json
from unittest.mock import patch

import pytest

from scripts import export_hf_dataset as ex
from scripts.verify_hf_staging import verify_export_manifest
from test_hf_config_coverage import APPROVALS, ELIGIBLE, SOURCE, raw


@pytest.fixture
def staged(tmp_path):
    output=tmp_path/"fixture-multi.jsonl"
    plan=tmp_path/"plan.json"
    plan.write_text(json.dumps(dict(
        schema_version=ex.CONFIG_PLAN_SCHEMA,source_id=SOURCE["source_id"],
        dataset_id=SOURCE["dataset_id"],revision=SOURCE["revision"],split=SOURCE["split"],
        configs=[dict(config="aau_Latn",max_records=2,max_scanned_records=3,max_text_bytes=10),
                 dict(config="aai_Latn",max_records=1,max_scanned_records=2)])),encoding="utf-8")
    with patch.object(ex,"get_resolved_multilingual_configs",return_value=ELIGIBLE), patch.object(
            ex,"iter_dataset_records",side_effect=lambda *_: iter([raw("a","中"),raw("b","abc"),raw("c","x")])):
        result=ex.export_source(SOURCE,output,approvals=APPROVALS,max_records=3,config_plan_path=plan)
    return output,result


def write_manifest(output, obj):
    output.with_suffix(".jsonl.manifest.json").write_text(json.dumps(obj),encoding="utf-8")


def test_valid_offline_coverage(staged):
    output,result=staged
    # Verify must never ask a live resolver or stream.
    with patch.object(ex,"get_resolved_multilingual_configs",side_effect=AssertionError), patch.object(
            ex,"iter_dataset_records",side_effect=AssertionError):
        report=verify_export_manifest(output,SOURCE,APPROVALS)
    assert report["exported_records"]==3
    assert report["exported_text_bytes"]==9
    assert report["config_coverage"]==result["config_coverage"]
    assert report["staging_sha256"]==hashlib.sha256(output.read_bytes()).hexdigest()


@pytest.mark.parametrize("mutation",["wrong_pin","missing_version","wrong_approval","false_coverage","negative_count",
                                    "wrong_count","false_stop","plan_bytes","plan_limits","excluded","bool_count",
                                    "global_cap","wrong_path","duplicate_keys"])
def test_manifest_mutations_rejected(staged,mutation):
    output,result=staged
    m=copy.deepcopy(result)
    if mutation=="wrong_pin":m["revision"]="b"*40
    elif mutation=="missing_version":m.pop("manifest_version")
    elif mutation=="wrong_approval":m["approval_binding"]["approval_id"]="stale"
    elif mutation=="false_coverage":m["config_coverage"]["with_exported_records"]=3
    elif mutation=="negative_count":m["config_statistics"][0]["skipped_records"]=-1
    elif mutation=="wrong_count":m["config_statistics"][0]["exported_text_bytes"]=7;m["exported_text_bytes"]=10
    elif mutation=="false_stop":m["config_statistics"][0]["status"]="config_byte_limit"
    elif mutation=="plan_bytes":m["config_plan_document_utf8"]+=" "
    elif mutation=="plan_limits":m["config_limits"][0]["max_records"]=9
    elif mutation=="excluded":m["resolved_configs"].append("cmn_Hani")
    elif mutation=="bool_count":m["config_coverage"]["selected"]=True
    elif mutation=="global_cap":m["max_records"]=2
    elif mutation=="wrong_path":m["staging_path"]="../other"
    elif mutation=="duplicate_keys":
        sidecar=output.with_suffix(".jsonl.manifest.json")
        sidecar.write_text('{"manifest_version":"forged",'+json.dumps(m)[1:])
        with pytest.raises(ValueError,match="duplicate JSON key"):verify_export_manifest(output,SOURCE,APPROVALS)
        return
    write_manifest(output,m)
    with pytest.raises((ValueError,PermissionError)):verify_export_manifest(output,SOURCE,APPROVALS)


@pytest.mark.parametrize("mutation",["raw_hash","wrong_row_pin","unknown_config","wrong_config_order","wrong_row_count",
                                    "blank_line","duplicate_key","nan"])
def test_row_mutations_rejected_even_if_attacker_rehashes(staged,mutation):
    output,m=staged
    rows=[json.loads(line) for line in output.read_bytes().splitlines()]
    if mutation=="raw_hash":
        output.write_bytes(output.read_bytes()+b" ")
    elif mutation=="blank_line":
        output.write_bytes(output.read_bytes()+b"\n")
    elif mutation=="duplicate_key":
        output.write_bytes(b'{"source_id":"forged",'+output.read_bytes()[1:])
    elif mutation=="nan":
        output.write_bytes(b'{"bad":NaN,'+output.read_bytes()[1:])
    else:
        if mutation=="wrong_row_pin":rows[0]["source_provenance"]["revision"]="b"*40
        elif mutation=="unknown_config":rows[0]["source_provenance"]["config"]="zzz"
        elif mutation=="wrong_config_order":rows.reverse()
        elif mutation=="wrong_row_count":rows.pop()
        output.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows))
    if mutation!="raw_hash":
        m["staging_sha256"]=hashlib.sha256(output.read_bytes()).hexdigest()
        write_manifest(output,m)
    with pytest.raises(ValueError):verify_export_manifest(output,SOURCE,APPROVALS)


def test_changed_or_revoked_approval(staged):
    output,_=staged
    for field,val in [("reviewer","other"),("decision","revoked"),("record_license_basis","new")]:
        approval=copy.deepcopy(APPROVALS);approval["approved_sources"][0][field]=val
        with pytest.raises((ValueError,PermissionError)):verify_export_manifest(output,SOURCE,approval)


def test_pinned_inventory_and_embedded_plan_offline(tmp_path):
    inventory=ex.PINNED_FINEWEB2_INVENTORY[2]
    names=json.loads(inventory.read_text())["multilingual_selected_configs"]
    source=dict(SOURCE,dataset_id=ex.PINNED_FINEWEB2_INVENTORY[0],revision=ex.PINNED_FINEWEB2_INVENTORY[1])
    approval=copy.deepcopy(APPROVALS)
    approval["approved_sources"][0].update(dataset_id=source["dataset_id"],revision=source["revision"])
    path=tmp_path/"pinned.jsonl"
    plan=tmp_path/"plan.json"
    plan.write_text(json.dumps(dict(schema_version=ex.CONFIG_PLAN_SCHEMA,source_id=source["source_id"],
                        dataset_id=source["dataset_id"],revision=source["revision"],split="train",
                        configs=[dict(config=names[-1],max_records=1,max_scanned_records=1)])))
    with patch.object(ex,"get_resolved_multilingual_configs",return_value=names),patch.object(
            ex,"iter_dataset_records",return_value=iter([raw("synthetic","字")])):
        m=ex.export_source(source,path,approvals=approval,config_plan_path=plan)
    assert verify_export_manifest(path,source,approval)["config_coverage"] == {
        "eligible":1868,"selected":1,"started":1,"with_exported_records":1}
    # Even a re-fingerprinted altered inventory may not replace the repo pin.
    from scripts.corpus_provenance import parse_json_document
    altered=json.loads(m["config_inventory_document_utf8"])
    altered["note"]="forged metadata"
    m["config_inventory_document_utf8"]=json.dumps(altered)
    _,m["config_inventory_fingerprints"]=parse_json_document(m["config_inventory_document_utf8"].encode())
    write_manifest(path,m)
    with pytest.raises(ValueError,match="pinned inventory differs"):
        verify_export_manifest(path,source,approval)
