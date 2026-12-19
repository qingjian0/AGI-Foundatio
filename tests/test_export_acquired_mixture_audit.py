from __future__ import annotations

import csv
import json

import pytest

from scripts.export_acquired_mixture_audit import export_packets

def row(doc, stratum):
    return {"document_id":doc,"title":f"Title {doc}","text":f"Text {doc}",
      "source":{"source_id":"example/source","config":"default","dataset_revision":"a"*40,"source_url":"https://example.com"},
      "content_sha256":"b"*64,"primary_category":"en-general","audit_stratum":stratum,
      "audit_stratum_population":100,"audit_sampling_weight":50.0}

def write_sample(path, rows):
    with path.open("w",encoding="utf-8") as f:
        for item in rows: f.write(json.dumps(item)+"\n")

def test_export_preserves_rows_and_stratifies_double_review(tmp_path):
    sample=tmp_path/"sample.jsonl"; out=tmp_path/"packets"
    write_sample(sample,[row("1","a"),row("2","a"),row("3","b"),row("4","b")])
    report=export_packets(sample,out,double_review_fraction=.5,seed=7)
    with (out/"reviewer-a-600.csv").open(encoding="utf-8-sig",newline="") as f: primary=list(csv.DictReader(f))
    with (out/"reviewer-b-double-review.csv").open(encoding="utf-8-sig",newline="") as f: second=list(csv.DictReader(f))
    assert len(primary)==4 and len(second)==2
    assert {r["文档ID"] for r in second}<={r["文档ID"] for r in primary}
    assert all(r["人工类别"]=="" and r["正文"] for r in primary)
    assert report["strata_count"]==2 and report["reviewer_b_records"]==2
    assert (out/"review-packet-manifest.json").is_file()

def test_export_double_review_is_deterministic(tmp_path):
    sample=tmp_path/"sample.jsonl"; write_sample(sample,[row(str(i),"a") for i in range(10)])
    export_packets(sample,tmp_path/"a",seed=9); export_packets(sample,tmp_path/"b",seed=9)
    assert (tmp_path/"a/reviewer-b-double-review.csv").read_bytes()==(tmp_path/"b/reviewer-b-double-review.csv").read_bytes()

def test_duplicate_document_ids_fail(tmp_path):
    sample=tmp_path/"sample.jsonl"; item=row("dup","a"); write_sample(sample,[item,item])
    with pytest.raises(ValueError,match="duplicate document_id"): export_packets(sample,tmp_path/"out")

def test_invalid_fraction_fails(tmp_path):
    sample=tmp_path/"sample.jsonl"; write_sample(sample,[row("1","a")])
    with pytest.raises(ValueError,match="double_review_fraction"): export_packets(sample,tmp_path/"out",double_review_fraction=0)
