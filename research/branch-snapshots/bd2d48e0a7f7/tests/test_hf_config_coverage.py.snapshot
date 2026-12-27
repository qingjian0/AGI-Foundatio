"""No dataset downloads: all exporter tests fake upstream streams and approvals."""
import copy
import hashlib
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import export_hf_dataset as ex


SOURCE = dict(source_id="fixture-multi", dataset_id="example/fixture",
              revision="a"*40, config=ex.MULTILINGUAL_SELECTOR, split="train",
              access_status="public", dataset_license="fixture-only")
APPROVALS = dict(approved_sources=[dict(source_id=SOURCE["source_id"],
                decision="approved", approval_id="fixture-only", reviewer="fixture",
                reviewed_at="2026-12-24", license_basis="synthetic test only",
                permitted_use="synthetic test only", dataset_id=SOURCE["dataset_id"],
                revision=SOURCE["revision"], config=SOURCE["config"], split=SOURCE["split"])])
ELIGIBLE = ["aai_Latn", "aak_Latn", "aau_Latn"]


def raw(id, text="abc", **kw):
    return dict(id=id, text=text, url="https://example.com/fixture",
                language="aai", language_score=.9, **kw)


class TestCoverage(unittest.TestCase):
    def setUp(self):
        d=tempfile.TemporaryDirectory();self.addCleanup(d.cleanup)
        self.root=Path(d.name);self.output=self.root/"out"/"fixture.jsonl"
        self.calls=[];self.pulls=[];self.closed=[]
        self.data={c:[raw(f"{c}-{i}") for i in range(12)] for c in ELIGIBLE}
        def stream(dataset_id, revision, config, split):
            self.calls.append((dataset_id,revision,config,split))
            try:
                for r in self.data[config]:
                    self.pulls.append((config,r["id"]))
                    yield r
            finally:
                self.closed.append(config)
        p=patch.object(ex,"get_resolved_multilingual_configs",return_value=ELIGIBLE);self.resolve=p.start();self.addCleanup(p.stop)
        q=patch.object(ex,"iter_dataset_records",side_effect=stream);self.stream=q.start();self.addCleanup(q.stop)

    def plan(self, configs=None, **changes):
        data=dict(schema_version=ex.CONFIG_PLAN_SCHEMA, source_id=SOURCE["source_id"],
                  dataset_id=SOURCE["dataset_id"], revision=SOURCE["revision"],split=SOURCE["split"],
                  configs=configs if configs is not None else [
                    dict(config="aau_Latn",max_records=2,max_scanned_records=3),
                    dict(config="aai_Latn",max_records=2,max_scanned_records=4),
                  ])
        data.update(changes);p=self.root/"plan.json";p.write_text(json.dumps(data),encoding="utf-8");return p

    def run_export(self, **kw):
        return ex.export_source(SOURCE,self.output,approvals=APPROVALS,**kw)

    def rows(self):
        return [json.loads(line) for line in self.output.read_bytes().splitlines()]

    def test_no_approval_means_no_resolution_stream_or_output(self):
        with self.assertRaises(PermissionError):
            ex.export_source(SOURCE,self.output,approvals={"approved_sources":[]},config_plan_path=self.root/"missing")
        self.resolve.assert_not_called();self.stream.assert_not_called();self.assertFalse(self.output.parent.exists())

    def test_stale_duplicate_and_record_license_approval_denied(self):
        for field,value in (("revision","b"*40),("config","aai_Latn"),("split","test"),("dataset_id","example/changed")):
            approval=copy.deepcopy(APPROVALS);approval["approved_sources"][0][field]=value
            with self.subTest(field=field):
                with self.assertRaises(PermissionError):
                    ex.export_source(SOURCE,self.output,approvals=approval)
        approval=copy.deepcopy(APPROVALS);approval["approved_sources"].append(approval["approved_sources"][0])
        with self.assertRaises(PermissionError):
            ex.export_source(SOURCE,self.output,approvals=approval)
        with self.assertRaises(PermissionError):
            ex.export_source(dict(SOURCE,record_license_required=True),self.output,approvals=APPROVALS)
        self.resolve.assert_not_called();self.stream.assert_not_called()
        self.assertFalse(self.output.parent.exists())

    def test_default_global_cap_reports_actual_not_claimed_coverage(self):
        result=self.run_export(max_records=3)
        self.assertEqual(result["resolved_configs"],ELIGIBLE)
        self.assertEqual(result["config_coverage"],dict(eligible=3,selected=3,started=1,with_exported_records=1))
        self.assertEqual(len(self.pulls),3);self.assertEqual(self.closed,["aai_Latn"])
        self.assertEqual([x["status"]for x in result["config_statistics"]],["global_limit","global_limit_not_started","global_limit_not_started"])
        self.assertTrue(all(x["source_provenance"]["config"]=="aai_Latn" for x in self.rows()))
        self.assertEqual(result["staging_sha256"],hashlib.sha256(self.output.read_bytes()).hexdigest())
        self.assertEqual(result,json.loads(self.output.with_suffix(".jsonl.manifest.json").read_text()))

    def test_plan_order_limits_and_provenance(self):
        p=self.plan();result=self.run_export(max_records=4,config_plan_path=p)
        self.assertEqual([x[2]for x in self.calls],["aau_Latn","aai_Latn"])
        self.assertEqual(len(self.pulls),4);self.assertEqual(self.closed,["aau_Latn","aai_Latn"])
        self.assertEqual(result["config_coverage"],dict(eligible=3,selected=2,started=2,with_exported_records=2))
        self.assertEqual([r["source_provenance"]["config"]for r in self.rows()],["aau_Latn"]*2+["aai_Latn"]*2)
        self.assertEqual(result["config_plan_fingerprints"]["sha256"],hashlib.sha256(p.read_bytes()).hexdigest())
        for row in self.rows():
            self.assertEqual(row["source_provenance"]["dataset_id"],SOURCE["dataset_id"])
            self.assertEqual(row["source_provenance"]["revision"],SOURCE["revision"])
            self.assertEqual(row["source_provenance"]["split"],"train")

    def test_raw_scan_and_utf8_cap_without_truncating_document(self):
        p=self.plan([dict(config="aai_Latn",max_records=2,max_scanned_records=5,max_text_bytes=6),
                     dict(config="aak_Latn",max_records=2,max_scanned_records=3)])
        a=raw("long","中文汉字");b=raw("small","中",language_script="Hani",dump="CC-fixture",date="2026",file_path="fixture.warc",minhash_cluster_size=0,wordlist_ratio=0)
        c=raw("bad","bad");c["language_score"]=float("nan")
        d=raw("missing","bad");del d["language_score"]
        e=raw("wrong","bad");e["language"]="zzz"
        self.data["aai_Latn"]=[a,b,c,d,e,raw("unread","中")]
        self.data["aak_Latn"]=[raw("x",""),raw("y","  "),raw("z","ok")]
        result=self.run_export(config_plan_path=p,expected_language="aai",min_language_score=.5)
        self.assertEqual(result["scanned_records"],8);self.assertEqual(result["exported_records"],2);self.assertEqual(result["skipped_records"],6)
        self.assertEqual(result["exported_text_bytes"],5)
        stats=result["config_statistics"]
        self.assertEqual([x["status"]for x in stats],["config_scan_limit","config_scan_limit"])
        self.assertEqual(stats[0]["skipped_score"],2);self.assertEqual(stats[0]["skipped_language"],1);self.assertEqual(stats[0]["skipped_byte_cap"],1)
        self.assertEqual(stats[1]["skipped_empty"],2)
        self.assertNotIn(("aai_Latn","unread"),self.pulls)
        self.assertEqual([x["text"]for x in self.rows()],["中","ok"])
        self.assertEqual(self.rows()[0]["upstream_metadata"]["language_script"],"Hani")
        self.assertEqual(self.rows()[0]["upstream_metadata"]["minhash_cluster_size"],0)
        self.assertEqual(self.rows()[0]["upstream_metadata"]["wordlist_ratio"],0)

    def test_exact_byte_cap_stops_before_extra_pull(self):
        p=self.plan([dict(config="aai_Latn",max_records=5,max_scanned_records=5,max_text_bytes=6)])
        result=self.run_export(config_plan_path=p)
        self.assertEqual(len(self.pulls),2);self.assertEqual(result["config_statistics"][0]["status"],"config_byte_limit")
        self.assertEqual(result["exported_text_bytes"],6)

    def test_plan_global_cap_rejected_before_row_access(self):
        with self.assertRaisesRegex(ValueError,"cannot cover"):
            self.run_export(max_records=3,config_plan_path=self.plan())
        self.stream.assert_not_called();self.assertFalse(self.output.exists())

    def test_wrong_identity_duplicate_excluded_and_boolean_caps(self):
        base=dict(config="aai_Latn",max_records=2,max_scanned_records=2)
        for change in (dict(revision="b"*40),dict(source_id="wrong"),dict(dataset_id="wrong"),
                       dict(split="test"),dict(schema_version="wrong")):
            with self.subTest(change=change):
                with self.assertRaises(ValueError):self.run_export(config_plan_path=self.plan(**change))
        for entries in ([],[base,base],[dict(base,config="cmn_Hani")],
                        [dict(base,config="aai_Latn_removed")],
                        [dict(base,max_records=True)],[dict(base,max_scanned_records=1)],
                        [dict(base,max_text_bytes=0)],[dict(base,max_scanned_records=None)]):
            with self.subTest(entries=entries):
                with self.assertRaises(ValueError):self.run_export(config_plan_path=self.plan(entries))
        self.stream.assert_not_called()

    def test_duplicate_json_keys_rejected(self):
        p=self.root/"plan.json";p.write_text('{"revision":"a","revision":"b"}')
        with self.assertRaisesRegex(ValueError,"duplicate JSON key"):self.run_export(config_plan_path=p)
        self.stream.assert_not_called()

    def test_no_overwrite_or_partial_files(self):
        self.output.parent.mkdir();m=self.output.with_suffix(".jsonl.manifest.json");m.write_text("keep")
        with self.assertRaises(FileExistsError):self.run_export()
        self.resolve.assert_not_called();self.assertEqual(m.read_text(),"keep")
        m.unlink()
        def bad(*a,**kw):
            yield raw("first")
            raise RuntimeError("fixture failure")
        with patch.object(ex,"iter_dataset_records",side_effect=bad):
            with self.assertRaisesRegex(RuntimeError,"fixture failure"):self.run_export()
        self.assertFalse(self.output.exists());self.assertFalse(m.exists())

    def test_existing_single_config_preserved(self):
        source=dict(SOURCE,config="aai_Latn")
        approvals=copy.deepcopy(APPROVALS);approvals["approved_sources"][0]["config"]="aai_Latn"
        r=ex.export_source(source,self.output,approvals=approvals,max_records=1)
        self.resolve.assert_not_called();self.assertEqual(r["resolved_configs"],None)
        self.assertEqual(self.rows()[0]["source_provenance"]["config"],"aai_Latn")

    def test_record_license_and_uncertain_language_are_not_upgraded(self):
        src=dict(SOURCE,record_license_required=True)
        row=ex.normalize_export_record(raw("x"),src)
        self.assertIsNone(row["license"])
        r=raw("x");r["language_score"]=0
        self.assertEqual(ex.normalize_export_record(r,src)["upstream_metadata"]["language_score"],0)

    def test_pinned_inventory_mismatch_fails_before_streaming(self):
        path=Path(__file__).resolve().parents[1]/"corpus/metadata/fineweb2-af9c133-config-inventory.json"
        metadata=json.loads(path.read_text())
        source=dict(SOURCE,dataset_id=metadata["dataset_id"],revision=metadata["revision"])
        approvals=copy.deepcopy(APPROVALS)
        approvals["approved_sources"][0].update(dataset_id=source["dataset_id"],revision=source["revision"])
        # Default known inventory is mandatory for the known pinned selector.
        with self.assertRaisesRegex(ValueError,"differs from live resolver"):
            ex.export_source(source,self.output,approvals=approvals)
        self.stream.assert_not_called();self.assertFalse(self.output.exists())
        self.resolve.return_value=metadata["multilingual_selected_configs"]
        # No actual upstream read: only fixture selected config is streamed.
        self.data={metadata["multilingual_selected_configs"][0]:[raw("one")]}
        r=ex.export_source(source,self.output,approvals=approvals,max_records=1)
        self.assertEqual(r["config_inventory_fingerprints"]["sha256"],hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertEqual(r["config_coverage"]["eligible"],1868)
        self.assertEqual(r["config_coverage"]["with_exported_records"],1)

    def test_all_advertised_multilingual_configs_bounded_fixture(self):
        path=Path(__file__).resolve().parents[1]/"corpus/metadata/fineweb2-af9c133-config-inventory.json"
        names=json.loads(path.read_text())["multilingual_selected_configs"]
        entries=[dict(config=n,max_records=2,max_scanned_records=3) for n in names]
        p=self.plan(entries)
        self.resolve.return_value=names
        pulls=[]
        def stream(dataset_id, revision, name, split):
            for i in range(100):
                pulls.append((name,i))
                yield raw(f"{name}-{i}","" if i==0 else "字")
        self.stream.side_effect=stream
        r=self.run_export(max_records=3736,config_plan_path=p)
        self.assertEqual(r["config_coverage"],dict(eligible=1868,selected=1868,started=1868,with_exported_records=1868))
        self.assertEqual(r["exported_records"],3736)
        self.assertEqual(r["scanned_records"],5604)
        self.assertEqual(r["skipped_records"],1868)
        self.assertEqual(r["exported_text_bytes"],3736*3)
        self.assertEqual(len(pulls),5604)
        self.assertTrue(all(i<=2 for _,i in pulls))
        self.assertEqual(len(self.rows()),3736)
        from scripts.verify_hf_staging import verify_export_manifest
        verified=verify_export_manifest(self.output,SOURCE,APPROVALS)
        self.assertEqual(verified["config_coverage"],r["config_coverage"])
        self.assertEqual(verified["exported_text_bytes"],11208)

    def test_exact_metadata_inventory_and_selector(self):
        path=Path(__file__).resolve().parents[1]/"corpus/metadata/fineweb2-af9c133-config-inventory.json"
        obj=json.loads(path.read_text());names=obj["advertised_configs"]
        self.assertEqual(len(names),1870);self.assertEqual(len(set(names)),1870)
        self.assertEqual(ex.resolve_multilingual_configs(names),obj["multilingual_selected_configs"])
        self.assertEqual(len(obj["multilingual_selected_configs"]),1868)
        self.assertEqual(obj["excluded_configs"],["cmn_Hani","yue_Hani"])
        self.assertEqual(obj["directory_count"],3783);self.assertEqual(obj["removed_directory_count"],1870)
        self.assertEqual(len(obj["unadvertised_nonremoved_dirs"]),43);self.assertEqual(obj["advertised_missing_directory"],[])
        self.assertFalse(obj["source_approval"]);self.assertEqual(obj["raw_records_read"],0)
        self.assertEqual(ex.resolve_multilingual_configs(["aai_Latn","aai_Latn_removed","eng_Latn","zho_Hani","cmn_Hani","yue_Hani"]),["aai_Latn"])
        with self.assertRaises(ValueError):ex.resolve_multilingual_configs(["aai_Latn","aai_Latn"])
if __name__=="__main__":unittest.main()
