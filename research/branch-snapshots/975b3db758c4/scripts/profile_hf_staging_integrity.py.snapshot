"""Synthetic offline streaming profile; no real source approval or data access."""
import hashlib
import json
import resource
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

from scripts import export_hf_dataset as exporter
from scripts.verify_hf_staging import verify_export_manifest

ROOT=Path(__file__).resolve().parents[1]


def main():
    source=next(x for x in json.loads((ROOT/"corpus/source-registry-v1.json").read_text())["sources"]
                if x["source_id"]=="fineweb2_multilingual_other")
    names=json.loads(exporter.PINNED_FINEWEB2_INVENTORY[2].read_text())["multilingual_selected_configs"]
    selected=names[::max(1,len(names)//8)][:8]
    per=12_500
    # Fixture approval is built in memory and never written to a real approval manifest.
    approvals={"approved_sources":[dict(source_id=source["source_id"],dataset_id=source["dataset_id"],
                           revision=source["revision"],config=source["config"],split=source["split"],
                           approval_id="SYNTHETIC-ONLY",reviewer="fixture",reviewed_at="fixture",
                           decision="approved",license_basis="synthetic fixture",
                           permitted_use="synthetic fixture")]}
    pulls=0
    def fixture(_dataset,_revision,name,_split):
        nonlocal pulls
        for i in range(per):
            pulls+=1
            yield {"id":f"{name}-{i}","text":"字"*80+f" {i:08d}", "language":"fixture",
                   "language_score":1.,"url":"https://example.com/fixture"}
    with tempfile.TemporaryDirectory(prefix="staging-fixture-") as stem:
        d=Path(stem)
        plan=d/"plan.json"
        plan.write_text(json.dumps(dict(schema_version=exporter.CONFIG_PLAN_SCHEMA,
                        source_id=source["source_id"],dataset_id=source["dataset_id"],
                        revision=source["revision"],split=source["split"],
                        configs=[dict(config=n,max_records=per,max_scanned_records=per) for n in selected])))
        target=d/"fixture.jsonl"
        t=time.perf_counter()
        with patch.object(exporter,"get_resolved_multilingual_configs",return_value=names),patch.object(
                exporter,"iter_dataset_records",side_effect=fixture):
            exported=exporter.export_source(source,target,approvals=approvals,config_plan_path=plan,
                                            max_records=per*len(selected))
        export_s=time.perf_counter()-t
        start=time.perf_counter()
        verified=verify_export_manifest(target,source,approvals)
        verify_s=time.perf_counter()-start
        assert verified["exported_records"]==pulls==100000
        assert verified["staging_sha256"]==exported["staging_sha256"]
        size=target.stat().st_size
        print(json.dumps({"synthetic_only":True,"real_records_downloaded":0,"raw_fixture_pulls":pulls,
                          "verified_records":verified["exported_records"],"text_bytes":verified["exported_text_bytes"],
                          "jsonl_bytes":size,"eligible":len(names),"selected":len(selected),
                          "export_seconds":export_s,"verify_seconds":verify_s,
                          "verify_mib_per_second":size/1048576/verify_s,
                          "peak_process_rss_bytes":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                          "staging_sha256":verified["staging_sha256"],"integrity_only":True},indent=2))


if __name__=="__main__":
    main()
