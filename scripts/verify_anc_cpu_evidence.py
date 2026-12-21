"""Validate archived CPU evidence; never grant full ANC acceptance."""
import json
import math
from pathlib import Path
import sys

RUN = 50735883814
HEAD = "0c152a56de2780fd106c6c9e3e58d697ed0dab69"
MAIN = "15d601640c10418f1443a72a5e49afdfd6c254e0"
BLOBS = {"engine":"1c09433692513818079d59e2b1558b7598efdaec","baseline":"8d411061fd2965e139037d113e4b4a7f8b93fa38","factory":"7680f7c4ced01cbbe5a0337ab6b849b7418e3faf","manifest":"43f5d838ef496516f132ec1bc5e211764c8ecb30"}
TARGETS = "4fb9ef2fc0b671f225f038a382c7425e76464c56c32aaca6016eea5d83f5cf87"
ARTS = {"default-first": 17410646810, "serial-first": 17409464060}
LIMIT = 5e-5


def require(condition, message):
    if not condition:
        raise ValueError(message)


def metric(value):
    require(type(value) in (int, float) and math.isfinite(value) and 0 <= value <= LIMIT, "invalid error")
    return value


def verify(report, serial_first):
    expected = {"pinned_main": MAIN, "blobs": BLOBS, "seed": 211, "input_length": 128,
                "steps": 8, "target_bytes": 1024, "target_sha256": TARGETS,
                "heldout_offsets": [512, 1537], "heldout_input_positions": 1024, "tolerance": LIMIT}
    require(all(report.get(k) == v for k, v in expected.items()), "model or data provenance mismatch")
    require(report["formal_release"] is False and report["serial_first"] is serial_first, "scope/order mismatch")
    methods = report["results"]
    require(set(methods) == {"default", "serial"}, "backend coverage mismatch")
    for method in methods.values():
        held = method["heldout"]
        require((held["input_bytes"], held["scored_bytes"], held["windows"]) == (1025, 1024, 8),
                "heldout coverage mismatch")
    grads = report["first_batch_gradient_parity"]
    counts = {"parameters": 47, "layers": 4, "fast_memory": 4, "slow_memory": 4}
    require(set(grads) == set(counts), "gradient coverage mismatch")
    for group, count in counts.items():
        row = grads[group]
        require(set(row) == {"compared", "unused", "max_abs"}
                and type(row["compared"]) is int and type(row["unused"]) is int
                and row["compared"] == count and row["unused"] == 0, "gradient count mismatch")
    return {"chunk_last_max_abs": max(metric(m["max_chunk_last_logit_diff"]) for m in methods.values()),
            "all_positions_backend_max_abs": metric(report["max_backend_logit_diff"]),
            "gradient_max_abs": {k: metric(v["max_abs"]) for k, v in grads.items()}}


def read(path):
    def unique(pairs):
        result = dict(pairs)
        require(len(result) == len(pairs), "duplicate JSON field")
        return result
    return json.loads(path.read_text(), object_pairs_hook=unique)


def main(root):
    run = read(root / "run.json")
    require(run["id"] == RUN and run["head_sha"] == HEAD and run["conclusion"] == "success"
            and run["status"] == "completed" and run["run_attempt"] == 1, "run identity mismatch")
    artifacts = read(root / "artifacts.json")["artifacts"]
    verified = {}
    for mode, number in ARTS.items():
        name = "adjoint-realtext-" + mode
        matches = [a for a in artifacts if a["id"] == number and a["name"] == name and a["expired"] is False]
        require(len(matches) == 1, "artifact identity mismatch")
        report = read(root / name / "adjoint-realtext.json")
        verified[mode] = verify(report, mode == "serial-first")
    print(json.dumps({"status": "cpu_evidence_verified", "scope": "CPython FP32 CPU single seed",
                      "stage_acceptance": "incomplete", "cuda": "pending", "formal_corpus": "pending",
                      "source_run": RUN, "source_commit": HEAD, "main_model": MAIN,
                      "verified": verified}, allow_nan=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
