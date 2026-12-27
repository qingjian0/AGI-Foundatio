"""Run the frozen staging benchmark with the pinned main model and factory."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys

import agi_ai.anc_omega as engine
import agi_ai.transformer_family as baseline
from scripts import study_anc_byte_context128_time as study

MAIN_SHA = "21d59cd23ed6a295ec0cbf93275006ae56ae0739"


def git(root, *args):
    return subprocess.check_output(("git", "-C", str(root), *args), text=True).strip()


def load_main(root, expected_sha=MAIN_SHA):
    root = Path(root).resolve()
    if git(root, "rev-parse", "HEAD") != expected_sha:
        raise ValueError("pinned main checkout does not match")
    locations = {
        "engine": root / "src/agi_ai/anc_omega.py",
        "baseline": root / "src/agi_ai/transformer_family.py",
        "factory": root / "scripts/train_agi_100m_linear_attention.py",
        "manifest": root / "experiments/architecture-search/agi-100m-anc-omega-reference-v1.json",
    }
    if Path(engine.__file__).resolve() != locations["engine"] or Path(baseline.__file__).resolve() != locations["baseline"]:
        raise ValueError("model imports did not resolve to pinned main")
    blobs = {}
    for name, file in locations.items():
        blob = git(root, "hash-object", str(file))
        if blob != git(root, "rev-parse", f"HEAD:{file.relative_to(root).as_posix()}"):
            raise ValueError(f"pinned main file differs: {name}")
        blobs[name] = blob
    spec = importlib.util.spec_from_file_location("pinned_main_trainer", locations["factory"])
    if spec is None or spec.loader is None:
        raise ValueError("could not import pinned main model factory")
    trainer = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = trainer
    spec.loader.exec_module(trainer)
    if trainer.ANCOmegaModel is not engine.ANCOmegaModel:
        raise ValueError("pinned main factory did not bind the pinned engine")
    if blobs["baseline"] != "8d411061fd2965e139037d113e4b4a7f8b93fa38":
        raise ValueError("Transformer implementation changed from the staged comparison")
    return trainer, locations, blobs


def main():
    trainer, locations, blobs = load_main(sys.argv.pop(1))
    study.pilot.evaluator.trainer = trainer
    study.pilot.evaluator.MANIFEST = locations["manifest"]
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        study.main()
    report = json.loads(output.getvalue())
    report["provenance"] = {
        "main_commit": MAIN_SHA,
        "staging_commit": git(Path.cwd(), "rev-parse", "HEAD"),
        "pinned_git_blobs": blobs,
        "factory_mode": "default; no tree, Newton or serial adjoint override",
        "loop": "staging comparison, not the formal-corpus trainer CLI",
    }
    print(json.dumps(report, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
