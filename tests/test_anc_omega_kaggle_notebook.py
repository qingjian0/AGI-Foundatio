"""CPU-only control-flow tests using subprocess doubles, not release fixtures."""

import hashlib
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks/agi100m_phone_cloud_training.ipynb"
CELLS = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]


def run_cell(index, namespace):
    assert CELLS[index]["cell_type"] == "code"
    exec(compile("".join(CELLS[index]["source"]), f"cell-{index}", "exec"), namespace)  # noqa: S102


class NotebookTests(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.path = Path(folder)
        self.calls = []
        self.release_allowed = True
        self.cuda_allowed = True
        self.evaluator_allowed = True
        for file in ("corpus", "release", "external"):
            (self.path / file).write_bytes(file.encode())
        self.ns = {
            "Path": Path, "hashlib": hashlib, "json": json, "re": re, "sys": sys,
            "subprocess": Mock(run=self.run_command), "print": Mock(),
            "pinned_checkout": Mock(), "source_env": Mock(return_value={}),
            "verify_source": Mock(), "REPOSITORY": "not-cloned.example",
            "REPOSITORY_COMMIT": "approved-test-double-only", "MODEL_FAMILY": "anc_omega",
            "REPO_DIR": self.path, "TRAIN_ENV": {}, "MODEL_MANIFEST": self.path / "model",
            "OUTPUT_DIR": self.path, "CORPUS_PATH": self.path / "corpus",
            "RELEASE_PATH": self.path / "release", "RESUME_CHECKPOINT": None,
            "TOKEN_BUDGET": 32, "BATCH_SIZE": 1, "SEQUENCE_LENGTH": 8,
            "GRADIENT_ACCUMULATION": 1, "ACTIVATION_CHUNK": 4, "CHECKPOINT_EVERY": 1,
            "EVAL_BATCHES": 2, "SEED": 17, "PRECISION": "float16",
            "training_verified_this_session": None,
            "ANC_EVAL_PATH": None, "ANC_EVAL_SHA256": None, "ANC_EVAL_PROVENANCE": None,
            "ANC_EVAL_CONTEXT": 128,
        }

    def run_command(self, args, **kwargs):
        if args[1] == "-c" and "validate_release_manifest" in args[2]:
            self.calls.append(("release", args))
            # Pure subprocess double. Writes no approval evidence nor production data.
            output = {"status": "verified", "source_approvals": list(range(14)),
                      "actual_bytes": 2_000_000_000, "sha256": "a" * 64}
            return subprocess.CompletedProcess(
                args, 0 if self.release_allowed else 2, json.dumps(output), "",
            )
        if args[1] == "-c" and "torch.cuda.is_available()" in args[2]:
            label = "cuda"
            allowed = self.cuda_allowed
        elif args[1].endswith("/train_agi_100m_linear_attention.py"):
            label, allowed = "train", True
            report = {
                "status": "completed", "model": {"family": self.ns["MODEL_FAMILY"]},
                "corpus": {"sha256": "a" * 64},
                "training": {"device": "cuda", "seed": 17, "tokens_processed": 32},
            }
            (self.path / "seed-17-report.json").write_text(json.dumps(report))
            (self.path / "seed-17-checkpoint.pt").write_bytes(b"test-double, not a checkpoint")
        elif args[1].endswith("/evaluate_anc_omega_byte.py"):
            label, allowed = "anc-eval", self.evaluator_allowed
        elif args[1].endswith("/evaluate_native_model_capabilities.py"):
            label, allowed = "linear-eval", True
        else:
            raise AssertionError(f"unexpected subprocess: {args}")
        self.calls.append((label, args))
        assert kwargs["check"] is True
        if not allowed:
            raise subprocess.CalledProcessError(2, args)
        output = {}
        if label == "anc-eval":
            output.update(
                schema_version="agi-100m-anc-omega-byte-eval-v1", device="cuda",
                checkpoint_sha256=args[args.index("--checkpoint-sha256") + 1],
                eval_sha256=args[args.index("--eval-sha256") + 1],
                training_corpus_sha256="a" * 64,
            )
        return subprocess.CompletedProcess(args, 0, json.dumps(output), "")

    def train_route(self):
        run_cell(5, self.ns)
        run_cell(6, self.ns)

    def external(self):
        path = self.path / "external"
        self.ns.update(ANC_EVAL_PATH=path, ANC_EVAL_SHA256=hashlib.sha256(path.read_bytes()).hexdigest(),
                       ANC_EVAL_PROVENANCE="independently named test fixture")

    def test_parse_and_compile_every_cell(self):
        for i, cell in enumerate(CELLS):
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), f"cell-{i}", "exec")

    def test_no_approval_blocks_cuda_training_and_evaluation(self):
        self.ns["training_verified_this_session"] = ("stale",)
        self.release_allowed = False
        with self.assertRaises(subprocess.CalledProcessError):
            run_cell(5, self.ns)
        with self.assertRaises(AssertionError):
            run_cell(6, self.ns)
        with self.assertRaises(AssertionError):
            run_cell(7, self.ns)
        self.assertEqual([label for label, _ in self.calls], ["release"])

    def test_no_cuda_blocks_training_and_evaluation_even_after_release_double(self):
        self.cuda_allowed = False
        run_cell(5, self.ns)
        with self.assertRaises(subprocess.CalledProcessError):
            run_cell(6, self.ns)
        with self.assertRaises(AssertionError):
            run_cell(7, self.ns)
        self.assertEqual([label for label, _ in self.calls], ["release", "cuda"])

    def test_unconfigured_external_evaluation_blocks_without_fallback(self):
        self.train_route()
        run_cell(7, self.ns)
        self.assertEqual(self.ns["capability_status"]["status"], "blocked_external_eval_not_configured")
        self.ns["pinned_checkout"].assert_not_called()

    def test_configured_external_anc_full_pin_digests_and_explicit_cuda(self):
        self.train_route()
        self.external()
        run_cell(7, self.ns)
        call_type, args = self.calls[-1]
        self.assertEqual(call_type, "anc-eval")
        self.assertEqual(args[args.index("--eval-sha256") + 1], self.ns["ANC_EVAL_SHA256"])
        self.assertEqual(args[args.index("--device") + 1], "cuda")
        self.assertEqual(
            args[args.index("--checkpoint-sha256") + 1],
            hashlib.sha256((self.path / "seed-17-checkpoint.pt").read_bytes()).hexdigest(),
        )
        self.assertEqual(self.ns["pinned_checkout"].call_args.args[1],
                         "dc522c57a00a51be776051b02c09b41a89dfc11c")
        self.assertEqual(self.ns["capability_status"]["status"], "completed_external_byte_scoring")

    def test_legacy_linear_route_keeps_legacy_pin_and_labeled_synthetic_output(self):
        self.ns["MODEL_FAMILY"] = "linear_attention"
        self.train_route()
        run_cell(7, self.ns)
        self.assertEqual(self.calls[-1][0], "linear-eval")
        self.assertEqual(self.ns["pinned_checkout"].call_args.args[1],
                         "56459e9cac687c43647ed3ee67a28b6e1ff99c3b")
        self.assertEqual(self.ns["capability_status"]["status"], "completed_synthetic_diagnostics")

    def test_evaluator_refusal_leaves_blocked_status(self):
        self.train_route()
        self.external()
        self.evaluator_allowed = False
        with self.assertRaises(subprocess.CalledProcessError):
            run_cell(7, self.ns)
        status = json.loads((self.path / "capability-evaluation-status.json").read_text())
        self.assertEqual(status["status"], "blocked_external_eval_not_verified")
        self.assertFalse((self.path / "anc-external-byte-evaluation.json").exists())

    def test_checkpoint_replacement_blocks_before_any_evaluator(self):
        self.train_route()
        self.external()
        (self.path / "seed-17-checkpoint.pt").write_bytes(b"changed")
        with self.assertRaises(AssertionError):
            run_cell(7, self.ns)
        self.assertEqual(self.calls[-1][0], "train")


if __name__ == "__main__":
    unittest.main()
