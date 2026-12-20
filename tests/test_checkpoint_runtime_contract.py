"""Checkpoint contract metadata tests runnable without PyTorch."""
import unittest

from scripts.checkpoint_runtime_contract import validate_resume_runtime


class CheckpointRuntimeContractTests(unittest.TestCase):
    def setUp(self):
        self.cpu = {"device_type": "cpu", "cuda_count": 0, "threads": 1}
        self.cuda = {"device_type": "cuda", "cuda_count": 1, "threads": 1}
        self.saved = {
            "runtime_contract": self.cpu,
            "cuda_rng_state": None,
            "scaler_state_dict": {},
            "elapsed_seconds": 1.0,
        }

    def test_cpu_valid(self):
        validate_resume_runtime(self.saved, self.cpu, "float32")

    def test_rejects_missing_legacy_metadata(self):
        del self.saved["runtime_contract"]
        with self.assertRaisesRegex(ValueError, "runtime contract"):
            validate_resume_runtime(self.saved, self.cpu, "float32")

    def test_rejects_different_threads(self):
        with self.assertRaisesRegex(ValueError, "runtime contract"):
            validate_resume_runtime(self.saved, {**self.cpu, "threads": 2}, "float32")

    def test_rejects_cpu_cuda_drift(self):
        with self.assertRaisesRegex(ValueError, "runtime contract"):
            validate_resume_runtime(self.saved, self.cuda, "float32")

    def test_rejects_missing_cuda_field(self):
        del self.saved["cuda_rng_state"]
        with self.assertRaisesRegex(ValueError, "CUDA RNG"):
            validate_resume_runtime(self.saved, self.cpu, "float32")

    def test_rejects_cpu_with_cuda_state(self):
        self.saved["cuda_rng_state"] = [object()]
        with self.assertRaisesRegex(ValueError, "CPU replay"):
            validate_resume_runtime(self.saved, self.cpu, "float32")

    def test_cuda_valid(self):
        self.saved.update(
            runtime_contract=self.cuda,
            cuda_rng_state=[object()],
            scaler_state_dict={"scale": 65536.0},
        )
        validate_resume_runtime(self.saved, self.cuda, "float16")

    def test_rejects_incomplete_cuda_or_scaler(self):
        self.saved["runtime_contract"] = self.cuda
        for states in (None, [], [None], [object(), object()]):
            with self.subTest(states=states), self.assertRaisesRegex(ValueError, "CUDA RNG"):
                self.saved["cuda_rng_state"] = states
                validate_resume_runtime(self.saved, self.cuda, "float16")
        self.saved["cuda_rng_state"] = [object()]
        with self.assertRaisesRegex(ValueError, "scaler state"):
            validate_resume_runtime(self.saved, self.cuda, "float16")

    def test_rejects_missing_scaler_even_without_amp(self):
        del self.saved["scaler_state_dict"]
        with self.assertRaisesRegex(ValueError, "scaler state"):
            validate_resume_runtime(self.saved, self.cpu, "float32")

    def test_rejects_bad_elapsed_metadata(self):
        for elapsed in (None, True, float("nan"), float("inf"), -1.0):
            with self.subTest(elapsed=elapsed), self.assertRaisesRegex(ValueError, "elapsed_seconds"):
                self.saved["elapsed_seconds"] = elapsed
                validate_resume_runtime(self.saved, self.cpu, "float32")
