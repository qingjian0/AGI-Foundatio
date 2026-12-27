"""Retention diagnostic invariants, not an AGI capability test."""
import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from agi_ai.anc_omega import ANCOmegaModel
    from scripts.anc_memory_retention import retention_curve, tiny_candidate


@unittest.skipIf(torch is None, "requires torch")
class TestRetention(unittest.TestCase):
    def test_identical_prefix_and_reset_control(self):
        torch.manual_seed(23)
        model = ANCOmegaModel(tiny_candidate()).eval()
        prefix = torch.arange(16).expand(2, -1)
        suffix = torch.arange(16, 32).reshape(1, -1)
        curves = retention_curve(model, prefix, suffix, [1, 4, 16])
        for row in curves:
            self.assertEqual(row["last_logit_linf"], 0)
            self.assertEqual(row["reset_control_linf"], 0)
            self.assertEqual(max(row["slow_linf_by_layer"]), 0)

    def test_distinct_prefix_and_invalid_distances(self):
        torch.manual_seed(23)
        model = ANCOmegaModel(tiny_candidate()).eval()
        prefix = torch.arange(32).reshape(2, -1)
        suffix = torch.arange(16).reshape(1, -1)
        curves = retention_curve(model, prefix, suffix, [1, 4, 16])
        self.assertGreater(curves[0]["last_logit_linf"], 0)
        self.assertTrue(all(row["reset_control_linf"] == 0 for row in curves))
        with self.assertRaises(ValueError):
            retention_curve(model, prefix, suffix, [2, 1])
