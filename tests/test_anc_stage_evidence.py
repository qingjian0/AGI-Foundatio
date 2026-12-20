import unittest

from scripts.anc_stage_evidence import audit

SHA = "a" * 40
SEEDS = (17, 29, 43)


def fixture():
    lines = [f"git fetch origin +{SHA}:refs/remotes/origin/test",
             "PASS 9 forward/VJP/chunk cases",
             repr({"cases": 24, "max_error": 1e-13})]
    for seed in SEEDS:
        lines.append(repr({"seed": seed, "direct": 32, "peak": {"loss": 0, "grad": 0, "weight": 0}}))
        for keys in (4, 16):
            for shuffled in (False, True):
                lines.append(repr({
                    "seed": seed, "keys": keys, "shuffled": shuffled, "maps": 256,
                    "train_direct": 80, "all_chunks_direct": 40,
                    "counts": {"new": 256, "both_orders": 256, "retain": 256,
                               "stale": 0, "rotate": 0, "off": 25},
                }))
        for hops in (2, 4, 8, 16):
            lines.append(repr({"seed": seed, "hops": hops, "chains": 256, "all_steps_correct": True}))
    return "\n".join(lines)


class AuditTests(unittest.TestCase):
    def test_complete_counts_not_full_acceptance(self):
        d = audit(fixture(), SHA, "success")
        self.assertTrue(d["cpu_synthetic_counts_pass"])
        self.assertEqual(d["stage_acceptance"], "incomplete")

    def test_wrong_sha(self):
        self.assertFalse(audit(fixture(), "b" * 40, "success")["cpu_synthetic_counts_pass"])

    def test_incomplete_run(self):
        self.assertFalse(audit(fixture(), SHA, "in_progress")["cpu_synthetic_counts_pass"])

    def test_missing_memory_group(self):
        log = "\n".join(fixture().splitlines()[:-5] + fixture().splitlines()[-4:])
        self.assertFalse(audit(log, SHA, "success")["cpu_synthetic_counts_pass"])

    def test_ablation_threshold(self):
        log = fixture().replace("'off': 25", "'off': 26", 1)
        self.assertFalse(audit(log, SHA, "success")["cpu_synthetic_counts_pass"])

    def test_duplicate_group(self):
        log = fixture() + "\n" + fixture().splitlines()[-1]
        self.assertFalse(audit(log, SHA, "success")["cpu_synthetic_counts_pass"])


if __name__ == "__main__":
    unittest.main()
