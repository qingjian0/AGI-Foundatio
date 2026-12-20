import ast
import unittest

from scripts.anc_stage_evidence import audit

SHA = "a" * 40
SEEDS = (17, 29, 43)


def fixture():
    lines = [f"[command]/usr/bin/git fetch origin +{SHA}:refs/remotes/origin/test",
             "[command]/usr/bin/git log -1 --format=%H", SHA,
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

    def test_fetched_but_different_checked_out_sha(self):
        log = fixture().replace(f"\n{SHA}\n", f"\n{'b' * 40}\n")
        self.assertFalse(audit(log, SHA, "success")["cpu_synthetic_counts_pass"])

    def test_checkout_proof_missing(self):
        log = fixture().replace(f"[command]/usr/bin/git log -1 --format=%H\n{SHA}\n", "")
        self.assertFalse(audit(log, SHA, "success")["cpu_synthetic_counts_pass"])

    def test_checkout_with_actions_timestamps(self):
        log = "\n".join("2026-01-01T00:00:00.0000000Z " + line for line in fixture().splitlines())
        self.assertTrue(audit(log, SHA, "success")["cpu_synthetic_counts_pass"])

    def test_type_coercion_rejected(self):
        for old, new in (("'shuffled': False", "'shuffled': 0"),
                         ("'stale': 0", "'stale': False"),
                         ("'seed': 17", "'seed': 17.0"),
                         ("'chains': 256", "'chains': 256.0")):
            with self.subTest(field=old):
                log = fixture().replace(old, new, 1)
                self.assertFalse(audit(log, SHA, "success")["cpu_synthetic_counts_pass"])

    def test_malformed_nested_fields_do_not_crash(self):
        for old, new in (("'peak': {'loss': 0, 'grad': 0, 'weight': 0}", "'peak': None"),
                         ("'seed': 17", "'seed': []"),
                         ("'max_error': 1e-13", "'max_error': " + "9" * 400)):
            with self.subTest(field=old):
                log = fixture().replace(old, new, 1)
                self.assertFalse(audit(log, SHA, "success")["cpu_synthetic_counts_pass"])
        lines = fixture().splitlines()
        i = next(i for i, line in enumerate(lines) if "'counts':" in line)
        row = ast.literal_eval(lines[i])
        row["counts"] = []
        lines[i] = repr(row)
        self.assertFalse(audit("\n".join(lines), SHA, "success")["cpu_synthetic_counts_pass"])

    def test_invalid_matched_pilot_counts_report_incomplete(self):
        def arm():
            return {"updates": 200, "ood": {"total": 8, "correct": 0}}

        pilot = {str(seed): {"ANC-CIM": arm(), "ANC-affine-control": arm()} for seed in SEEDS}
        log = fixture() + "\n" + repr({"delayed_retrieval_pilot": pilot})
        self.assertIsInstance(audit(log, SHA, "success")["matched_retrieval_pilot"], list)
        pilot["17"]["ANC-CIM"]["ood"]["correct"] = 9
        log = fixture() + "\n" + repr({"delayed_retrieval_pilot": pilot})
        self.assertEqual(audit(log, SHA, "success")["matched_retrieval_pilot"], "incomplete")


if __name__ == "__main__":
    unittest.main()
