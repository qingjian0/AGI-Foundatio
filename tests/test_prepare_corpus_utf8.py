"""Regression for exact-quota, strict UTF-8 corpus interleaving."""
from pathlib import Path
import tempfile
import unittest

from scripts.prepare_corpus import _mix_spools


class Utf8SpoolMixingTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name)
        self.output = self.root / "mixed.bin"

    def mix(self, payloads: dict[str, bytes], block_bytes: int):
        paths = {}
        for source_id, payload in payloads.items():
            paths[source_id] = self.root / (source_id + ".bytes")
            paths[source_id].write_bytes(payload)
        quotas = {source_id: len(payload) for source_id, payload in payloads.items()}
        _mix_spools(paths, quotas, self.output, block_bytes)
        result = self.output.read_bytes()
        result.decode("utf-8", errors="strict")
        self.assertEqual(len(result), sum(quotas.values()))
        return result

    def test_real_64k_boundary_preserves_multibyte_character_and_exact_bytes(self):
        a = b"a" * 65535 + "中".encode("utf-8") + b"x" * 65534
        b = b"b" * 131072
        result = self.mix({"a": a, "b": b}, 65536)
        # A's block must extend by exactly two bytes to finish the code point.
        # B is selected next and remains least served after its first block.
        self.assertEqual(result, a[:65538] + b + a[65538:])

    def test_one_byte_blocks_extend_by_up_to_three_bytes(self):
        result = self.mix({"a": "🌐é".encode(), "b": "中国".encode()}, 1)
        self.assertEqual(result.decode(), "🌐中国é")

    def test_invalid_or_truncated_source_cannot_publish_partial_output(self):
        for bad in (b"x\xe4", b"x\x80", b"x\xc0\xaf"):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "invalid UTF-8"):
                    self.mix({"a": b"valid ASCII", "b": bad}, 1)
                self.assertFalse(self.output.exists())

    def test_impossible_quota_is_rejected_without_output(self):
        path = self.root / "a.bytes"
        path.write_bytes("中".encode())
        for quota in (2, 4):
            with self.subTest(quota=quota):
                with self.assertRaisesRegex(RuntimeError, "spool size mismatch"):
                    _mix_spools({"a": path}, {"a": quota}, self.output, 1)
                self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
