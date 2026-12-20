import unittest

import numpy as np

from agi_ai.jot_resident_ivf import PackedIVF, pack_int4, unpack_int4


class PackedIVFTest(unittest.TestCase):
    def test_codec_parity_and_odd_width(self):
        rng = np.random.default_rng(17)
        keys = rng.normal(size=(257, 32)).astype("f")
        keys /= np.linalg.norm(keys, axis=1, keepdims=True)
        q = np.clip(np.rint(keys * 14), -7, 7).astype(np.int8)
        expected = ((q[:, ::2] + 7) * 16 + q[:, 1::2] + 7).astype(np.uint8)
        np.testing.assert_array_equal(pack_int4(keys, "fixed"), expected)
        odd = pack_int4(keys[:, :31])
        self.assertEqual(odd.shape, (257, 16))
        self.assertTrue(((odd[:, -1] & 15) == 7).all())
        np.testing.assert_allclose(np.linalg.norm(unpack_int4(odd, 31), axis=1), 1, atol=1e-6)

    def test_cosine_search_never_worsens_reconstruction(self):
        keys = np.random.default_rng(17).normal(size=(521, 32)).astype("f")
        keys /= np.linalg.norm(keys, axis=1, keepdims=True)
        scores = {codec: np.sum(keys * unpack_int4(pack_int4(keys, codec), 32), axis=1)
                  for codec in ("fixed", "adaptive", "cosine")}
        self.assertTrue(np.all(scores["cosine"] >= scores["fixed"] - 1e-6))
        self.assertTrue(np.all(scores["cosine"] >= scores["adaptive"] - 1e-6))

    def test_full_search_and_budget(self):
        for seed in (17, 29, 43):
            rng = np.random.default_rng(seed)
            keys = rng.normal(size=(511, 33)).astype("f")
            queries = rng.normal(size=(79, 33)).astype("f")
            for codec in ("fixed", "adaptive", "cosine"):
                index = PackedIVF.from_keys(keys, codec=codec, clusters=16, train_rows=128, block_rows=29, seed=seed)
                ref = (queries @ unpack_int4(pack_int4(keys, codec), 33).T).argmax(1)
                result = index.search(queries, probes=0)
                np.testing.assert_array_equal(result.ids, ref)
                self.assertTrue((result.scanned == len(keys)).all())
                self.assertLessEqual(result.maximum_decoded_rows, 29)
                all_lists = index.search(queries, probes=999)
                np.testing.assert_array_equal(all_lists.ids, result.ids)
                np.testing.assert_allclose(all_lists.scores, result.scores, atol=1e-6)
                few = index.search(queries, probes=2)
                self.assertTrue((few.scanned < len(keys)).all())
                self.assertLessEqual(few.maximum_decoded_rows, 29)
                self.assertEqual(index.resident_bytes["codes"], 511 * 17)
                self.assertEqual(set(vars(index)), {"width", "block_rows", "codes", "ids", "offsets", "centers"})

    def test_empty_clusters_and_tie_break(self):
        keys = np.tile(np.array([[1., 0., 0., 0.]], dtype="f"), (64, 1))
        index = PackedIVF.from_keys(keys, clusters=8, train_rows=32, block_rows=7)
        self.assertEqual(np.count_nonzero(np.diff(index.offsets)), 1)
        for probes in (0, 1, 8, 99):
            result = index.search(keys[:2], probes)
            np.testing.assert_array_equal(result.ids, [0, 0])
            np.testing.assert_array_equal(result.scanned, [64, 64])
            self.assertLessEqual(result.maximum_decoded_rows, 7)

    def test_validation(self):
        with self.assertRaises(ValueError):
            pack_int4(np.zeros((1, 32)))
        with self.assertRaises(ValueError):
            pack_int4(np.ones((1, 32)), "invalid")
        with self.assertRaises(ValueError):
            PackedIVF(np.full((32, 16), 255, np.uint8), 32, clusters=4)
        with self.assertRaises(ValueError):
            PackedIVF.from_keys(np.ones((32, 32)), clusters=4, block_rows=0)


if __name__ == "__main__":
    unittest.main()
