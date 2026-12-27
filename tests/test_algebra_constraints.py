import dataclasses
import itertools
import random
import unittest

import torch

from agi_ai.algebra_constraints import (
    derive_finite_algebra,
    differentiable_algebra_losses,
    verify_algebra_certificate,
)


def table(n, permutation):
    return {
        (op, permutation[a], permutation[b]): permutation[(a + b if op == "+" else a * b) % n]
        for op, a, b in itertools.product(("+", "*"), range(n), range(n))
    }


class AlgebraConstraints(unittest.TestCase):
    def test_fresh_masks_and_independent_permutations(self):
        for n in (5, 7, 11):
            for seed in (17, 29, 43):
                rng = random.Random(seed)
                perm = list(range(n))
                rng.shuffle(perm)
                expected = table(n, perm)
                hidden = set()
                for o in ("+", "*"):
                    pairs = list(itertools.combinations(range(1, n), 2))
                    rng.shuffle(pairs)
                    for x, y in pairs[:len(pairs)//3]:
                        hidden.update(((o, perm[x], perm[y]), (o, perm[y], perm[x])))
                observed = {k: v for k, v in expected.items() if k not in hidden}
                got, proof = derive_finite_algebra(n, observed)
                self.assertEqual(got, verify_algebra_certificate(n, observed, proof))
                self.assertEqual(len(proof), len(got)-len(observed))
                self.assertTrue(all(expected[k] == v for k, v in got.items()))
                self.assertLessEqual(len(got), len(expected))

    def test_no_invention_and_inconsistency(self):
        self.assertEqual(derive_finite_algebra(7, {}), ({}, []))
        got, proof = derive_finite_algebra(7, {("+", 1, 2): 4})
        self.assertEqual(got, {("+", 1, 2): 4, ("+", 2, 1): 4})
        self.assertEqual(len(proof), 1)
        with self.assertRaises(ValueError):
            derive_finite_algebra(7, {("+", 1, 2): 4, ("+", 2, 1): 5})
        with self.assertRaises(ValueError):
            verify_algebra_certificate(7, {("+", 1, 2): 4, ("+", 2, 1): 5}, [])

    def test_forged_proof_rejected(self):
        obs = {("+", 1, 2): 4}
        _, proof = derive_finite_algebra(7, obs)
        p = proof[0]
        for forged in (dataclasses.replace(p, value=5),
                       dataclasses.replace(p, witness=("+", 0, 0)),
                       dataclasses.replace(p, operands=(2, 3)),
                       dataclasses.replace(p, target=("+", 1, 2))):
            with self.assertRaises(ValueError):
                verify_algebra_certificate(7, obs, [forged])
        with self.assertRaises(ValueError):
            verify_algebra_certificate(7, {}, proof)
        with self.assertRaises(ValueError):
            verify_algebra_certificate(7, obs, proof+proof)

    def test_probability_shapes_and_soft_loss(self):
        for n in (5, 7, 11):
            true = table(n, list(range(n)))
            labels = torch.tensor([true[o, a, b] for o, a, b in itertools.product(("+", "*"), range(n), range(n))])
            p = torch.nn.functional.one_hot(labels, n).double().reshape(2,n,n,n)
            self.assertEqual([float(x) for x in differentiable_algebra_losses(p)], [0.,0.,0.,0.])
        q = torch.randn(2,7,7,7,dtype=torch.double,requires_grad=True)
        sum(differentiable_algebra_losses(q.softmax(-1))).backward()
        self.assertTrue(torch.isfinite(q.grad).all())
        with self.assertRaises(ValueError):
            differentiable_algebra_losses(torch.rand(2,7,7,6))
if __name__ == "__main__":
    unittest.main()
