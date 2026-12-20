"""Analytical FP64 oracles for the same state update used by the memory model."""
import unittest

import torch

from native_memory_factorial import delta_write, sequential_write


class DeltaStepOracle(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.K, self.J = torch.eye(2, dtype=torch.float64).unsqueeze(1)
        self.A, self.B, self.C, self.A2 = torch.tensor(
            [[2., 1.], [5., -3.], [7., 4.], [-1., 9.]],
            dtype=torch.float64).unsqueeze(1)
        self.zero = torch.zeros(1, 2, 2, dtype=torch.float64)

    def exact(self, got, want):
        torch.testing.assert_close(got, want, atol=0, rtol=0)

    def stream(self, state, events):
        for key, erase, value, strength in events:
            state = delta_write(state, key, erase, value, strength)
        return state

    def test_overwrite_preserves_other_key_and_erases_stale_dependence(self):
        outputs = []
        for old in (self.A, self.A2):
            before = self.stream(self.zero, [(self.K,self.K,old,1.), (self.J,self.J,self.C,1.)])
            after = delta_write(before,self.K,self.K,self.B,1.)
            self.exact((self.K[:, None] @ after)[:, 0], self.B)
            self.exact((self.J[:, None] @ after)[:, 0], self.C)
            outputs.append(after)
            off = delta_write(before,self.K,self.K,self.B,1.,erase_off=True)
            self.exact(off[:, 0], old + self.B)
            self.exact(off[:, 1], self.C)
        self.exact(outputs[0],outputs[1])

    def test_distinct_orthogonal_erase_write_does_not_erase_other_address(self):
        prior = torch.stack((self.A, self.C), dim=1)
        # Erase probe J observes C. Write direction K is orthogonal, so
        # only K's row gains B-C; the addressed J row cannot be erased.
        out = delta_write(prior,self.K,self.J,self.B,1.)
        self.exact(out[:,0], self.A + self.B - self.C)
        self.exact(out[:,1], self.C)
        off = delta_write(prior,self.K,self.J,self.B,1.,erase_off=True)
        self.exact(off[:,0], self.A + self.B)
        self.exact(off[:,1], self.C)

    def test_resume_at_every_boundary_and_nonunit_stale_dependence(self):
        events = [(self.K,self.K,self.A,1.), (self.J,self.J,self.C,1.),
                  (self.K,self.K,self.B,.5), (self.J,self.K,self.A2,.25)]
        whole = self.stream(self.zero,events)
        for i in range(len(events) + 1):
            self.exact(self.stream(self.stream(self.zero,events[:i]).clone(),events[i:]),whole)
        partial = self.stream(self.zero,events[:3])
        self.exact(partial[:,0], .5*(self.A+self.B))
        self.exact(partial[:,1], self.C)

    def test_separate_erasure_cancels_orthogonal_address_and_preserves_third(self):
        w, e, j = torch.eye(3, dtype=torch.float64).unsqueeze(1)
        prior = torch.stack((self.A, self.C, self.A2), dim=1)
        out = sequential_write(prior, w, e, self.B, 1., 1.)
        self.exact(out[:,0], self.B)
        self.exact(out[:,1], torch.zeros_like(self.C))
        self.exact(out[:,2], self.A2)
        self.exact(sequential_write(prior,w,e,self.B,1.,0.)[:,1], self.C)
        self.exact(sequential_write(prior,w,e,self.B,1.,.5)[:,1], .5*self.C)

    def test_exact_value_gradient_for_tied_full_overwrite(self):
        stale = self.A.clone().requires_grad_()
        fresh = self.B.clone().requires_grad_()
        untouched = self.C.clone().requires_grad_()
        state = self.stream(self.zero,[(self.K,self.K,stale,1.),
          (self.J,self.J,untouched,1.),(self.K,self.K,fresh,1.)])
        state.sum().backward()
        self.exact(stale.grad,torch.zeros_like(stale))
        self.exact(fresh.grad,torch.ones_like(fresh))
        self.exact(untouched.grad,torch.ones_like(untouched))


if __name__ == "__main__":
    unittest.main(verbosity=2)
