import unittest,torch
import algebra_generalization as a
class AlgebraTests(unittest.TestCase):
 def test_axioms(self):
  oracle={k:a.local.oracle(*k)for k in a.KEYS}
  t=torch.tensor([oracle[k]for k in a.KEYS]);p=torch.nn.functional.one_hot(t,7).double().reshape(3,7,7,7)
  self.assertEqual([float(z)for z in a.algebra_loss(p)], [0.,0.,0.,0.])
  self.assertEqual(sum(a.violations(oracle).values()),0)
  q=torch.randn(3,7,7,7,dtype=torch.double,requires_grad=True)
  loss=sum(a.algebra_loss(q.softmax(-1)));loss.backward();self.assertTrue(torch.isfinite(q.grad).all())
 def test_masks_no_inverse_leak(self):
  seen=[]
  for mask in a.MASKS:
   train,hidden=a.split_keys(mask);self.assertEqual(len(train),119);self.assertEqual(len(hidden),28)
   self.assertFalse(set(train)&set(hidden));self.assertTrue(all((o,y,x)in hidden for o,x,y in hidden))
   self.assertTrue(all(x and y and x!=y and (o!='*' or min(x,y)>=2)for o,x,y in hidden))
   self.assertTrue(all(any(k[0]==o and k[1]==x for k in train)for o in a.OPS for x in range(7)))
   seen.append(set(hidden))
  self.assertNotEqual(*seen)
 def test_closure(self):
  for mask in a.MASKS:
   train,hidden=a.split_keys(mask);obs={k:a.local.oracle(*k)for k in train}
   full,trace=a.symbolic_closure(obs)
   self.assertTrue(all(full[k]==a.local.oracle(*k)for k in full))
   self.assertEqual(len(trace),len(full)-len(obs))
   # Re-run with only observed labels; derived pairs reproduce.
   self.assertEqual(a.symbolic_closure(obs),(full,trace))
if __name__=='__main__':unittest.main()
