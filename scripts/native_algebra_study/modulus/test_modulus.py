import unittest,torch
import study_modulus as s
class TestModulus(unittest.TestCase):
 def test_split(self):
  a,b,c,g=s.split();self.assertFalse(set(a)&set(b))
  self.assertFalse(set(a)&set(sum(c.values(),[])))
  self.assertEqual(s.split(),s.split())
  self.assertTrue(all((n,o,y,x)in b for n,o,x,y in b))
  for k in a+b+sum(c.values(),[]):
   n,o,x,y=k;p,q,r=s.oracle(k);self.assertEqual(p,q*n+r);self.assertTrue(0<=r<n)
 def test_shape_and_labels(self):
  ks=[(14,'*',13,13),(7,'+',6,6)]
  for arm in s.ARMS:
   x,y=s.batch(ks,arm);self.assertEqual(x.shape,(2,24))
   for k,z in zip(ks,y):self.assertEqual(bytes(z[z!=-100].tolist()),s.answer(k,arm).encode())
 def test_no_oracle_in_generation(self):
  class Fixed:
   def eval(self):pass
   def __call__(self,x):
    z=torch.zeros(x.shape[0],x.shape[1],256);z[:,-1,ord('!')]=1;return z,None
  m,_=s.score(Fixed(),[(7,'+',1,1)],'direct');self.assertEqual(m['all']['answer'],0);self.assertEqual(m['all']['valid'],0)
if __name__=='__main__':unittest.main()
