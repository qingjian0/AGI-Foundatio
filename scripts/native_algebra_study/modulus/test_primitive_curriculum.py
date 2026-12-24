import unittest,torch
import study_primitive_curriculum as s
class Primitive(unittest.TestCase):
 def test_equal_shape_labels(self):
  keys=[(14,'*',13,13),(7,'+',6,6)]
  for t in s.TASKS:
   x,y=s.batch(keys,[t,t]);self.assertEqual(x.shape,(2,13));self.assertEqual(int((y!=-100).sum()),8)
 def test_budget(self):
  for arm in s.ARMS:
   tasks=sum([s.task_schedule(arm,i,10)for i in range(10)],[])
   self.assertEqual(len(tasks),320)
   if arm!='direct':self.assertEqual(tasks.count('full'),160);self.assertEqual(tasks.count('raw'),80);self.assertEqual(tasks.count('remainder'),80)
 def test_generation_invalid(self):
  class Fixed:
   def eval(self):pass
   def __call__(self,x):
    z=torch.zeros(x.shape[0],x.shape[1],256);z[:,-1,33]=1;return z,None
  m,r=s.ev(Fixed(),[(7,'+',1,1)])
  self.assertEqual(m['all']['full_ok'],0);self.assertEqual(m['all']['composed_ok'],0);self.assertIsNone(r[0]['composed'])
if __name__=='__main__':unittest.main()
