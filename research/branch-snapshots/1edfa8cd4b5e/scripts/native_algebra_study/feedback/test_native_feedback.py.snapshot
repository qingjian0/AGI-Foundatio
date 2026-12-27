import unittest
from unittest.mock import patch
import native_feedback as f
class FeedbackTests(unittest.TestCase):
 def test_hidden_rule_equivalence(self):
  for kind in f.KINDS:
   for op in f.OPS:
    t={'kind':kind,'op':op}
    for guess in f.OPS: self.assertEqual(f.grade(t,guess),op==guess)
 def test_split_and_pairs(self):
  d=f.gen();ids=[t['id']for rows in d.values()for t in rows];self.assertEqual(len(ids),len(set(ids)))
  self.assertEqual(d,f.gen())
  for rows in d.values():
   for t in rows:
    self.assertGreaterEqual(len(f.candidates(t['kind'],[t['initial']])),2)
    for guess in f.OPS:
     c=f.feedback(t,guess,'C');self.assertIn(c[0],t['public_pool'])
     self.assertEqual(c[1],f.exec_candidate(t['kind'],guess,c[0][0],c[0][1]))
     if any(f.exec_candidate(t['kind'],guess,a,b)!=y for a,b,y in t['public_pool']):self.assertNotEqual(c[1],c[0][2])
    self.assertEqual(len({len(f.revise_prompt(t,'a',arm))for arm in 'BCD'}),1)
 def test_feedback_does_not_call_hidden_grade(self):
  t=f.gen()['train'][0]
  with patch.object(f,'grade',side_effect=AssertionError('hidden scorer invoked')):
   for arm in 'BCD':f.revise_prompt(t,'a',arm)
 def test_batch(self):
  t=f.gen()['train'][0];p=[f.revise_prompt(t,'a',arm)for arm in 'BCD'];x,y=f.batch(p,[t['op']]*3);self.assertEqual(x.shape,(3,40));self.assertEqual(int((y!=-100).sum()),6)
if __name__=='__main__':unittest.main()
