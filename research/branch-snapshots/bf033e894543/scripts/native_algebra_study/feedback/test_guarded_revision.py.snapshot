import unittest
from guarded_revision import accept_if_public_improves
import native_feedback as f
class Guard(unittest.TestCase):
 def test_empty_and_valid(self):
  self.assertEqual(accept_if_public_improves('a','b',[],lambda x,c:False),('a',False))
  self.assertEqual(accept_if_public_improves('a','b',[1],lambda x,c:x=='a'),('a',False))
 def test_all_tasks_soundness(self):
  for rows in f.gen().values():
   for t in rows:
    for candidate in f.OPS:
     fb=f.feedback(t,t['op'],'C')
     def check(g,c):return g in f.OPS and f.exec_candidate(t['kind'],g,c[0],c[1])==c[2]
     chosen,changed=accept_if_public_improves(t['op'],candidate,[t['initial'],fb[0]],check)
     self.assertFalse(changed);self.assertEqual(chosen,t['op'])
 def test_only_accept_joint_consistency(self):
  checks=lambda x,c: x==c or x=='ok'
  self.assertEqual(accept_if_public_improves('wrong','one',['one','two'],checks),('wrong',False))
  self.assertEqual(accept_if_public_improves('wrong','ok',['one','two'],checks),('ok',True))
if __name__=='__main__':unittest.main()
