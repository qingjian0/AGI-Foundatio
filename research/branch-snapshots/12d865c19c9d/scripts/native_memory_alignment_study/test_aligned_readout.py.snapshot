import unittest,torch
import aligned_readout as a
class Alignment(unittest.TestCase):
 def test_equal_budget_and_controls(self):
  h=torch.randn(4,4,8);s=torch.randn(4,8,8);words=torch.randn(4,2,32);states=((h,s),(h,s));head=a.Readout()
  self.assertEqual(sum(x.numel()for x in head.parameters()),396)
  for arm in ('matrix','recurrent'):
   v=head(states,words,arm);self.assertEqual(v.shape,(4,2))
   torch.testing.assert_close(v.flip(1),head(states,words.flip(1),arm))
   self.assertTrue(torch.equal(head(states,words,arm,'reset'),torch.zeros_like(v)))
   torch.testing.assert_close(head(states,words,arm,'swap'),head(((h.reshape(2,2,4,8).flip(1).reshape_as(h),s.reshape(2,2,8,8).flip(1).reshape_as(s)),)*2,words,arm))
 def test_random_native_forward(self):
  torch.manual_seed(3);torch.set_num_threads(1);model=a.qr.cp.model();a.qr.cp.setfloor(model,0.99);head=a.Readout()
  p=torch.randint(0,256,(4,32));w=torch.randint(0,256,(8,7));y=torch.tensor([0,1,1,0])
  for arm in ('matrix','recurrent'):
   z=a.forward(model,head,p,w,arm);loss=torch.nn.functional.cross_entropy(z,y);loss.backward()
   self.assertTrue(torch.isfinite(loss));self.assertTrue(all(t.grad is None or torch.isfinite(t.grad).all() for t in model.parameters()))
   self.assertGreater(sum(float(t.grad.abs().sum())for t in head.parameters()if t.grad is not None),0.)
   model.zero_grad();head.zero_grad()
 def test_data_and_grad(self):
  r,g,t,m=a.qr.prep();model,_=a.qr.build(17);head=a.Readout();x,w,y=a.batch(r[:2],64,[False,True])
  self.assertEqual(y.tolist(),[0,1,1,0])
  for arm in ('matrix','recurrent','zero'):
   z=a.forward(model,head,x,w,arm);torch.nn.functional.cross_entropy(z,y).backward();self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all()for p in model.parameters()));model.zero_grad();head.zero_grad()
if __name__=='__main__':unittest.main()
