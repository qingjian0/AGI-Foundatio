import unittest,torch
from agi_ai.anc_omega import grouped_tanh_scan
from agi_ai.anc_omega import reference_order_scan
class TestReferenceOrder(unittest.TestCase):
 def test_bitwise_value_vjp(self):
  torch.set_num_threads(2)
  count=0
  for seed in (11,29,47):
   torch.manual_seed(seed)
   for b,t,g,d in [(1,1,1,4),(1,15,7,16),(4,33,127,16),(1,256,127,16),(2,1,2,8),(3,17,5,8)]:
    for dtype in (torch.float32,torch.float64):
     x=torch.randn(b,t,g,d,dtype=dtype);w=torch.randn(g,d,d,dtype=dtype)*.02;h=torch.randn(b,g,d,dtype=dtype);dy=torch.randn_like(x);dh=torch.randn_like(h)
     result=[]
     for fn in (grouped_tanh_scan,reference_order_scan):
      a=[v.clone().requires_grad_() for v in (x,w,h)];y,z=fn(*a);torch.autograd.backward((y,z),(dy,dh));result.append([y,z,*[v.grad for v in a]])
     for u,v in zip(*result):self.assertTrue(torch.equal(u,v),(seed,dtype,t,float((u-v).abs().max())))
     count+=1
  self.assertEqual(count,36)
 def test_autocast(self):
  for seed in (13,71):
   torch.manual_seed(seed);torch.set_num_threads(2)
   x=torch.randn(4,75,127,16,dtype=torch.bfloat16);w=torch.randn(127,16,16)*.02;h=torch.randn(4,127,16);dy=torch.randn(4,75,127,16);dh=torch.randn_like(h)
   out=[]
   for fn in (grouped_tanh_scan,reference_order_scan):
    a=[v.clone().requires_grad_() for v in (x,w,h)]
    with torch.autocast('cpu',dtype=torch.bfloat16):y,z=fn(*a)
    torch.autograd.backward((y,z),(dy,dh));out.append([y,z,*[v.grad for v in a]])
   self.assertTrue(all(torch.equal(a,b)for a,b in zip(*out)))
 def test_empty_and_chunked(self):
  torch.manual_seed(3);x=torch.randn(2,17,4,8);w=torch.randn(4,8,8)*.02;h=torch.randn(2,4,8)
  y,z=reference_order_scan(x,w,h);a,b=reference_order_scan(x[:,:9],w,h);c,d=reference_order_scan(x[:,9:],w,b)
  torch.testing.assert_close(y,torch.cat((a,c),dim=1),rtol=0,atol=0);torch.testing.assert_close(z,d,rtol=0,atol=0)
  e,f=reference_order_scan(x[:,:0],w,h);self.assertEqual(e.shape[1],0);self.assertTrue(torch.equal(f,h))
if __name__=='__main__':unittest.main()
