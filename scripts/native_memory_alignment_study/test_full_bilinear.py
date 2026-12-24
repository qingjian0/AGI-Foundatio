import unittest
import torch
from full_bilinear import FullBilinear, features, threshold_from_dev, score

class TestReadout(unittest.TestCase):
    def test_shapes_and_swap_reset(self):
        torch.manual_seed(17)
        states=[(torch.randn(4,32),torch.randn(4,8,8)) for _ in range(2)]
        m,h,z=(features(states,a) for a in ("matrix","recurrent","zero"))
        self.assertEqual(m.shape,h.shape)
        self.assertEqual(m.shape,(4,64))
        self.assertEqual(torch.count_nonzero(z).item(),0)
        head=FullBilinear()
        self.assertEqual(sum(p.numel() for p in head.parameters()),2049)
        with torch.no_grad(): head.weight.normal_()
        q=torch.randn(4,2,32);q[1]=q[0];q[3]=q[2]
        data=(m,h,q,torch.tensor([0,1,0,1]))
        a,b,c,_=score(head,data,"matrix")
        torch.testing.assert_close(a.reshape(-1,2,2).flip(1).reshape_as(a),b)
        torch.testing.assert_close(c,torch.zeros_like(c))
        a.sum().backward()
        self.assertTrue(torch.isfinite(head.weight.grad).all())
    def test_threshold_ties(self):
        head=FullBilinear()
        data=(torch.zeros(20,64),torch.zeros(20,64),torch.zeros(20,2,32),torch.zeros(20,dtype=torch.long))
        self.assertEqual(threshold_from_dev(head,{64:data,128:data},"zero"),0.)
if __name__=="__main__":unittest.main()
