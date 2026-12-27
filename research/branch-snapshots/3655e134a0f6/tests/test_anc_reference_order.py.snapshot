import unittest
import torch
from agi_ai.anc_omega import ANCOmegaModel,ANCOmegaConfig,anc_omega_parameter_count
def candidate():
 c=ANCOmegaConfig(32,8,64,2,64,.8,1,1.)
 n=anc_omega_parameter_count(c)
 return dict(family='anc_omega',parameter_target=n,parameter_tolerance_pct=0.,factors=dict(recurrent_update='grouped_tanh_exact',position='recurrent_order',depth=c.layer_count,context=c.context_length,hidden_width=c.hidden_width,group_dim=c.group_dim,feed_forward_width=c.feed_forward_width,contraction_bound=c.contraction_bound))
class Integration(unittest.TestCase):
 def test_backend(self):
  torch.set_num_threads(2);torch.manual_seed(47)
  a=ANCOmegaModel(candidate(),activation_checkpoint_chunk_size=17)
  b=ANCOmegaModel(candidate(),activation_checkpoint_chunk_size=17)
  b.load_state_dict(a.state_dict());b.use_reference_order_adjoint()
  self.assertEqual(a.parameter_manifest()['solution']['backend'],'torch_serial')
  self.assertEqual(b.parameter_manifest()['solution']['backend'],'reference_order_cpu_vjp')
  x=torch.randint(0,256,(2,93))
  z=[]
  for m in (a,b):
   opt=torch.optim.AdamW(m.parameters(),lr=3e-5,foreach=False);state=None;loss=0
   for i in range(0,x.size(1)-1,31):
    with torch.autocast('cpu',dtype=torch.bfloat16):
     y,state=m(x[:,i:min(i+31,x.size(1)-1)],state,return_state=True);loss+=torch.nn.functional.cross_entropy(y.flatten(0,1),x[:,i+1:i+1+y.size(1)].flatten())
   loss.backward();g=[p.grad.clone()for p in m.parameters()];opt.step();z.append((loss.detach(),g,m.state_dict(),opt.state_dict()))
  self.assertTrue(torch.equal(z[0][0],z[1][0]))
  self.assertTrue(all(torch.equal(u,v)for u,v in zip(z[0][1],z[1][1])))
  self.assertTrue(all(torch.equal(v,z[1][2][k])for k,v in z[0][2].items()))
  for k,s in z[0][3]['state'].items():
   self.assertTrue(all(torch.equal(v,z[1][3]['state'][k][n])for n,v in s.items()))
  b.use_tree_adjoint();self.assertEqual(b.parameter_manifest()['solution']['backend'],'serial_tree_vjp')
  b.use_reference_order_adjoint();self.assertEqual(b.parameter_manifest()['solution']['backend'],'reference_order_cpu_vjp')
  b.use_reference_order_adjoint(False);self.assertEqual(b.parameter_manifest()['solution']['backend'],'torch_serial')
if __name__=='__main__':unittest.main()
