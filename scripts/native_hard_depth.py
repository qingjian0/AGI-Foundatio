"""Active-token compaction for tokenwise refinement, not full MoR."""
import torch
from native_omega_core import OmegaLM


@torch.no_grad()
def hard_refine(model,x,threshold=.5):
    shape=x.shape
    flat=x.reshape(-1,shape[-1])
    active=torch.arange(flat.size(0),device=x.device)
    out=torch.empty_like(flat)
    depths=torch.zeros(flat.size(0),device=x.device,dtype=torch.long)
    work=0
    for i in range(model.steps):
        if active.numel()==0:
            break
        flat=flat+model.refine(flat)
        work+=active.numel()
        stop=model.halt(flat).sigmoid().squeeze(-1)>=threshold
        if i==model.steps-1:
            stop=torch.ones_like(stop)
        out[active[stop]]=flat[stop]
        depths[active[stop]]=i+1
        active=active[~stop]
        flat=flat[~stop]
    return out.reshape(shape),depths.reshape(shape[:-1]),work

def smoke():
    torch.manual_seed(17)
    m=OmegaLM().eval()
    x=torch.randn(2,17,32)
    for threshold in (0.,.5,1.):
        y,d,w=hard_refine(m,x,threshold)
        z=x.clone()
        ref=torch.empty_like(x)
        for i in range(m.steps):
            z=z+m.refine(z)
            ref[d==i+1]=z[d==i+1]
        torch.testing.assert_close(y,ref,atol=2e-5,rtol=2e-5)
        assert w==int(d.sum())
        if threshold==0.: assert w==34
        if threshold==1.: assert w==34*m.steps
        print({"threshold": threshold,"updates": w,"dense_updates": 34*m.steps},flush=True)
if __name__=="__main__":
    smoke()
