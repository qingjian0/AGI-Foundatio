import torch
from native_decoupled_head import Memory
from torch.nn.functional import normalize


def scan(m,x,state=None):
    b,t,d=x.shape
    q,k,v,a,e,w=m.proj(x).float().reshape(b,t,6,m.h,m.p).unbind(2)
    q,k=normalize(q,dim=-1),normalize(k,dim=-1)
    a,e,w=a.sigmoid(),e.sigmoid(),w.sigmoid()
    if not m.independent:w=e
    u=e.sqrt()*k
    A=torch.eye(m.p,device=x.device)-u[...,None]*u[...,None,:]
    Z=k[...,None]*(w*v)[...,None,:]
    if state is not None:Z=torch.cat((Z[:,:1]+(A[:,:1]@state[:,None])*a[:,:1,:,None,:],Z[:,1:]),1)
    step=1
    while step<t:
        tail=A[:,step:]@A[:,:-step]
        z=Z[:,step:]+(A[:,step:]@Z[:,:-step])*a[:,step:,:,None,:]
        decay=a[:,step:]*a[:,:-step]
        A=torch.cat((A[:,:step],tail),1)
        Z=torch.cat((Z[:,:step],z),1)
        a=torch.cat((a[:,:step],decay),1)
        step*=2
    return (q[...,None]*Z).sum(-2).reshape(b,t,d),Z[:,-1]

def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        for heads in (1,4,8):
            for independent in (False,True):
                torch.manual_seed(seed)
                m=Memory(32,heads,independent)
                for t in (1,7,33):
                    x=torch.randn(2,t,32,requires_grad=True)
                    s=torch.randn(2,heads,32//heads,32//heads,requires_grad=True)
                    y,z=m(x,s);a,b=scan(m,x,s)
                    torch.testing.assert_close(y,a,atol=3e-5,rtol=3e-5)
                    torch.testing.assert_close(z,b,atol=3e-5,rtol=3e-5)
                    args=(x,s,*m.parameters())
                    g=torch.autograd.grad(y.square().mean()+z.square().mean(),args)
                    h=torch.autograd.grad(a.square().mean()+b.square().mean(),args)
                    for i,j in zip(g,h):torch.testing.assert_close(i,j,atol=5e-5,rtol=5e-5)
                    print({"seed": seed,"heads": heads,"independent": independent,"length": t},flush=True)
if __name__=="__main__":main()
