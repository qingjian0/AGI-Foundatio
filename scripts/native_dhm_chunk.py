import torch
from native_decoupled_head import Memory
from torch.nn.functional import normalize


def chunk(m,x,state=None,size=16):
    b,t,d=x.shape
    q,k,v,a,e,w=m.proj(x).float().reshape(b,t,6,m.h,m.p).unbind(2)
    q,k=normalize(q,dim=-1),normalize(k,dim=-1)
    a,e,w=a.sigmoid(),e.sigmoid(),w.sigmoid()
    if not m.independent:w=e
    s=x.new_zeros(b,m.h,m.p,m.p,dtype=torch.float32) if state is None else state
    out=[]
    for start in range(0,t,size):
        Q,K,V,A,U=[z[:,start:start+size].transpose(1,2) for z in (q,k,w*v,a,e.sqrt()*k)]
        n=Q.size(-2)
        i=torch.arange(n,device=x.device)
        log=A.clamp_min(torch.finfo(A.dtype).tiny).log().cumsum(-2)
        R=(log.unsqueeze(-2)-log.unsqueeze(-3)).clamp_max(0).exp()
        R=R*(i[:,None]>=i[None,:])[...,None]
        P=A.cumprod(-2)
        uk=U@K.transpose(-1,-2)
        uu=U@U.transpose(-1,-2)
        strict=(i[:,None]>i[None,:])
        rhs=(U@s)*P+torch.einsum("bhij,bhijv,bhjv->bhiv",uk*strict,R,V)
        L=(uu*strict).unsqueeze(-1)*R
        L=L.permute(0,1,4,2,3)
        E=torch.linalg.solve_triangular(L+torch.eye(n,device=x.device),rhs.transpose(-1,-2).unsqueeze(-1),upper=False,unitriangular=True).squeeze(-1).transpose(-1,-2)
        y=(Q@s)*P+torch.einsum("bhij,bhijv,bhjv->bhiv",Q@K.transpose(-1,-2),R,V)-torch.einsum("bhij,bhijv,bhjv->bhiv",Q@U.transpose(-1,-2),R,E)
        s=s*P[:,:,-1,None,:]+K.transpose(-1,-2)@(R[:,:,-1]*V)-U.transpose(-1,-2)@(R[:,:,-1]*E)
        out.append(y.transpose(1,2).reshape(b,n,d))
    return torch.cat(out,1),s

def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        for heads in (1,4,8):
            for independent in (False,True):
                torch.manual_seed(seed)
                m=Memory(32,heads,independent)
                for size in (1,7,16,32):
                    x=torch.randn(2,33,32,requires_grad=True)
                    s=torch.randn(2,heads,32//heads,32//heads,requires_grad=True)
                    y,z=m(x,s);a,b=chunk(m,x,s,size)
                    torch.testing.assert_close(y,a,atol=3e-5,rtol=3e-5)
                    torch.testing.assert_close(z,b,atol=3e-5,rtol=3e-5)
                    args=(x,s,*m.parameters())
                    g=torch.autograd.grad(y.square().mean()+z.square().mean(),args)
                    h=torch.autograd.grad(a.square().mean()+b.square().mean(),args)
                    for j,k in zip(g,h):torch.testing.assert_close(j,k,atol=5e-5,rtol=5e-5)
                    print({"seed": seed,"heads": heads,"independent": independent,"size": size},flush=True)
if __name__=="__main__":main()
