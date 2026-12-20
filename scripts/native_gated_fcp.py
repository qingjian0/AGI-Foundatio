import time

import torch


def recurrent(q,k,v,b,a,s):
    ys=[]
    for i in range(q.shape[1]):
        s=s*a[:,i,None,None]
        ki=k[:,i]
        e=v[:,i]-(ki[:,None]@s).squeeze(1)
        s=s+ki[:,:,None]*(b[:,i,None]*e)[:,None,:]
        ys.append((q[:,i,None]@s).squeeze(1))
    return torch.stack(ys,1),s

def chunk(q,k,v,b,a,s,c=32):
    ys=[]
    for i in range(0,q.shape[1],c):
        Q,K,V=q[:,i:i+c],k[:,i:i+c],v[:,i:i+c]
        B=b[:,i:i+c,None]
        A=a[:,i:i+c]
        n=Q.shape[1]
        log=A.log().cumsum(-1)
        p=log.exp()
        r=(log[:,:,None]-log[:,None,:]).clamp_max(0).exp().tril()
        L=torch.eye(n,device=q.device,dtype=q.dtype)+torch.tril(B*(K@K.transpose(-1,-2))*r,-1)
        E=torch.linalg.solve_triangular(L,B*(V-p[:,:,None]*(K@s)),upper=False,unitriangular=True)
        ys.append(p[:,:,None]*(Q@s)+((Q@K.transpose(-1,-2))*r)@E)
        s=p[:,-1,None,None]*s+K.transpose(-1,-2)@(r[:,-1,:,None]*E)
    return torch.cat(ys,1),s

def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        torch.manual_seed(seed)
        for t in (63,257,1025):
            for c in (16,32,64):
                q,k,v=[torch.randn(2,t,32,dtype=torch.float64) for _ in range(3)]
                q,k=[torch.nn.functional.normalize(x,dim=-1) for x in (q,k)]
                b=torch.rand(2,t,dtype=q.dtype)
                a=.85+.15*torch.rand_like(b)
                s=torch.randn(2,32,32,dtype=q.dtype)
                args=[x.requires_grad_() for x in (q,k,v,b,a,s)]
                def run(fn):
                    start=time.perf_counter()
                    y,h=fn(*args)  # noqa: B023
                    g=torch.autograd.grad(y.square().mean()+h.square().mean(),args)  # noqa: B023
                    return (y,h,*g),time.perf_counter()-start
                ref,rt=run(recurrent)
                out,ct=run(lambda *x:chunk(*x,c=c))  # noqa: B023
                for x,z in zip(out,ref):torch.testing.assert_close(x,z,atol=1e-8,rtol=1e-8)
                print({"seed": seed,"length": t,"chunk": c,"speedup": rt/ct},flush=True)
if __name__=="__main__":main()
