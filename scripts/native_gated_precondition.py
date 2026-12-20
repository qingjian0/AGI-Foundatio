import torch


def geometry(k,a,ridge=.1):
    p=torch.zeros_like(k[:,0])
    keys=[]
    for i in range(k.shape[1]):
        p=a[:,i,None]*p+k[:,i].square()
        u=k[:,i]/(p+ridge)
        keys.append(u)
    return torch.stack(keys,1)

def parallel(q,k,v,b,a,s,c):
    u=geometry(k,a)
    ys=[]
    for i in range(0,k.shape[1],c):
        Q,K,U,V=q[:,i:i+c],k[:,i:i+c],u[:,i:i+c],v[:,i:i+c]
        B=b[:,i:i+c,None]
        log=a[:,i:i+c].log().cumsum(-1)
        p=log.exp()
        r=(log[:,:,None]-log[:,None,:]).clamp_max(0).exp().tril()
        U=U/(K*U).sum(-1,keepdim=True).clamp_min(1e-8)
        L=torch.eye(Q.shape[1],device=q.device,dtype=q.dtype)+torch.tril(B*(K@U.transpose(-1,-2))*r,-1)
        E=torch.linalg.solve_triangular(L,B*(V-p[:,:,None]*(K@s)),upper=False,unitriangular=True)
        ys.append(p[:,:,None]*(Q@s)+((Q@U.transpose(-1,-2))*r)@E)
        s=p[:,-1,None,None]*s+U.transpose(-1,-2)@(r[:,-1,:,None]*E)
    return torch.cat(ys,1),s

def recurrent(q,k,v,b,a,s):
    u=geometry(k,a)
    u=u/(k*u).sum(-1,keepdim=True).clamp_min(1e-8)
    ys=[]
    for i in range(k.shape[1]):
        s=a[:,i,None,None]*s
        e=v[:,i]-(k[:,i,None]@s).squeeze(1)
        s=s+u[:,i,:,None]*(b[:,i,None]*e)[:,None,:]
        ys.append((q[:,i,None]@s).squeeze(1))
    return torch.stack(ys,1),s

def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        torch.manual_seed(seed)
        for t in (63,257):
            for c in (16,64):
                q,k,v=[torch.randn(2,t,16,dtype=torch.float64) for _ in range(3)]
                k=torch.nn.functional.normalize(k,dim=-1)
                b=torch.rand(2,t,dtype=q.dtype)
                a=.9+.1*torch.rand_like(b)
                s=torch.randn(2,16,16,dtype=q.dtype)
                args=[x.requires_grad_() for x in (q,k,v,b,a,s)]
                def run(fn):
                    y,h=fn(*args)  # noqa: B023
                    g=torch.autograd.grad(y.square().mean()+h.square().mean(),args)  # noqa: B023
                    return (y,h,*g)
                for actual,z in zip(run(recurrent),run(lambda *values:parallel(*values,c))):  # noqa: B023
                    torch.testing.assert_close(actual,z,atol=1e-8,rtol=1e-8)
                print({"seed": seed,"length": t,"chunk": c,"passed": True},flush=True)
if __name__=="__main__":main()
