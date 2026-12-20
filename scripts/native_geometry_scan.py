import time

import torch


def scan(a,x):
    n=x.shape[1]
    if n==1:return a,x
    m=n//2
    ae,ao=a[:,:2*m:2],a[:,1:2*m:2]
    xe,xo=x[:,:2*m:2],x[:,1:2*m:2]
    ap,xp=scan(ao*ae,ao*xe+xo)
    prev_a=torch.cat((torch.ones_like(a[:,:1]),ap),1)[:,:m]
    prev_x=torch.cat((torch.zeros_like(x[:,:1]),xp),1)[:,:m]
    ea,ex=ae*prev_a,ae*prev_x+xe
    A=torch.stack((ea,ap),2).flatten(1,2)
    X=torch.stack((ex,xp),2).flatten(1,2)
    if n%2:
        A=torch.cat((A,a[:,-1:]*A[:,-1:]),1)
        X=torch.cat((X,a[:,-1:]*X[:,-1:]+x[:,-1:]),1)
    return A,X

def parallel(k,a,p):
    A,X=scan(a.unsqueeze(-1),k.square())
    return X+A*p[:,None]

def recurrent(k,a,p):
    out=[]
    for i in range(k.shape[1]):
        p=a[:,i,None]*p+k[:,i].square()
        out.append(p)
    return torch.stack(out,1)

def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        torch.manual_seed(seed)
        for t in (1,63,257,1025,4097):
            for low in (.01,.99):
                k=torch.randn(2,t,32,dtype=torch.float64,requires_grad=True)
                a=(low+(1-low)*torch.rand(2,t,dtype=k.dtype)).requires_grad_()
                p=torch.rand(2,32,dtype=k.dtype,requires_grad=True)
                args=(k,a,p)
                def run(fn):
                    start=time.perf_counter()
                    y=fn(*args)  # noqa: B023
                    g=torch.autograd.grad(y.square().mean(),args)  # noqa: B023
                    return (y,*g),time.perf_counter()-start
                ref,rt=run(recurrent)
                out,pt=run(parallel)
                for x,z in zip(out,ref):torch.testing.assert_close(x,z,atol=1e-8,rtol=1e-8)
                if t>1:
                    j=t//2
                    first=parallel(k[:,:j],a[:,:j],p)
                    last=parallel(k[:,j:],a[:,j:],first[:,-1])
                    torch.testing.assert_close(torch.cat((first,last),1),out[0],atol=1e-8,rtol=1e-8)
                print({"seed": seed,"length": t,"low": low,"speedup": rt/pt},flush=True)
if __name__=="__main__":main()
