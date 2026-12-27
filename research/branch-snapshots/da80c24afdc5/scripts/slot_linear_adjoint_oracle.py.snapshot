"""Independent linear-work slot adjoint oracle; CPU NumPy, not a GPU kernel."""
import numpy as np

def forward(ids,v,b,s):
    s=s.copy()
    prev=np.empty_like(v)
    rows=np.arange(len(ids))
    for t in range(ids.shape[1]):
        j=ids[:,t]
        prev[:,t]=s[rows,j]
        s[rows,j]=(1-b[:,t])*prev[:,t]+b[:,t]*v[:,t]
    return s,prev

def backward(ids,v,b,prev,g):
    g=g.copy()
    gv=np.empty_like(v)
    gb=np.empty_like(b)
    rows=np.arange(len(ids))
    for t in reversed(range(ids.shape[1])):
        j=ids[:,t]
        q=g[rows,j].copy()
        gv[:,t]=b[:,t]*q
        gb[:,t]=(q*(v[:,t]-prev[:,t])).sum(-1,keepdims=True)
        g[rows,j]=(1-b[:,t])*q
    return gv,gb,g

def run():
    peak=0.
    count=0
    for seed in (17,29,43):
        r=np.random.default_rng(seed)
        for n,t in ((1,17),(8,0),(8,31),(32,129),(512,257)):
            ids=r.integers(n,size=(2,t))
            v=r.normal(size=(2,t,4))
            b=r.random((2,t,1))
            b[:,::5]=1
            b[:,1::5]=0
            s=r.normal(size=(2,n,4))
            y,p=forward(ids,v,b,s)
            g=r.normal(size=y.shape)
            grads=backward(ids,v,b,p,g)
            directions=[r.normal(size=x.shape) for x in (v,b,s)]
            analytic=sum(np.sum(a*d) for a,d in zip(grads,directions))
            h=1e-5
            plus=forward(ids,*[a+h*d for a,d in zip((v,b,s),directions)])[0]
            minus=forward(ids,*[a-h*d for a,d in zip((v,b,s),directions)])[0]
            fd=np.sum((plus-minus)*g)/(2*h)
            err=abs(fd-analytic)
            assert err<=1e-6,(seed,n,t,err)
            peak=max(peak,err)
            count+=1
    print(dict(cases=count,max_directional_error=peak))
if __name__=="__main__":
    run()
