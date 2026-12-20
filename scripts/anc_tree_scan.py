import numpy as np


def scan(A,b,h):
    n=len(b)
    if n == 0:
        return b.copy()
    m=1<<(n-1).bit_length(); d=b.shape[-1]
    a=np.broadcast_to(np.eye(d),(2*m,)+A.shape[1:]).copy(); v=np.zeros((2*m,)+b.shape[1:]); a[m:m+n]=A; v[m:m+n]=b
    k=m//2
    while k:
        l=slice(2*k,4*k,2); r=slice(2*k+1,4*k,2)
        a[k:2*k]=a[r]@a[l]; v[k:2*k]=v[r]+(a[r]@v[l][...,None])[...,0]; k//=2
    p=np.zeros_like(v); p[1]=h; k=1
    while k<m:
        l=slice(2*k,4*k,2); r=slice(2*k+1,4*k,2)
        p[l]=p[k:2*k]; p[r]=v[l]+(a[l]@p[l][...,None])[...,0]; k*=2
    return b+(A@p[m:m+n][...,None])[...,0]

def test():
    worst=0; count=0
    for seed in (17,29,43):
        rng=np.random.default_rng(seed)
        for n in (1,17,128,1024,4096):
            for q in (.3,.85,1.4):
                A=rng.normal(size=(n,3,4,4)); A*=q/np.abs(A).sum(-1).max(-1)[...,None,None]; b=rng.normal(size=(n,3,4)); h=rng.normal(size=(3,4)); out=scan(A,b,h); ref=[]
                for a,x in zip(A,b):
                    h=x+(a@h[...,None])[...,0]; ref.append(h)
                err=np.max(np.abs(out-ref)); worst=max(worst,err); assert err<1e-10; count+=1
    empty=scan(np.empty((0,3,4,4)), np.empty((0,3,4)), np.zeros((3,4)))
    assert empty.shape == (0,3,4)
    print(f'PASS {count} cases plus empty; max error {worst:.6g}')
if __name__=='__main__': test()
