"""Work-efficient inclusive affine scan; NumPy reference."""
import numpy as np

def scan(a,b,h0):
    if len(b)==0: raise ValueError("empty scan")
    if len(b)==1: return b+np.einsum("...ij,...j->...i",a,h0)
    n=len(b)//2
    l=a[:2*n:2]; r=a[1:2*n:2]
    c=r@l
    d=b[1:2*n:2]+np.einsum("...ij,...j->...i",r,b[:2*n:2])
    odd=scan(c,d,h0)
    out=np.empty_like(b)
    out[1:2*n:2]=odd
    prev=np.concatenate((h0[None],odd),axis=0)[:len(b[::2])]
    out[::2]=b[::2]+np.einsum("...ij,...j->...i",a[::2],prev)
    return out

if __name__=="__main__":
    rng=np.random.default_rng(47)
    for t in (1,2,3,17,128,511,4096):
        a=rng.normal(size=(t,2,3,3))*.15
        b=rng.normal(size=(t,2,3))
        h=rng.normal(size=(2,3))
        y=[]
        for ai,bi in zip(a,b):
            h=bi+np.einsum("...ij,...j->...i",ai,h)
            y.append(h)
        # Recover original initial state using a separate reproducible trial.
        h0=rng.normal(size=(2,3))
        h=h0; y=[]
        for ai,bi in zip(a,b):
            h=bi+np.einsum("...ij,...j->...i",ai,h)
            y.append(h)
        np.testing.assert_allclose(scan(a,b,h0),y,rtol=1e-12,atol=1e-12)
    print("7 scan parity cases passed")
