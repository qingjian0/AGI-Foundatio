import numpy as np

def normalize(m):
    return m / np.maximum(np.max(np.abs(m), axis=(-2,-1), keepdims=True), np.finfo(m.dtype).tiny)

def scan(m,h0):
    p=normalize(m.copy()); k=1
    while k<len(p):
        p[k:]=normalize(p[k:] @ p[:-k]); k*=2
    v=p @ np.stack([h0,np.ones_like(h0)],axis=-1)[...,None]
    return v[...,0,0]/v[...,1,0]

def serial(m,h):
    out=[]
    for a in m:
        h=(a[...,0,0]*h+a[...,0,1])/(a[...,1,0]*h+a[...,1,1]); out.append(h)
    return np.array(out)

if __name__=='__main__':
    for dtype in (np.float32,np.float64):
        errors=[]
        for seed in range(5):
            for n in (1,17,128,1024,8192):
                r=np.random.default_rng(seed); m=r.uniform(.1,1,(n,8,2,2)).astype(dtype); h=r.uniform(.1,1,8).astype(dtype)
                err=float(np.max(np.abs(scan(m,h)-serial(m,h)))); errors.append(err)
                assert err < (1e-5 if dtype==np.float32 else 1e-12),err
        print(dtype.__name__,len(errors),'PASS',max(errors))
