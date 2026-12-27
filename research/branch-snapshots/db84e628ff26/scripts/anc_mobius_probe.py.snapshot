import numpy as np

def scan(m):
    a=m.copy(); k=1
    while k<len(a):
        z=a[k:]@a[:-k]
        a[k:]=z/np.max(np.abs(z),axis=(-2,-1),keepdims=True)
        k*=2
    return a

def trial(T,seed):
    r=np.random.default_rng(seed); a=r.uniform(.2,.8,(T,16)); b=r.uniform(-.1,.1,(T,16)); c=r.uniform(-.1,.1,(T,16)); m=np.stack([a,b,c,np.ones_like(a)],-1).reshape(T,16,2,2)
    h=r.uniform(-1,1,16); h0=h.copy(); ref=[]
    for i in range(T):
        h=(a[i]*h+b[i])/(c[i]*h+1); ref.append(h.copy())
    p=scan(m); out=(p[...,0,0]*h0+p[...,0,1])/(p[...,1,0]*h0+p[...,1,1]); err=float(np.max(np.abs(out-ref))); assert err<1e-12; return err
if __name__=='__main__':
    errors=[trial(t,s) for t in (1,17,128,1024,8192) for s in (17,29,47)]; print({'cases':len(errors),'max_error':max(errors)})
