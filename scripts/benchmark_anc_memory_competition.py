import numpy as np
for n in [16,64,256,1024]:
    s=[]
    for seed in range(10):
        r=np.random.default_rng(seed)
        k=r.normal(size=(n,64))
        k/=np.linalg.norm(k,axis=1,keepdims=True)
        v=r.normal(size=(n,32))
        a=k.T@v
        b=np.zeros_like(a)
        for x,y in zip(k,v):
            b+=np.outer(x,y-x@b)
        c=np.linalg.solve(k.T@k+0.1*np.eye(64),a)
        s.append([np.mean((k@m-v)**2) for m in [a,a/(1+(n-1)/64),b,c]])
    print(n,np.mean(s,axis=0))
