import numpy as np
for n in (64,256,1024):
    scores=[]
    for seed in range(10):
        r=np.random.default_rng(seed); k=r.normal(size=(n,64)); k/=np.linalg.norm(k,axis=1,keepdims=True); v=r.normal(size=(n,32))
        a=k.T@v/(1+(n-1)/64)
        m=np.zeros((64,32)); p=np.full(64,10.)
        for x,y in zip(k,v):
            z=p*x; g=z/(1+x@z); m+=np.outer(g,y-x@m); p-=g*z
        scores.append([np.mean((k@a-v)**2),np.mean((k@m-v)**2)])
    print(n,np.mean(scores,axis=0))
