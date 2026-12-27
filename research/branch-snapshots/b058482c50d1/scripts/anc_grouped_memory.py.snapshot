import numpy as np
for n in (64,256,1024):
    scores=[]
    for seed in range(10):
        r=np.random.default_rng(seed); k=r.normal(size=(n,64)); k/=np.linalg.norm(k,axis=1,keepdims=True); v=r.normal(size=(n,32))
        row=[]
        for d in (1,4,16,64):
            p=np.tile(10*np.eye(d),(64//d,1,1)); m=np.zeros((64,32))
            for x,y in zip(k,v):
                q=x.reshape(-1,d); z=np.einsum('gij,gj->gi',p,q); g=z/(1+np.sum(q*z)); m+=np.outer(g.ravel(),y-x@m); p-=np.einsum('gi,gj->gij',g,z)
            row.append(np.mean((k@m-v)**2))
        scores.append(row)
    print(n,np.mean(scores,axis=0))
