import numpy as np
for n in (16,64,256,1024):
    errors=[]
    for seed in range(10):
        r=np.random.default_rng(seed)
        k=r.normal(size=(n,64)); k/=np.linalg.norm(k,axis=1,keepdims=True)
        v=r.normal(size=(n,32))
        p=10*np.eye(64); m=np.zeros((64,32))
        for x,y in zip(k,v):
            z=p@x; g=z/(1+x@z)
            m+=np.outer(g,y-x@m)
            p-=np.outer(g,z)
        ref=np.linalg.solve(k.T@k+0.1*np.eye(64),k.T@v)
        np.testing.assert_allclose(m,ref,atol=1e-10,rtol=1e-10)
        errors.append([np.max(np.abs(m-ref)),np.mean((k@m-v)**2)])
    print(n,np.max(np.array(errors)[:,0]),np.mean(np.array(errors)[:,1]))
