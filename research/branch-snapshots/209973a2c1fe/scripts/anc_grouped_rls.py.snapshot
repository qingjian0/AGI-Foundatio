import numpy as np

def run(k,v,g):
    d=k.shape[1]; p=np.tile(10*np.eye(g),(d//g,1,1)); m=np.zeros((d,v.shape[1]))
    for x,y in zip(k,v):
        z=np.einsum('bij,bj->bi',p,x.reshape(-1,g)); gain=z/(1+x@z.ravel())
        m+=np.outer(gain.ravel(),y-x@m)
        p-=np.einsum('bi,bj->bij',gain,z)
    return m

if __name__=='__main__':
    for n in (64,256,1024):
        scores=[]
        for seed in range(10):
            r=np.random.default_rng(seed); k=r.normal(size=(n,64)); k/=np.linalg.norm(k,axis=1,keepdims=True); v=r.normal(size=(n,32))
            ref=np.linalg.solve(k.T@k+.1*np.eye(64),k.T@v)
            ms=[run(k,v,g) for g in (1,4,8,16,64)]
            np.testing.assert_allclose(ms[-1],ref,atol=1e-10,rtol=1e-10)
            scores.append([np.mean((k@m-v)**2) for m in ms])
        print(n,np.mean(scores,axis=0))
