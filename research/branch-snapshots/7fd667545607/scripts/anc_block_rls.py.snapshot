import numpy as np

def fit(k,v,g):
    d=k.shape[1]; m=np.zeros((d,v.shape[1])); p=np.tile(10*np.eye(g),(d//g,1,1))
    for x,y in zip(k,v):
        z=x.reshape(-1,g); u=np.einsum('bij,bj->bi',p,z); gain=u/(1+np.sum(z*u))
        m+=np.outer(gain.ravel(),y-x@m)
        p-=gain[:,:,None]*u[:,None,:]
    return m

if __name__=='__main__':
    for n in (64,256,1024):
        scores=[]
        for seed in range(10):
            r=np.random.default_rng(seed); k=r.normal(size=(n,64)); k/=np.linalg.norm(k,axis=1,keepdims=True); v=r.normal(size=(n,32))
            scores.append([np.mean((k@fit(k,v,g)-v)**2) for g in (1,4,16,64)])
        print(n,np.mean(scores,axis=0))
