import numpy as np

def run(k,v,b):
    d=k.shape[1]; p=np.tile(np.eye(b)*10,(d//b,1,1)); m=np.zeros((d,v.shape[1]))
    for x,y in zip(k,v):
        q=x.reshape(-1,b); z=np.einsum('gij,gj->gi',p,q); g=z/(1+np.sum(q*z)); m+=np.outer(g.ravel(),y-x@m); p-=g[:,:,None]*z[:,None,:]
    return np.mean((k@m-v)**2)
if __name__=='__main__':
    for n in (64,256,1024):
        rows=[]
        for seed in range(10):
            r=np.random.default_rng(seed); k=r.normal(size=(n,64)); k/=np.linalg.norm(k,axis=1,keepdims=True); v=r.normal(size=(n,32))
            rows.append([np.mean((k@(k.T@v/(1+(n-1)/64))-v)**2)]+[run(k,v,b) for b in (1,4,8,16,64)])
        print(n,np.mean(rows,axis=0))
