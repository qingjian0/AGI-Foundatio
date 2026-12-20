import numpy as np

def run(k,v,b):
    n,d=k.shape; m=np.zeros((d,v.shape[1])); p=np.tile(np.eye(b)*10,(d//b,1,1))
    for x,y in zip(k,v):
        z=(p@x.reshape(-1,b,1)).reshape(-1); g=z/(1+x@z)
        m+=np.outer(g,y-x@m)
        p-=np.einsum('bi,bj->bij',g.reshape(-1,b),z.reshape(-1,b))
    return np.mean((k@m-v)**2)
if __name__=='__main__':
    for n in (64,256,1024):
        scores=[]
        for seed in range(10):
            r=np.random.default_rng(seed); k=r.normal(size=(n,64)); k/=np.linalg.norm(k,axis=1,keepdims=True); v=r.normal(size=(n,32))
            scores.append([run(k,v,b) for b in (1,4,8,16,64)])
        print(n,np.mean(scores,axis=0))
