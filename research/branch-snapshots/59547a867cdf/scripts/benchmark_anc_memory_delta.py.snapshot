"""Synthetic equal-state associative memory diagnostic, not model training."""
import numpy as np

def benchmark():
    for n in [16,64,256,1024]:
        scores=[]
        for seed in range(10):
            r=np.random.default_rng(seed)
            k=r.normal(size=(n,64))
            k/=np.linalg.norm(k,axis=1,keepdims=True)
            v=r.normal(size=(n,32))
            a=k.T@v
            b=np.zeros_like(a)
            for x,y in zip(k,v):
                b+=np.outer(x,y-x@b)
            scores.append([np.mean((k@m-v)**2) for m in [a,b]])
        print(n,np.mean(scores,axis=0))

if __name__=="__main__":
    benchmark()
