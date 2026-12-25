import numpy as np


def run():
    for n in (16,32,64,128,256):
        rows=[]
        for seed in (17,29,53,71,101):
            rng=np.random.default_rng(seed)
            k=rng.normal(size=(n,32))
            k/=np.linalg.norm(k,axis=1,keepdims=True)
            v=rng.choice([-1.,1.],size=(n,16))
            q=k+.05*rng.normal(size=k.shape)
            q/=np.linalg.norm(q,axis=1,keepdims=True)
            m=np.zeros((32,16))
            a=.01*np.eye(32)
            b=m.copy()
            for x,y in zip(k,v):
                m+=np.outer(x,y-x@m)
                a=.98*a+np.outer(x,x)+.0002*np.eye(32)
                b=.98*b+np.outer(x,y)
            w=.98**np.arange(n-1,-1,-1)
            f=np.linalg.solve(a,b)
            np.testing.assert_allclose(f,np.linalg.solve(k.T@(w[:,None]*k)+.01*np.eye(32),k.T@(w[:,None]*v)),atol=1e-9,rtol=1e-9)
            r=np.linalg.solve(k.T@k+.01*np.eye(32),k.T@v)
            rows.append([np.mean(np.all(np.sign(q@z)==v,axis=1)) for z in (m,r,f)])
        print(n,np.mean(rows,axis=0))

if __name__=="__main__":
    run()
