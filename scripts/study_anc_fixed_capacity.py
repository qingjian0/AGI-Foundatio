"""Fixed-width memory diagnostic, five seeds, no model training claim."""
import numpy as np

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
        r=m.copy()
        p=np.eye(32)*100
        for a,b in zip(k,v):
            m+=np.outer(a,b-a@m)
            pk=p@a
            g=pk/(1+a@pk)
            r+=np.outer(g,b-a@r)
            p-=np.outer(g,pk)
        ridge=np.linalg.solve(k.T@k+.01*np.eye(32),k.T@v)
        np.testing.assert_allclose(r,ridge,atol=1e-9,rtol=1e-9)
        rows.append([np.mean(np.all(np.sign(q@x)==v,axis=1)) for x in (m,r,ridge)])
    print(n,np.mean(rows,axis=0))
