import numpy as np

def rls(k,v,alpha=.1):
    p=np.eye(k.shape[1])/alpha
    m=np.zeros((k.shape[1],v.shape[1]))
    for x,y in zip(k,v):
        z=p@x
        g=z/(1+x@z)
        m+=np.outer(g,y-x@m)
        p-=np.outer(g,z)
        p=(p+p.T)*.5
    return m,p

if __name__=='__main__':
    for n in (16,64,256,1024):
        errors=[]
        for seed in range(10):
            rng=np.random.default_rng(seed)
            k=rng.normal(size=(n,64)); k/=np.linalg.norm(k,axis=1,keepdims=True)
            v=rng.normal(size=(n,32))
            m,p=rls(k,v)
            ref=np.linalg.solve(k.T@k+.1*np.eye(64),k.T@v)
            errors.append(np.max(np.abs(m-ref)))
            np.testing.assert_allclose(m,ref,atol=1e-11,rtol=1e-11)
            assert np.linalg.eigvalsh(p).min()>0
        print(n,max(errors))
