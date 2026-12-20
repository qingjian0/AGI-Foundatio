"""Transfer an INT4 acceptance rule across independently sampled indexes."""
import json

import numpy as np
from jot_compressed import encode, search, unit

N = 4096


def sample(seed):
    rng = np.random.default_rng(seed)
    def noise():
        return unit(rng.standard_normal((N, 32), dtype='f'))
    centers = unit(rng.standard_normal((256, 32), dtype='f'))
    keys = unit(centers.repeat(16, axis=0) + .5*noise())
    siblings = unit(centers[rng.integers(256, size=N)] + .5*noise())
    q = np.vstack([siblings, noise()] + [unit(keys + e*noise()) for e in (.1,.35,.6)])
    top, ids, gap = search(encode(keys, 4), 4, q)
    ok = ids.reshape(5,N) == np.arange(N)
    ok[:2] = False
    return np.column_stack([top, gap, top**2, gap**2, top*gap]), ok


def run(seed):
    train, y = sample(seed)
    mu, sd = train.mean(0), train.std(0)
    def design(x):
        return np.column_stack([np.ones(len(x)), (x-mu)/sd])
    x = design(train)
    w = np.zeros(x.shape[1])
    reg = np.diag([0.,1.,1.,1.,1.,1.])
    for _ in range(25):
        p = 1/(1+np.exp(-np.clip(x@w,-40,40)))
        h = x.T @ ((p*(1-p))[:,None]*x) + reg
        w -= np.linalg.solve(h, x.T@(p-y.ravel()) + reg@w)
    assert np.isfinite(w).all()
    cal, _ = sample(seed+10000)
    test, correct = sample(seed+20000)
    for name, fn in [('top',lambda a:a[:,0]), ('gap',lambda a:a[:,1]),
                     ('joint',lambda a:design(a)@w)]:
        scores = fn(cal).reshape(5,N)[:2]
        # Each negative group may accept at most floor(0.01*N) calibration probes.
        threshold = np.sort(scores,axis=1)[:, -(N//100+1)].max()
        assert ((scores>threshold).sum(1)<=N//100).all()
        accept = fn(test).reshape(5,N)>threshold
        print(json.dumps({'seed': seed,'rule': name, 'false': accept[:2].sum(1).tolist(),
              'hits': (accept & correct)[2:].sum(1).tolist(),
              'wrong': (accept & ~correct)[2:].sum(1).tolist()}),flush=True)


if __name__ == '__main__':
    for seed in (17,29,43):
        run(seed)
