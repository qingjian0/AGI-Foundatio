"""Paired CPU retrieval with 0.5% per-group empirical calibration cap."""
import json
import time

import numpy as np
from jot_compressed import decode, encode, unit

N = 4096


def sample(seed):
    rng = np.random.default_rng(seed)
    def noise():
        return unit(rng.standard_normal((N, 32), dtype='f'))
    centers = unit(rng.standard_normal((256, 32), dtype='f'))
    keys = unit(centers.repeat(16, axis=0) + .5*noise())
    siblings = unit(centers[rng.integers(256, size=N)] + .5*noise())
    q = np.vstack([siblings, noise()] + [unit(keys + e*noise()) for e in (.1,.35,.6)])
    code = encode(keys,4)
    base = decode(code,4)
    delta = np.clip(np.rint((keys-base)*160),-7,7).astype(np.int16)+7
    extra = (16*delta[:,::2]+delta[:,1::2]).astype(np.uint8)
    assert extra.nbytes == code.nbytes == 65536
    def arm(name):
        features, preds, cost = [], [], 0
        for x in np.split(q,80):
            sim = x @ base.T
            idx = np.argpartition(sim,-8,axis=1)[:,-8:]
            coarse = np.take_along_axis(sim,idx,axis=1)
            best = coarse.max(1)
            mask = (best>.78)&(best<.94) if name in ("adaptive","joint") else np.full(len(x),name=="all")
            scores = coarse.copy()
            if mask.any():
                j = idx[mask]
                e = extra[j]
                residual = np.stack([e//16,e%16],-1).reshape(-1,8,32).astype('f')-7
                refined = base[j]+residual/160
                refined /= np.linalg.norm(refined,axis=2,keepdims=True)
                scores[mask] = np.einsum('ij,ikj->ik',x[mask],refined)
                cost += int(mask.sum())
            preds.extend(idx[np.arange(len(x)),scores.argmax(1)])
            sorted_s = np.sort(scores.astype(float),axis=1)
            top = sorted_s[:,-1]
            gap = top-sorted_s[:,-2]
            f = [top,gap,top**2,gap**2,top*gap]
            if name in ("density","joint","all"):
                f.extend([top-sorted_s[:,0],sorted_s[:,:-1].mean(1)])
            features.append(np.column_stack(f))
        ok = np.array(preds).reshape(5,N)==np.arange(N)
        ok[:2] = False
        return np.vstack(features),ok,cost
    return arm


def fit(name, a, b):
    train,y,_ = a(name)
    cal,_,_ = b(name)
    mu, sd = train.mean(0), train.std(0)
    def design(x):
        return np.column_stack([np.ones(len(x)), (x-mu)/sd])
    x = design(train)
    w = np.zeros(x.shape[1])
    reg = np.diag([0.]+[1.]*train.shape[1])
    for _ in range(25):
        p = 1/(1+np.exp(-np.clip(x@w,-40,40)))
        h = x.T @ ((p*(1-p))[:,None]*x) + reg
        w -= np.linalg.solve(h, x.T@(p-y.ravel()) + reg@w)
    assert np.isfinite(w).all()
    scores = (design(cal)@w).reshape(5,N)[:2]
    threshold = np.sort(scores,axis=1)[:, -(N//200+1)].max()
    assert ((scores>threshold).sum(1)<=N//200).all()
    def predict(c):
        start = time.perf_counter()
        test,correct,cost = c(name)
        accept = (design(test)@w).reshape(5,N)>threshold
        us = (time.perf_counter()-start)*1e6/len(test)
        return us, {'rule': name,'cost': cost,'false': accept[:2].sum(1).tolist(),
            'hits': (accept & correct)[2:].sum(1).tolist(),
            'wrong': (accept & ~correct)[2:].sum(1).tolist()}
    return predict


if __name__ == "__main__":
    for seed in (71,83,97):
        a,b,c = [sample(seed+i) for i in (0,10000,20000)]
        names = ["density","adaptive","joint","all"]
        models = {m:fit(m,a,b) for m in names}
        warm = {m:models[m](c)[1] for m in names}
        times = {m:[] for m in names}
        for i in range(4):
            for m in names[i:]+names[:i]:
                us,result = models[m](c)
                assert result == warm[m]
                times[m].append(us)
        for m in names:
            print(json.dumps(dict(seed=seed,us=float(np.median(times[m])),**warm[m])),flush=True)
