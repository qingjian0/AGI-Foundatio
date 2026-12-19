"""CPU shortlist benchmark; learned spherical IVF, no generator labels in index."""
import json
from time import perf_counter
import numpy as np
from jot_compressed import unit, encode, decode


def run(n, seed):
    rng = np.random.default_rng(seed)
    def noise(k):
        return unit(rng.standard_normal((k,32),dtype='f'))
    keys = unit(noise(256)[rng.integers(256,size=n)] + .5*noise(n))
    truth = rng.choice(n,512,replace=False)
    q = unit(keys[truth]+.6*noise(len(truth)))
    code = encode(keys,4)
    base = decode(code,4)
    start = perf_counter()
    train = base[rng.choice(n,16384,replace=False)]
    centers = train[:256].copy()
    for _ in range(10):
        ids = (train @ centers.T).argmax(1)
        sums = np.zeros_like(centers)
        np.add.at(sums,ids,train)
        used = np.linalg.norm(sums,axis=1)>0
        centers[used] = unit(sums[used])
    labels = np.concatenate([(x @ centers.T).argmax(1) for x in np.array_split(base,16)])
    order = labels.argsort().astype(np.int32)
    ends = np.bincount(labels,minlength=256).cumsum()[:-1]
    lists = np.split(base[order],ends)
    lookup = np.split(order,ends)
    build = perf_counter()-start

    def search(p):
        start = perf_counter()
        out = []
        count = 0
        if not p:
            for x in np.split(q,8):
                out.extend((x @ base.T).argmax(1))
            count = n*len(q)
        else:
            probes = np.argpartition(-(q @ centers.T),p-1,axis=1)[:,:p]
            for x, group in zip(q,probes):
                pool = np.concatenate([lists[i] for i in group])
                ids = np.concatenate([lookup[i] for i in group])
                count += len(ids)
                out.append(ids[(pool @ x).argmax()])
        return np.asarray(out), (perf_counter()-start)*1e6/len(q), count/len(q)

    modes = [0,1,4,16,32]
    refs = {p:search(p) for p in modes}
    times = {p:[] for p in modes}
    for i in range(len(modes)):
        for p in modes[i:]+modes[:i]:
            pred,us,_ = search(p)
            assert np.array_equal(pred,refs[p][0])
            times[p].append(us)
    for p in modes:
        pred,_,count = refs[p]
        print(json.dumps(dict(seed=seed,n=n,p=p,build_s=build,scanned=count,
              us=float(np.median(times[p])),correct=int((pred==truth).sum()),
              agree=int((pred==refs[0][0]).sum()))),flush=True)


if __name__ == "__main__":
    for seed in (17,29,43):
        for n in (16384,65536,100000):
            run(n,seed)
