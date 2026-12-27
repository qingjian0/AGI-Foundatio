"""Frozen three-seed hard-query diagnostic; same packed IVF as the 100k smoke."""
import json
from time import perf_counter_ns

import numpy as np
from jot_compressed import unit, encode, decode
from jot_ivf import nonempty_probes, regression_empty_clusters

N, D, Q = 100_000, 64, 32
SEEDS = (17, 29, 43)
GROUPS = ("sibling", "diffuse", "near_tie")


def unpack(code):
    return unit(decode(code.reshape(-1,16),4).reshape(-1,D))


def winner(scores, ids):
    return int(ids[scores == scores.max()].min())


def run(seed, group):
    regression_empty_clusters()
    assert winner(np.array([.5,.5,.4]), np.array([12,4,1])) == 4
    rng = np.random.default_rng(seed)
    def noise(n):
        return unit(rng.standard_normal((n,D), dtype=np.float32))
    anchors = noise(128)
    membership = rng.integers(128,size=N)
    original = unit(anchors[membership] + .5*noise(N))
    build_rng = rng
    query_rng = np.random.default_rng(seed + 9000 + GROUPS.index(group))
    query_noise = unit(query_rng.standard_normal((Q,D),dtype=np.float32))
    if group == "sibling":
        # Independently sampled siblings of indexed keys, not perturbations of an item.
        queries = unit(anchors[query_rng.integers(128,size=Q)] + .5*query_noise)
    elif group == "diffuse":
        queries = query_noise
    else:
        # Push independent queries to the original top-1/top-2 decision boundary.
        top = np.argpartition(-(query_noise @ original.T),1,axis=1)[:,:2]
        difference = original[top[:,0]] - original[top[:,1]]
        unit_difference = unit(difference)
        queries = unit(query_noise - (query_noise*unit_difference).sum(1,keepdims=True)
                       * unit_difference + 1e-5*unit_difference)
    margins = np.sort(np.partition(queries @ original.T,-2,axis=1)[:,-2:],axis=1)
    margins = margins[:,1]-margins[:,0]
    assert np.isfinite(margins).all()
    if group == "near_tie":
        assert int((margins<=1e-4).sum())>=24
    rng = build_rng
    code = encode(original,4)
    decoded = unpack(code)
    centers = decoded[rng.choice(N,128,replace=False)].copy()
    train = decoded[rng.choice(N,8192,replace=False)]
    for _ in range(8):
        labels = (train @ centers.T).argmax(1)
        sums = np.zeros_like(centers)
        np.add.at(sums,labels,train)
        active = np.linalg.norm(sums,axis=1)>0
        centers[active] = unit(sums[active])
    labels = np.concatenate([(c @ centers.T).argmax(1) for c in np.array_split(decoded,16)])
    offsets = np.r_[0,np.bincount(labels,minlength=len(centers)).cumsum()].astype(np.int32)
    ids = labels.argsort(kind="stable").astype(np.int32)
    packed = code[ids]
    refs = {}
    times = {}
    for name,data in (("fp32",original),("decoded",decoded)):
        def search(q):
            return int((data @ q).argmax())
        search(queries[0])
        pairs = []
        for q in queries:
            start = perf_counter_ns()
            result = search(q)
            pairs.append((result,(perf_counter_ns()-start)/1000))
        refs[name], times[name] = [np.asarray(x) for x in zip(*pairs)]
    del original, decoded, code, labels, train, data, search, sums, active, anchors
    persistent = dict(codes=packed.nbytes,ids=ids.nbytes,centroids=centers.nbytes,offsets=offsets.nbytes)
    print(json.dumps(dict(seed=seed,group=group,n=N,d=D,n_queries=Q,
        fp32_gap_p50=float(np.median(margins)),fp32_gap_le_1e4=int((margins<=1e-4).sum()),
        persistent_array_bytes=persistent,persistent_total=sum(persistent.values()),
        rss_measured=False,fp32_bytes=N*D*4,
        decoded_agreement_fp32=int((refs["fp32"]==refs["decoded"]).sum()))),flush=True)

    for budget in (4,16,64,128):
        def shortlist(q):
            groups = nonempty_probes((q@centers.T)[None,:],np.diff(offsets),budget)[0]
            pool = np.concatenate([np.arange(offsets[g],offsets[g+1],dtype=np.int32) for g in groups])
            scores = unpack(packed[pool]) @ q
            return winner(scores, ids[pool]),len(pool)
        shortlist(queries[0])
        pred, scanned, us = [], [], []
        for q in queries:
            start = perf_counter_ns()
            p,n = shortlist(q)
            us.append((perf_counter_ns()-start)/1000)
            pred.append(p)
            scanned.append(n)
        pred = np.asarray(pred)
        original_hits = int((pred==refs["fp32"]).sum())
        decoded_hits = int((pred==refs["decoded"]).sum())
        print(json.dumps(dict(seed=seed,group=group,probes=budget,agree_fp32=original_hits,agree_decoded=decoded_hits,
            mean_scanned=float(np.mean(scanned)),
            p50_us=float(np.median(us)),p95_us=float(np.percentile(us,95)))),flush=True)
        if budget==128:
            assert decoded_hits==Q
    print(json.dumps(dict(seed=seed,group=group,exact_latencies={name:dict(p50_us=float(np.median(t)),p95_us=float(np.percentile(t,95)))
                      for name,t in times.items()})),flush=True)

if __name__=="__main__":
    for seed in SEEDS:
        for group in GROUPS:
            run(seed, group)
