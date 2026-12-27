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
    fp32 = (queries @ original.T).argmax(1)
    decode_top = (queries @ decoded.T).argmax(1)
    budgets = (4,16)
    # Precompute paired oracle outcomes only; all timed paths route from raw queries.
    def pool(q, budget):
        groups = nonempty_probes((q@centers.T)[None,:],np.diff(offsets),budget)[0]
        return np.concatenate([np.arange(offsets[g],offsets[g+1],dtype=np.int32) for g in groups])
    oracle = {}
    coverage = {}
    for budget in budgets:
        picks = [pool(q,budget) for q in queries]
        bank_ids = [ids[p] for p in picks]
        coverage[budget] = sum(int(t in z) for t,z in zip(fp32,bank_ids))
        oracle[budget] = np.array([winner(original[z]@q,z) for q,z in zip(queries,bank_ids)])
        assert int((oracle[budget]==fp32).sum())==coverage[budget]
    backing = original[ids].astype(np.float16)
    del original, decoded, code, labels, train, picks, bank_ids
    routing_bytes = centers.nbytes+offsets.nbytes+ids.nbytes
    print(json.dumps(dict(seed=seed,group=group,n=N,d=D,q=Q,fp32_margin_le_1e4=int((margins<=1e-4).sum()),
        packed_only_bytes=packed.nbytes+routing_bytes,
        fp16_only_bytes=backing.nbytes+routing_bytes,
        packed_plus_fp16_bytes=packed.nbytes+backing.nbytes+routing_bytes,
        dense_fp32_bytes=N*D*4,rss_measured=False)),flush=True)
    for budget in budgets:
        results = {}
        for mode in ("packed","fp16"):
            def run_query(q):
                p = pool(q,budget)
                x = unpack(packed[p]) if mode=="packed" else backing[p].astype(np.float32)
                return winner(x@q,ids[p])
            run_query(queries[0])
            pred, us = [], []
            for q in queries:
                start = perf_counter_ns()
                pred.append(run_query(q))
                us.append((perf_counter_ns()-start)/1000)
            pred = np.asarray(pred)
            results[mode] = dict(fp32_agree=int((pred==fp32).sum()),decode_agree=int((pred==decode_top).sum()),
                                 oracle_agree=int((pred==oracle[budget]).sum()),
                                 p50_us=float(np.median(us)),p95_us=float(np.percentile(us,95)))
        print(json.dumps(dict(seed=seed,group=group,probes=budget,containment=coverage[budget],results=results)),flush=True)

if __name__=="__main__":
    for seed in SEEDS:
        for group in GROUPS:
            run(seed,group)
