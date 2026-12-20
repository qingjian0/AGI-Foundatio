import json
from time import perf_counter_ns

import numpy as np
from jot_compressed import unit

N, D, Q = 100_000, 64, 32
SEEDS = (131, 137, 139, 149)
TILE = 8192
GROUPS = ("sibling", "diffuse", "near_tie")


def batched(keys, queries, tile):
    """Ascending tile and argmax order, keep earlier IDs on exact score ties."""
    n=len(queries)
    best=np.full(n,-np.inf,dtype=np.float32)
    ids=np.zeros(n,dtype=np.int32)
    q_rows=np.arange(n)
    for start in range(0,len(keys),tile):
        scores=queries @ keys[start:start+tile].T
        j=np.argmax(scores,axis=1)
        vals=scores[q_rows,j]
        take=vals>best
        best[take]=vals[take]
        ids[take]=start+j[take]
        del scores
    return ids


def tie_regression():
    keys=np.array([[-1.,0.],[1.,0.],[0.,1.],[1.,0.],[0.,1.]],dtype=np.float32)
    queries=np.eye(2,dtype=np.float32)
    for tile in (1,2,3,5):
        np.testing.assert_array_equal(batched(keys,queries,tile),[1,2])


def run(seed, group):
    rng = np.random.default_rng(seed)
    def noise(n):
        return unit(rng.standard_normal((n,D), dtype=np.float32))
    anchors = noise(128)
    membership = rng.integers(128,size=N)
    original = unit(anchors[membership] + .5*noise(N))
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
    assert original.flags.c_contiguous and original.dtype==np.float32
    def search(q,b):
        if b==0:
            return np.array([int((original @ x).argmax()) for x in q])
        return batched(original,q,TILE)
    modes=(0,1,8,32)
    expected=search(queries,0)
    samples={b:[] for b in modes}
    for b in modes:
        search(queries[:max(1,b)],b)
    for repeat in range(4):
        for b in modes[repeat:]+modes[:repeat]:
            size=max(1,b)
            result=[]
            for start in range(0,Q,size):
                q=queries[start:start+size]
                before=perf_counter_ns()
                out=search(q,b)
                elapsed=(perf_counter_ns()-before)/1000
                samples[b].append(elapsed)
                result.extend(out)
            np.testing.assert_array_equal(result,expected)
    for b in modes:
        size=max(1,b)
        us=np.array(samples[b])
        print(json.dumps(dict(seed=seed,group=group,mode="matvec" if b==0 else "tiled_gemm",
             batch=size,tile=TILE if b else None,query_count=Q,repeats=4,exact=Q,
             gap_le_1e4=int((margins<=1e-4).sum()),persistent_key_bytes=original.nbytes,
             explicit_max_score_array_bytes=(TILE*b if b else N)*4,
             batch_p50_us=float(np.median(us)),batch_p95_us=float(np.percentile(us,95)),
             amortized_us_per_query=float(us.sum()/(Q*4)),
             throughput_queries_s=float(1e6*(Q*4)/us.sum()),
             excludes_queue_time=True,other_scratch="O(batch), BLAS workspace unmeasured")),flush=True)

if __name__=="__main__":
    tie_regression()
    for seed in SEEDS:
        for group in GROUPS:
            run(seed,group)
