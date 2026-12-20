import json
import os
import tempfile
from time import perf_counter_ns

import numpy as np
from jot_compressed import unit, encode, decode
from jot_ivf import nonempty_probes, regression_empty_clusters

N, D, Q = 100_000, 64, 32
SEEDS = (109, 113, 127)
GROUPS = ("sibling", "diffuse", "near_tie")


def unpack(code):
    return unit(decode(code.reshape(-1,16),4).reshape(-1,D))


def winner(scores, ids):
    return int(ids[scores == scores.max()].min())


def run(seed, group, mode):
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
    # No fitted threshold: each score uncertainty is bounded by the
    # quantization residual norm times ||q||, plus fixed FP32 roundoff slack.
    # This is a candidate-set certificate, not an index-wide one.
    eps = 1e-5
    dense_us=[]
    for q in queries:
        start=perf_counter_ns()
        int((original@q).argmax())
        dense_us.append((perf_counter_ns()-start)/1000)
    backing32=original[ids]
    backing16=backing32.astype(np.float16)
    error=np.linalg.norm(backing32-backing16.astype(np.float32),axis=1)
    del original, decoded, code, labels, train, picks, bank_ids, packed
    row_bytes=D*np.dtype(np.float32).itemsize
    disk_bytes=0
    backing_file=None
    if mode=="pread":
        backing_file=tempfile.TemporaryFile()
        backing32.tofile(backing_file)
        backing_file.flush()
        disk_bytes=os.fstat(backing_file.fileno()).st_size
        assert disk_bytes==N*row_bytes
        del backing32
    resident=sum(x.nbytes for x in (backing16,error,ids,offsets,centers))
    if mode=="resident":
        resident+=backing32.nbytes
    def read_exact(rows):
        if backing_file is None:
            return backing32[rows]
        # No persistent full-precision array or memory map on this branch.
        # Only uncertainty candidates cause IO; warm/cache-uncontrolled timings.
        out=np.empty((len(rows),D),dtype=np.float32)
        for j,index in enumerate(rows):
            raw=os.pread(backing_file.fileno(),row_bytes,int(index)*row_bytes)
            if len(raw)!=row_bytes:
                raise IOError("short FP32 backing row")
            out[j]=np.frombuffer(raw,dtype=np.float32)
        return out

    for budget in budgets:
        pred=[]; times=[]; repaired=[]; widths=[]; sizes=[]; scratch=[]
        for q in queries:
            start=perf_counter_ns()
            p=pool(q,budget)
            z=backing16[p].astype(np.float32)@q
            e=error[p]*np.linalg.norm(q)+eps
            active=p[z+e>=np.max(z-e)]
            if len(active)==1:
                chosen=int(ids[active[0]])
            else:
                chosen=winner(read_exact(active)@q,ids[active])
            times.append((perf_counter_ns()-start)/1000)
            pred.append(chosen)
            repaired.append(len(active)>1)
            widths.append(len(active) if len(active)>1 else 0)
            sizes.append(len(p))
            # Conservative explicit ndarray payload: temporary gathers/casts,
            # score/radius/mask/bounds arrays plus route/ID scratch; no BLAS/RSS.
            scratch.append((6*D+32)*len(p)+(4*D+12)*widths[-1]+16*len(centers)+(row_bytes if backing_file and widths[-1] else 0))
        pred=np.array(pred)
        assert np.array_equal(pred,oracle[budget])
        print(json.dumps(dict(seed=seed,group=group,mode=mode,probes=budget,n=N,queries=Q,
            fp32_top1=int((pred==fp32).sum()),containment=coverage[budget],
            fallback_queries=sum(repaired),backing_disk_file_bytes=disk_bytes,
            requested_pread_bytes=row_bytes*sum(widths) if backing_file else 0,
            requested_pread_calls=sum(widths) if backing_file else 0,
            cache_regime='recently_written_uncontrolled_os_cache' if backing_file else 'resident',mean_reranked=float(np.mean(widths)),
            max_reranked=max(widths),mean_candidates=float(np.mean(sizes)),
            max_scratch_payload_bound_bytes=max(scratch),resident_index_arrays_bytes=resident,
            p95_us=float(np.percentile(times,95)),fp32_exhaustive_p95_us=float(np.percentile(dense_us,95)),
            gap_le_1e4=int((margins<=1e-4).sum()),float_slack=eps,rss_measured=False)),flush=True)
    if backing_file is not None:
        backing_file.close()

if __name__=="__main__":
    for seed in SEEDS:
        for group in GROUPS:
            for mode in (("pread","resident") if seed==113 else ("resident","pread")):
                run(seed,group,mode)
