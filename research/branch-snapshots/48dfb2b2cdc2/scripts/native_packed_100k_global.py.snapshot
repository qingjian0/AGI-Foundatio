import json
import os
import tempfile
from time import perf_counter_ns

import numpy as np
from jot_compressed import unit, encode, decode
from jot_ivf import nonempty_probes, regression_empty_clusters

N, D, Q = 100_000, 64, 32
SEEDS = (131, 137, 139)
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
    # Ball and axial-cylinder envelopes over original rows, in float64.
    # Numeric slacks are deliberately conservative, not directed rounding.
    guard=1e-5
    axis=unit(centers.astype(np.float64))
    extents=np.empty((len(centers),4),dtype=np.float64)
    t=perf_counter_ns()
    dense_pred=[]; dense_us=[]
    original@queries[0]
    for q in queries:
        start=perf_counter_ns()
        dense_pred.append(int((original@q).argmax()))
        dense_us.append((perf_counter_ns()-start)/1000)
    backing32=original[ids]
    backing16=backing32.astype(np.float16)
    error=np.linalg.norm(backing32.astype(np.float64)-backing16.astype(np.float64),axis=1)
    for i,(lo,hi) in enumerate(zip(offsets[:-1],offsets[1:])):
        if lo==hi:
            extents[i]=[0.,0.,0.,0.]
            continue
        block=backing32[lo:hi].astype(np.float64)
        coeff=block@axis[i]
        extents[i]=[np.linalg.norm(block-centers[i],axis=1).max(),
                    coeff.min(),coeff.max(),
                    np.linalg.norm(block-coeff[:,None]*axis[i],axis=1).max()]
    row_bytes=D*np.dtype(np.float32).itemsize
    with tempfile.TemporaryFile() as backing:
        backing32.tofile(backing)
        backing.flush()
        disk_bytes=os.fstat(backing.fileno()).st_size
        assert disk_bytes==N*row_bytes
        del backing32,original,decoded,code,labels,train,block,coeff
        resident=sum(x.nbytes for x in (axis,centers,extents,backing16,error,ids,offsets))
        print(json.dumps(dict(seed=seed,group=group,build_bounds_and_references_s=(perf_counter_ns()-t)/1e9,
          resident_bytes=resident,disk_bytes=disk_bytes,dense_bytes=N*row_bytes,
          bounds_metadata_bytes=axis.nbytes+extents.nbytes,rss_measured=False,
          cache_regime="recently_written_uncontrolled_os_cache")),flush=True)
        for mode in ("ball","ball_cylinder"):
            times=[]; scans=[]; cluster_scans=[]; exact=[]; pred=[]
            for q in queries:
                start=perf_counter_ns()
                q64=q.astype(np.float64)
                qnorm=np.linalg.norm(q64)
                upper=centers@q64+qnorm*extents[:,0]
                if mode=="ball_cylinder":
                    projection=axis@q64
                    orth=np.sqrt(np.maximum(0.,qnorm*qnorm-projection*projection))
                    cyl=np.maximum(projection*extents[:,1],projection*extents[:,2])+orth*extents[:,3]
                    upper=np.minimum(upper,cyl)
                upper+=guard
                upper[offsets[:-1]==offsets[1:]]=-np.inf
                best=-np.inf; best_id=-1; scanned=blocks=io=0
                for j in np.argsort(-upper):
                    if upper[j]<best:
                        break
                    low,high=offsets[j:j+2]
                    blocks+=1; scanned+=high-low
                    z=backing16[low:high].astype(np.float32)@q
                    e=error[low:high]*qnorm+guard
                    threshold=max(best,np.max(z-e))
                    active=np.flatnonzero(z+e>=threshold)+low
                    x=np.empty((len(active),D),dtype=np.float32)
                    for u,i in enumerate(active):
                        raw=os.pread(backing.fileno(),row_bytes,int(i)*row_bytes)
                        if len(raw)!=row_bytes:
                            raise IOError("short exact row")
                        x[u]=np.frombuffer(raw,dtype=np.float32)
                    io+=len(active)
                    if len(active):
                        scores=x@q
                        value=float(scores.max())
                        idx=winner(scores,ids[active])
                        if value>best or (value==best and idx<best_id):
                            best,best_id=value,idx
                times.append((perf_counter_ns()-start)/1000)
                pred.append(best_id); scans.append(int(scanned))
                cluster_scans.append(blocks); exact.append(io)
            assert pred==dense_pred
            print(json.dumps(dict(seed=seed,group=group,mode=mode,queries=Q,n=N,
                agreement=sum(a==b for a,b in zip(pred,dense_pred)),
                mean_clusters=float(np.mean(cluster_scans)),mean_scanned=float(np.mean(scans)),
                max_scanned=max(scans),mean_exact_reads=float(np.mean(exact)),
                requested_read_bytes=row_bytes*sum(exact),p50_us=float(np.median(times)),
                p95_us=float(np.percentile(times,95)),dense_p95_us=float(np.percentile(dense_us,95)),
                fp32_gap_le_1e4=int((margins<=1e-4).sum()),guard=guard)),flush=True)

if __name__=="__main__":
    regression_empty_clusters()
    for seed in SEEDS:
        for group in GROUPS:
            run(seed,group)
