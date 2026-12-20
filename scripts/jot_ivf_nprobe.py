"""Batch budget-balanced adaptive nprobe pilot; no learned index metadata."""
import json
import numpy as np
from time import perf_counter
from jot_ivf_packed import unit, decode
from jot_ivf_scale import encode_scaled, ScaledIVF, oracle

CANDIDATES = ("top1-low", "gap12-small", "gap14-small")
PROBES=(1,2,3,4,5,6,7)


def score_all(ix,q):
    y=ix.centers[ix.valid] @ q
    order=np.lexsort((ix.valid,-y))
    group=ix.valid[order[:max(PROBES)]]
    rank=y[order]
    assert len(group)==max(PROBES)
    features=np.array([-rank[0], rank[1]-rank[0], rank[3]-rank[0]])
    best_s,best_id,scanned=-np.inf,ix.n,0
    hits=[]; counts=[]
    for g in group:
        lo,hi=ix.offsets[g:g+2]
        for j in range(int(lo),int(hi),ix.block):
            z=min(j+ix.block,hi)
            scores=decode(ix.code[j:z]) @ q
            s=float(scores.max())
            k=int(ix.ids[j:z][scores==s].min())
            if s>best_s or (s==best_s and k<best_id):
                best_s,best_id=s,k
            scanned+=z-j
        hits.append(best_id)
        counts.append(scanned)
    return features,hits,counts


def fixture(n,seed,nq=128):
    rng=np.random.default_rng(seed)
    def noise(k): return unit(rng.standard_normal((k,32),dtype=np.float32))
    keys=unit(noise(256)[rng.integers(256,size=n)]+.5*noise(n))
    truth=rng.choice(n,nq,replace=False)
    q=unit(keys[truth]+.6*noise(nq))
    code,_,_=encode_scaled(keys,"absmax")
    del keys
    ref=np.concatenate([oracle(code,a) for a in np.array_split(q,max(1,nq//16))])
    ix=ScaledIVF(code,None,seed=seed)
    del code
    feats=[]; pred=[]; scanned=[]
    for i,x in enumerate(q):
        f,h,c=score_all(ix,x)
        if i<3:
            for p in PROBES:
                k,_,num,rows=ix.query(x,p)
                assert k==h[p-1] and num==c[p-1] and rows<=ix.block
        feats.append(f); pred.append(h); scanned.append(c)
    return dict(feat=np.array(feats),pred=np.array(pred),scan=np.array(scanned),
                truth=truth,ref=ref,bytes=ix.resident_bytes,nq=nq)


def policy(data,feature,low,high,budget):
    assert low+high==2*budget and data["nq"]%2==0
    # Purely unlabeled batch rank; no tuning on the test set.
    plan=np.full(data["nq"],low,dtype=int)
    rank=np.argsort(-data["feat"][:,feature],kind="stable")
    plan[rank[:data["nq"]//2]]=high
    assert plan.mean()==budget
    return plan


def stats(data,plan):
    i=np.arange(data["nq"])
    p=data["pred"][i,plan-1]
    s=data["scan"][i,plan-1]
    return dict(hits=int((p==data["truth"]).sum()),agree=int((p==data["ref"]).sum()),
                mean_probe=float(plan.mean()),scan=float(s.mean()),bytes=data["bytes"])


def bench(n,nq=128):
    data=fixture(n,17,nq)
    for budget in (2,4):
        # Choose a policy ON CALIBRATION SEED ONLY. Candidate selection
        # lexicographically prioritizes oracle agreement, then target hits,
        # then fewer scanned candidates.
        choices=[]
        for feature in range(len(CANDIDATES)):
            for low in range(1,budget):
                high=2*budget-low
                met=stats(data,policy(data,feature,low,high,budget))
                choices.append((met["agree"],met["hits"],-met["scan"],feature,low,high))
        _,_,_,feat,low,high=max(choices)
        print(json.dumps(dict(size=n,seed=17,split="cal",budget=budget,feature=CANDIDATES[feat],
            low=low,high=high,fixed=stats(data,np.full(nq,budget)),adaptive=stats(data,policy(data,feat,low,high,budget)))),flush=True)
        for seed in (29,43):
            test=fixture(n,seed,nq)
            print(json.dumps(dict(size=n,seed=seed,split="test",budget=budget,feature=CANDIDATES[feat],
                low=low,high=high,fixed=stats(test,np.full(nq,budget)), adaptive=stats(test,policy(test,feat,low,high,budget)))),flush=True)


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--n",nargs="+",type=int,default=[16384,100000])
    p.add_argument("--queries",type=int,default=128)
    a=p.parse_args()
    for n in a.n:
        bench(n,a.queries)
