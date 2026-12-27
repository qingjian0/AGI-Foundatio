"""Paired quantizer sweep for packed spherical IVF."""
import json
from time import perf_counter
import numpy as np
from jot_ivf_packed import PackedIVF, encode, decode, unit

MODES = ("fixed14", "absmax", "cosgrid")
GRID = (5., 5.5, 6., 6.5, 7., 7.5, 8., 8.5, 9., 9.5, 10., 11., 12.)


def encode_scaled(keys, mode, block=4096, retain_scales=False):
    if mode not in MODES:
        raise ValueError(mode)
    codes = np.empty((len(keys), keys.shape[1] // 2), dtype=np.uint8)
    scales = (np.empty(len(keys), dtype=np.float16)
              if retain_scales and mode != "fixed14" else None)
    cosine_sum = 0.
    for start in range(0, len(keys), block):
        x = keys[start:start+block]
        if mode == "fixed14":
            y=encode(x)
            best_cos=(x*decode(y)).sum(1)
        else:
            maximum=np.maximum(np.abs(x).max(1),1e-8)
            best_gain=np.full(len(x),14.,dtype=np.float32) if mode == "cosgrid" else 7./maximum
            best_q=np.clip(np.rint(x*best_gain[:,None]),-7,7).astype(np.int8)
            best_cos=(x*unit(best_q.astype(np.float32))).sum(1)
            if mode == "cosgrid":
                for value in GRID:
                    gain=value/maximum
                    q=np.clip(np.rint(x*gain[:,None]),-7,7).astype(np.int8)
                    c=(x*unit(q.astype(np.float32))).sum(1)
                    choose=c>best_cos
                    best_gain[choose]=gain[choose]
                    best_q[choose]=q[choose]
                    best_cos[choose]=c[choose]
            # Cosine-only retrieval is invariant to a positive per-vector scale;
            # optionally preserve float16 inverse scale for reconstruction/provenance.
            if scales is not None:
                scales[start:start+len(x)]=(1./best_gain).astype(np.float16)
            q=best_q.astype(np.int16)+7
            y=((q[:,::2]<<4)|q[:,1::2]).astype(np.uint8)
        codes[start:start+len(x)]=y
        cosine_sum+=best_cos.astype(np.float64).sum()
    return codes,scales,float(cosine_sum/len(keys))


class ScaledIVF(PackedIVF):
    def __init__(self,code,scales,**kwargs):
        super().__init__(code,**kwargs)
        self.scales = None if scales is None else scales[self.ids]
    @property
    def resident_bytes(self):
        return super().resident_bytes+(self.scales.nbytes if self.scales is not None else 0)


def oracle(code,queries,block=4096):
    best=np.full(len(queries),-np.inf,dtype=np.float32)
    best_id=np.full(len(queries),len(code),dtype=np.int64)
    for i in range(0,len(code),block):
        scores=queries @ decode(code[i:i+block]).T
        j=scores.argmax(1)
        top=scores[np.arange(len(queries)),j]
        take=top>best
        best[take]=top[take]
        best_id[take]=i+j[take]
    return best_id


def bench(n,seed,nq,modes=MODES,retain_scales=False):
    rng=np.random.default_rng(seed)
    def noise(k): return unit(rng.standard_normal((k,32),dtype=np.float32))
    keys=unit(noise(256)[rng.integers(256,size=n)]+.5*noise(n))
    truth=rng.choice(n,nq,replace=False)
    q=unit(keys[truth]+.6*noise(nq))
    raw=np.concatenate([(a @ keys.T).argmax(1) for a in np.array_split(q,max(1,nq//16))])
    for mode in modes:
        t=perf_counter()
        code,scales,cosine=encode_scaled(keys,mode,retain_scales=retain_scales)
        encode_s=perf_counter()-t
        quant=np.concatenate([oracle(code,a) for a in np.array_split(q,max(1,nq//16))])
        t=perf_counter()
        ix=ScaledIVF(code,scales,seed=seed)
        build_s=perf_counter()-t
        # Index references only packed data and scale; raw keys in benchmark only for paired experiments.
        del code,scales
        assert ix.code.nbytes == n*16
        assert ix.scales is None or ix.scales.nbytes == n*2
        lat=[]; hits=[]; scans=[]; max_rows=0
        for query in q:
            t=perf_counter()
            k,_,scanned,rows=ix.query(query,4)
            lat.append((perf_counter()-t)*1e6)
            hits.append(k)
            scans.append(scanned)
            max_rows=max(max_rows,rows)
        hits=np.asarray(hits)
        assert max_rows<=ix.block
        print(json.dumps(dict(n=n,seed=seed,mode=mode,queries=nq,
              encode_s=encode_s,build_s=build_s,centroid_count=len(ix.centers),cosine=cosine,bytes=ix.resident_bytes,
              scales_bytes=0 if ix.scales is None else ix.scales.nbytes, max_decode_rows=int(max_rows),
              p50_us=float(np.median(lat)),p95_us=float(np.quantile(lat,.95)),scan_mean=float(np.mean(scans)),
              target_hits=int((hits==truth).sum()),raw_target_hits=int((raw==truth).sum()),
              quant_target_hits=int((quant==truth).sum()),agree_raw=int((hits==raw).sum()),
              agree_quant=int((hits==quant).sum()))),flush=True)


def regression():
    rng=np.random.default_rng(17)
    x=unit(rng.standard_normal((4096,32),dtype=np.float32))
    a,_,c=encode_scaled(x,"fixed14")
    assert np.array_equal(a,encode(x))
    b,s,d=encode_scaled(x,"cosgrid",retain_scales=True)
    assert (s>0).all() and s.dtype==np.float16
    assert b.nbytes==len(x)*16
    assert d>=c-1e-9
    assert ((x*decode(b)).sum(1)>=(x*decode(a)).sum(1)-1e-6).all()
    for mode in ("absmax", "cosgrid"):
        kept,scales,c1=encode_scaled(x,mode,retain_scales=True)
        dropped,none,c2=encode_scaled(x,mode)
        assert none is None and np.array_equal(kept,dropped) and c1==c2
        small=x[:256]
        code,scales,_=encode_scaled(small,mode,retain_scales=True)
        a=ScaledIVF(code,scales,clusters=16,train_n=128)
        b=ScaledIVF(code,None,clusters=16,train_n=128)
        assert b.resident_bytes==a.resident_bytes-2*len(small)
        assert np.array_equal(a.ids,b.ids) and np.array_equal(a.code,b.code)
        for q in small[:8]:
            assert a.query(q)==b.query(q)
    print("PASS: bit parity, positive scales, per-vector cosine nondegradation, scale-elision exact query parity",flush=True)

if __name__ == "__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--n",nargs="+",type=int,default=[16384])
    p.add_argument("--queries",type=int,default=128)
    p.add_argument("--modes",nargs="+",choices=MODES,default=MODES)
    p.add_argument("--regression-only",action="store_true")
    p.add_argument("--retain-scales",action="store_true")
    a=p.parse_args()
    regression()
    if not a.regression_only:
        for n in a.n:
            for seed in (17,29,43):
                bench(n,seed,a.queries,a.modes,a.retain_scales)
