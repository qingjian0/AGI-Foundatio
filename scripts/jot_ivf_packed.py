"""Packed int4 IVF reference. Explicitly retain only packed codes, IDs, and centroids."""
import json
import numpy as np
from time import perf_counter


def unit(x):
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norm, np.finfo(np.float32).tiny)


def encode(x):
    if x.shape[-1] % 2:
        raise ValueError("INT4 reference requires even dimension")
    q = np.clip(np.rint(x * 14), -7, 7).astype(np.int16) + 7
    return ((q[:, 0::2] << 4) | q[:, 1::2]).astype(np.uint8)


def decode(code):
    d = np.empty((len(code), code.shape[1] * 2), dtype=np.float32)
    d[:, 0::2] = code >> 4
    d[:, 1::2] = code & 15
    return unit(d - 7)


class PackedIVF:
    def __init__(self, code, seed=17, clusters=256, train_n=16384, block=256, build_block=4096):
        if code.dtype != np.uint8 or code.ndim != 2 or not len(code):
            raise ValueError("expected nonempty packed uint8 matrix")
        if min(clusters, train_n, block, build_block) < 1:
            raise ValueError("invalid index configuration")
        self.block = int(block)
        self.n = len(code)
        rng = np.random.default_rng(seed)
        train = decode(code[rng.choice(self.n, min(self.n, train_n), replace=False)])
        self.centers = train[:min(len(train), clusters)].copy()
        for _ in range(10):
            labels = (train @ self.centers.T).argmax(1)
            sums = np.zeros_like(self.centers)
            np.add.at(sums, labels, train)
            useful = np.linalg.norm(sums, axis=1) > 0
            self.centers[useful] = unit(sums[useful])
        labels = np.empty(self.n, dtype=np.int32)
        for i in range(0, self.n, build_block):
            labels[i:i+build_block] = (decode(code[i:i+build_block]) @ self.centers.T).argmax(1)
        self.ids = labels.argsort(kind="stable").astype(np.int32)
        counts = np.bincount(labels, minlength=len(self.centers))
        self.offsets = np.r_[0, counts.cumsum()]
        self.code = code[self.ids]
        self.valid = np.flatnonzero(counts)

    @property
    def resident_bytes(self):
        return sum(x.nbytes for x in (self.code, self.ids, self.centers, self.offsets, self.valid))

    def query(self, q, probes=4):
        if probes < 0:
            raise ValueError("probes must be nonnegative")
        if q.shape != (self.centers.shape[1],):
            raise ValueError("query dimension mismatch")
        if probes == 0:
            ranges = ((0, self.n),)
        else:
            y = self.centers[self.valid] @ q
            # Lexicographic ties choose smallest cluster ID.
            group = self.valid[np.lexsort((self.valid, -y))[:probes]]
            ranges = zip(self.offsets[group], self.offsets[group+1])
        best_s, best_id, scanned, max_rows = -np.inf, self.n, 0, 0
        for lo, hi in ranges:
            for j in range(int(lo), int(hi), self.block):
                z = min(j+self.block, hi)
                decoded = decode(self.code[j:z])
                scores = decoded @ q
                s = float(scores.max())
                k = int(self.ids[j:z][scores == s].min())
                if s > best_s or (s == best_s and k < best_id):
                    best_s, best_id = s, k
                scanned += z-j
                max_rows = max(max_rows, z-j)
        return best_id, best_s, scanned, max_rows


def regression():
    rng = np.random.default_rng(19)
    d = 32
    zeros = np.zeros((1, d), dtype=np.float32)
    assert np.isfinite(decode(encode(zeros))).all()
    keys = unit(rng.standard_normal((1025,d),dtype=np.float32))
    keys[999] = keys[1]
    code = encode(keys)
    ix = PackedIVF(code, clusters=17, train_n=128, block=23)
    expected = decode(code)
    assert ix.code.dtype == np.uint8
    assert ix.code.nbytes == len(keys)*d//2
    for q in keys[:16]:
        ref = (expected @ q).argmax()
        for probes in (0,999):
            hit, _, scanned, rows = ix.query(q,probes)
            assert hit == ref and scanned == len(keys) and rows <= 23
    same = np.repeat(code[:1],128,axis=0)
    dup = PackedIVF(same,clusters=64,train_n=64,block=13)
    assert dup.query(keys[0],99)[0] == 0
    assert dup.query(keys[0],99)[2] == 128
    print("PASS: pack, zero normalization, ties, empty clusters, all-probe parity, bounded decode",flush=True)


def bench(n, seed, nq=128):
    rng=np.random.default_rng(seed)
    def noise(k): return unit(rng.standard_normal((k,32),dtype=np.float32))
    keys=unit(noise(256)[rng.integers(256,size=n)]+.5*noise(n))
    truth=rng.choice(n,nq,replace=False)
    q=unit(keys[truth]+.6*noise(nq))
    # Controlled evaluation baseline. Neither full FP32 nor unpacked INT4 arrays are retained by index.
    raw=[]
    quant=[]
    code=encode(keys)
    for queries in np.array_split(q,max(1,nq//16)):
        raw.extend((queries @ keys.T).argmax(1))
        best=np.full(len(queries),-np.inf,dtype=np.float32)
        best_id=np.full(len(queries),n,dtype=np.int64)
        for i in range(0,n,4096):
            scores=queries @ decode(code[i:i+4096]).T
            j=scores.argmax(1)
            top=scores[np.arange(len(queries)),j]
            take=top>best
            best[take]=top[take]
            best_id[take]=i+j[take]
        quant.extend(best_id)
    raw=np.asarray(raw)
    quant=np.asarray(quant)
    del keys
    t=perf_counter()
    ix=PackedIVF(code,seed=seed)
    build_s=perf_counter()-t
    del code
    assert ix.resident_bytes <= n*(32//2+4)+ix.centers.nbytes+ix.offsets.nbytes+ix.valid.nbytes
    for p in (1,4,16):
        hits=[]; lat=[]; scans=[]; max_rows=[]
        for x in q:
            t=perf_counter()
            hit,s,count,rows=ix.query(x,p)
            lat.append((perf_counter()-t)*1e6)
            hits.append(hit); scans.append(count); max_rows.append(rows)
        hits=np.asarray(hits)
        assert max(max_rows)<=ix.block
        print(json.dumps(dict(n=n,seed=seed,queries=nq,probes=p,
              bytes=ix.resident_bytes,code_bytes=ix.code.nbytes,build_s=build_s,
              p50_us=float(np.median(lat)),p95_us=float(np.quantile(lat,.95)),
              scan_mean=float(np.mean(scans)),max_decode_rows=max(max_rows),max_decoded_key_bytes=max(max_rows)*32*4,
              target_hits=int((hits==truth).sum()),raw_target_hits=int((raw==truth).sum()),
              quant_target_hits=int((quant==truth).sum()),agree_raw=int((hits==raw).sum()),
              agree_quant=int((hits==quant).sum()))),flush=True)


if __name__ == "__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--n",nargs="+",type=int,default=[100000])
    p.add_argument("--queries",type=int,default=128)
    p.add_argument("--regression-only", action="store_true")
    args=p.parse_args()
    regression()
    if args.regression_only:
        raise SystemExit(0)
    for n in args.n:
        for seed in (17,29,43):
            bench(n,seed,args.queries)
