"""Frozen 4096-key index. Fit thresholds on independent sibling negatives."""
import json

import numpy as np


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def encode(x, bits):
    if bits == 32:
        return x.copy()
    if bits == 1:
        return np.packbits(x >= 0, axis=1)
    q = np.clip(np.rint(x*14), -7, 7).astype(np.int8)
    return ((q[:, ::2]+7)*16 + q[:, 1::2]+7).astype(np.uint8)


def decode(code, bits):
    if bits == 32:
        return code
    if bits == 1:
        return unit(np.unpackbits(code,axis=1).astype('f')*2-1)
    x = np.stack([code//16,code%16],axis=-1).reshape(len(code),32)
    return unit(x.astype('f')-7)


def search(code, bits, queries):
    best = np.full(len(queries), -np.inf)
    second = best.copy()
    ids = np.zeros(len(queries), dtype=int)
    for i in range(0,len(code),256):
        scores = queries @ decode(code[i:i+256],bits).T
        j = scores.argmax(1)
        top = scores[np.arange(len(j)),j]
        take = top > best
        scores[np.arange(len(j)),j] = -np.inf
        second = np.maximum(np.minimum(best, top), np.maximum(second, scores.max(1)))
        best[take], ids[take] = top[take], i+j[take]
    return best, ids, best-second


def run(seed):
    rng = np.random.default_rng(seed)
    def noise(n):
        return unit(rng.standard_normal((n,32),dtype='f'))
    centers = noise(256)
    def siblings(idx):
        return unit(centers[idx]+.5*noise(len(idx)))
    keys = siblings(np.repeat(np.arange(256),16))
    true = rng.choice(4096,1024,replace=False)
    cal = siblings(rng.integers(256,size=2048))
    test = siblings(rng.integers(256,size=2048))
    qs = [unit(keys[true]+e*noise(1024)) for e in (.1,.35,.6)]
    queries = np.concatenate([cal,test,noise(2048),*qs])
    for bits in (32,4,1):
        code = encode(keys,bits)
        scores, ids, gap = search(code,bits,queries)
        assert np.isfinite(scores).all()
        margin = gap > np.sort(gap[:2048])[-21]
        threshold = np.sort(scores[:2048])[-21]
        accept = scores > threshold
        hits = (ids[6144:].reshape(3,-1)==true)
        if bits == 32:
            assert hits[0].all()
        print(json.dumps({'seed': seed,'bits': bits,'bytes': code.nbytes,
            'margin_false': int(margin[2048:4096].sum()), 'margin_random': int(margin[4096:6144].sum()),
            'margin_hits': (hits & margin[6144:].reshape(3,-1)).sum(1).tolist(),
            'threshold': float(threshold), 'sibling': int(accept[2048:4096].sum()),
            'random': int(accept[4096:6144].sum()), 'top': hits.sum(1).tolist(),
            'correct': (hits & accept[6144:].reshape(3,-1)).sum(1).tolist()}),flush=True)


if __name__ == "__main__":
    for seed in (17,29,43):
        run(seed)
