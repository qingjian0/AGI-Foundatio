"""Bit-exact FP32 directory; independent dictionary oracle. No capacity hint."""
import json
import time

import numpy as np


class Store:
    def __init__(self, ptype, stype):
        self.ptype, self.stype = ptype, stype
        self.directory = {}
        self.banks = []
        self.count = 0

    def locate(self, x, create=False):
        fp = np.packbits(x > 0).tobytes()
        key = x.tobytes()
        bank = self.directory.get(fp, {}).get(key)
        if bank is None and create:
            if self.count % 32 == 0:
                self.banks.append((np.zeros((32,32), self.stype),
                                   np.eye(32, dtype=self.ptype)*1e5))
            bank = len(self.banks)-1
            self.directory.setdefault(fp, {})[key] = bank
            self.count += 1
        return bank

    def put(self, x, y):
        s, p = self.banks[self.locate(x, True)]
        u = p @ x
        z = x @ u
        assert z > 0
        err = -(x @ s)
        err[y] += 1
        s += np.outer(u/z, err)
        p -= np.outer(u,u)/(1+z)

    def get(self, x):
        bank = self.locate(x)
        if bank is None:
            return None
        scores = x @ self.banks[bank][0]
        assert np.isfinite(scores).all()
        return int(scores.argmax())


def run(seed, ptype, stype):
    rng = np.random.default_rng(seed)
    def unit(x):
        return (x/np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)
    x = unit(rng.normal(size=(4096,32)))
    # Every 32nd key deliberately shares the preceding key's sign fingerprint.
    x[31::32] = np.copysign(x[31::32], x[30::32])
    unknown = unit(np.copysign(rng.normal(size=x.shape), x))
    mem, oracle = Store(ptype, stype), {}
    start = 0
    for n in (512,1024,2048,4096):
        for i in range(start,n):
            for j in (i, int(rng.integers(i+1))):
                y = int(rng.integers(32))
                mem.put(x[j],y)
                oracle[x[j].tobytes()] = y
        assert len(oracle) == mem.count == n and len(mem.banks)==n//32
        begin = time.perf_counter()
        for _ in range(16):
            for j in rng.permutation(n//2):
                key = x[j].tobytes()
                y = (oracle[key]+int(rng.integers(1,32)))%32
                mem.put(x[j], y)
                oracle[key] = y
        seconds = time.perf_counter()-begin
        assert mem.count == n
        ok = np.array([mem.get(k)==oracle[k.tobytes()] for k in x[:n]])
        assert all(k.tobytes() not in oracle and mem.get(k) is None for k in unknown[:n])
        assert mem.count == n and len(mem.banks)==n//32
        print(json.dumps({"p": ptype.__name__,"s": stype.__name__,"seed": seed,"n": n,"banks": len(mem.banks),
            "collisions": n-len(mem.directory), "hot": int(ok[:n//2].sum()),
            "cold": int(ok[n//2:].sum()), "rejected": n, "paired_seconds": seconds,
            "matrix_bytes": sum(s.nbytes+p.nbytes for s,p in mem.banks)}),flush=True)
        start=n


for seed in (17,29,43):
    for p in (np.float32, np.float64):
        for s in (np.float32, np.float64):
            run(seed, p, s)
