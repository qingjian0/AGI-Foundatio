"""Exhaustive CPU dot-product search. Batching is caller-driven, never queued."""
import operator

import numpy as np


def _positive_int(x, name):
    if isinstance(x, (bool, np.bool_)):
        raise ValueError(f"{name} must be a positive integer")
    try:
        x = operator.index(x)
    except TypeError as exc:
        raise ValueError(f"{name} must be a positive integer") from exc
    if x < 1:
        raise ValueError(f"{name} must be a positive integer")
    return x


class DenseFP32Search:
    """Top-1 index IDs; the single-query FP32 matvec defines rounding semantics.

    GEMM scores all keys, but BLAS may round differently from matvec. A
    conservative ordinary-FP32 dot-product error envelope sends close winners
    and nonfinite GEMM rows through the reference matvec. Assumes IEEE-like
    FP32 BLAS, not reduced-precision products; no formal backend certificate.
    """

    def __init__(self, keys, *, tile=8192, batch_threshold=8, max_query_batch=32):
        self.tile = _positive_int(tile, "tile")
        self.batch_threshold = _positive_int(batch_threshold, "batch_threshold")
        self.max_query_batch = _positive_int(max_query_batch, "max_query_batch")
        if self.batch_threshold > self.max_query_batch:
            raise ValueError("batch_threshold cannot exceed max_query_batch")
        keys = np.asarray(keys)
        if keys.ndim != 2 or not all(keys.shape) or keys.dtype != np.float32:
            raise ValueError("keys must be a nonempty [keys,dim] FP32 array")
        if not np.isfinite(keys).all():
            raise ValueError("keys must be finite")
        self._keys = np.array(keys, dtype=np.float32, order="C", copy=True)
        self._keys.flags.writeable = False
        self._dims = keys.shape[1]
        self._max_norm = max(float(np.linalg.norm(chunk.astype(np.float64), axis=1).max())
                             for chunk in np.array_split(self._keys, max(1,(len(keys)+self.tile-1)//self.tile)))
        u = float(np.finfo(np.float32).eps) / 2
        work = (2*self._dims+4)*u
        self._gamma = work/(1-work) if work < .125 else np.inf
        self._tiny = 8*self._dims*float(np.finfo(np.float32).tiny)

    def _matvec(self, q):
        with np.errstate(over="ignore",invalid="ignore"):
            scores = self._keys @ q
        if not np.isfinite(scores).all():
            raise FloatingPointError("nonfinite FP32 reference score")
        return int(scores.argmax())

    def search(self, queries):
        """Return one ID for [dim] or an ID array for caller-ready [batch,dim].

        One score tile holds at most max_query_batch*tile FP32 scores.
        No waiting for other calls; a short final subbatch uses normal dispatch.
        """
        q = np.asarray(queries)
        if q.ndim not in (1,2) or q.shape[-1] != self._dims or q.dtype != np.float32:
            raise ValueError("queries must be [dim] or [batch,dim] FP32")
        if q.ndim == 1:
            if not np.isfinite(q).all():
                raise ValueError("queries must be finite")
            return self._matvec(np.ascontiguousarray(q))
        out = np.empty(len(q),dtype=np.int64)
        for i in range(0,len(q),self.max_query_batch):
            chunk = np.ascontiguousarray(q[i:i+self.max_query_batch])
            if not np.isfinite(chunk).all():
                raise ValueError("queries must be finite")
            if len(chunk) < self.batch_threshold or not np.isfinite(self._gamma):
                out[i:i+len(chunk)] = [self._matvec(x) for x in chunk]
            else:
                out[i:i+len(chunk)] = self._batch(chunk)
        return out

    def _batch(self, q):
        n = len(q)
        ids = np.zeros(n,dtype=np.int64)
        best = np.full(n,-np.inf,dtype=np.float32)
        second = best.copy()
        invalid = np.zeros(n,dtype=bool)
        rows = np.arange(n)
        for start in range(0,len(self._keys),self.tile):
            with np.errstate(over="ignore",invalid="ignore"):
                scores = q @ self._keys[start:start+self.tile].T
            invalid |= ~np.isfinite(scores).all(axis=1)
            scores[~np.isfinite(scores)] = -np.inf
            j = scores.argmax(axis=1)
            value = scores[rows,j].copy()
            scores[rows,j] = -np.inf
            runner_up = scores.max(axis=1)
            second = np.maximum.reduce([second,np.minimum(best,value),runner_up])
            better = value > best
            ids[better] = start+j[better]
            best = np.maximum(best,value)
            del scores
        # Both GEMM and GEMV may each err by gamma*norms+tiny per dot.
        # To stop either competitor crossing, allow four such errors plus
        # float64 comparison slack. Very close results use only the oracle.
        radius = 4*(self._gamma*self._max_norm*np.linalg.norm(q.astype(np.float64),axis=1)+self._tiny)
        radius += np.finfo(np.float64).eps*np.maximum(1.,radius)*8
        with np.errstate(invalid="ignore"):
            ambiguous = best.astype(np.float64)-second <= radius
        for i in np.flatnonzero(invalid | ambiguous):
            ids[i] = self._matvec(q[i])
        return ids
