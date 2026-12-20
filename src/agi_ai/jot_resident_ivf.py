"""Packed INT4 spherical IVF: retain codes, original IDs and small centroids.

This is a NumPy CPU retrieval component, not a language-model or GPU claim.
The fixed codec matches jot_compressed.encode/decode for 32-D unit keys.
The adaptive codec uses a per-row max-absolute scale. Cosine normalization
cancels the positive scalar at decode time, so no scale array is retained.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("expected a finite matrix")
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(norm == 0) or not np.isfinite(norm).all():
        raise ValueError("zero vectors have undefined cosine similarity")
    return x / norm


def pack_int4(keys: np.ndarray, codec: str = "adaptive") -> np.ndarray:
    """Two signed, offset-by-seven values per byte; pad odd width with zero."""
    x = _unit(keys)
    def quantize(gain):
        return np.clip(np.rint(x * gain), -7, 7).astype(np.int8)
    if codec == "fixed":
        q = quantize(14.0)
    elif codec == "adaptive":
        q = quantize(7.0 / np.max(np.abs(x), axis=1, keepdims=True))
    elif codec == "cosine":
        # Offline discrete search optimizing angular reconstruction on each
        # row. No candidate/scale IDs retained; decoded direction is sufficient.
        row_gain = 7.0 / np.max(np.abs(x), axis=1, keepdims=True)
        q = np.zeros(x.shape, dtype=np.int8)
        best = np.full(len(x), -np.inf, dtype=np.float32)
        for gain in [14.0, *(row_gain * factor for factor in (.8, .9, 1., 1.1, 1.2, 1.3, 1.4, 1.5))]:
            candidate = quantize(gain)
            norm = np.linalg.norm(candidate.astype(np.float32), axis=1)
            score = np.full(len(x), -np.inf, dtype=np.float32)
            np.divide(np.sum(x * candidate, axis=1), norm, out=score, where=norm > 0)
            update = score > best
            q[update], best[update] = candidate[update], score[update]
    else:
        raise ValueError("codec must be fixed, adaptive or cosine")
    if not np.any(q, axis=1).all():
        raise ValueError("fixed codec rounded a row entirely to zero")
    q = (q + 7).astype(np.uint8)
    if q.shape[1] % 2:
        q = np.pad(q, ((0, 0), (0, 1)), constant_values=7)
    return (q[:, 0::2] << 4) | q[:, 1::2]


def unpack_int4(codes: np.ndarray, width: int) -> np.ndarray:
    """Decode only the supplied block, with cosine normalization."""
    x = np.empty((len(codes), codes.shape[1] * 2), dtype=np.float32)
    x[:, 0::2] = codes >> 4
    x[:, 1::2] = codes & 15
    x = x[:, :width]
    x -= 7
    return _unit(x)


@dataclass(frozen=True)
class SearchResult:
    ids: np.ndarray
    scores: np.ndarray
    scanned: np.ndarray
    maximum_decoded_rows: int


class PackedIVF:
    """Immutable resident index; no raw or decoded key matrix is retained."""

    def __init__(self, codes: np.ndarray, width: int, *, clusters: int = 256,
                 train_rows: int = 16384, iterations: int = 10,
                 block_rows: int = 4096, seed: int = 17):
        codes = np.asarray(codes)
        if (codes.ndim != 2 or codes.dtype != np.uint8 or width < 1
                or codes.shape[1] != (width + 1) // 2 or len(codes) < 1):
            raise ValueError("invalid packed unsigned-byte matrix or width")
        if len(codes) > np.iinfo(np.int32).max:
            raise ValueError("index exceeds int32 ID capacity")
        if not 1 <= clusters <= min(train_rows, len(codes)):
            raise ValueError("clusters must fit in training sample")
        if min(train_rows, iterations, block_rows) < 1:
            raise ValueError("training and block sizes must be positive")
        if np.any((codes >> 4) == 15) or np.any((codes & 15) == 15):
            raise ValueError("illegal nibble; signed offset range is 0..14")
        if width % 2 and np.any((codes[:, -1] & 15) != 7):
            raise ValueError("odd-width padding nibble must encode zero")
        self.width = width
        self.block_rows = block_rows
        rng = np.random.default_rng(seed)
        train_ids = rng.choice(len(codes), min(len(codes), train_rows), replace=False)
        train = unpack_int4(codes[train_ids], width)
        centers = train[:clusters].copy()
        for _ in range(iterations):
            sums = np.zeros_like(centers)
            for start in range(0, len(train), block_rows):
                block = train[start:start + block_rows]
                labels = (block @ centers.T).argmax(axis=1)
                np.add.at(sums, labels, block)
            used = np.linalg.norm(sums, axis=1) != 0
            centers[used] = _unit(sums[used])
        del train
        labels = np.empty(len(codes), dtype=np.int32)
        for start in range(0, len(codes), block_rows):
            block = unpack_int4(codes[start:start + block_rows], width)
            labels[start:start + len(block)] = (block @ centers.T).argmax(axis=1)
        order = np.argsort(labels, kind="stable").astype(np.int32)
        counts = np.bincount(labels, minlength=clusters)
        self.codes = codes[order]  # Own compact physical, list-contiguous copy.
        self.ids = order
        self.offsets = np.concatenate([[0], counts.cumsum()]).astype(np.int64)
        self.centers = centers
        for arr in (self.codes, self.ids, self.offsets, self.centers):
            arr.setflags(write=False)

    @classmethod
    def from_keys(cls, keys: np.ndarray, *, codec: str = "fixed",
                  block_rows: int = 4096, **kwargs) -> PackedIVF:
        keys = np.asarray(keys)
        if keys.ndim != 2 or not len(keys) or not keys.shape[1] or block_rows < 1:
            raise ValueError("expected nonempty key matrix and positive block_rows")
        packed = np.empty((len(keys), (keys.shape[1] + 1) // 2), dtype=np.uint8)
        for start in range(0, len(keys), block_rows):
            packed[start:start + block_rows] = pack_int4(keys[start:start + block_rows], codec)
        return cls(packed, keys.shape[1], block_rows=block_rows, **kwargs)

    @property
    def resident_bytes(self) -> dict[str, int]:
        """Exact payload bytes; excludes Python/allocator object overhead."""
        return {name: getattr(self, name).nbytes
                for name in ("codes", "ids", "offsets", "centers")}

    def search(self, queries: np.ndarray, probes: int = 4) -> SearchResult:
        """Route to populated lists; probes=0 is exhaustive over packed keys.

        Decode at most block_rows rows at any scoring call. Batch all queries
        assigned to a populated list, sharing its decoded blocks; cap each
        score matrix at 128*block_rows elements. Tie-break on original ID.
        """
        queries = _unit(queries)
        if queries.shape[1] != self.width or len(queries) == 0 or probes < 0:
            raise ValueError("invalid query width/count or probe count")
        active = np.flatnonzero(np.diff(self.offsets))
        if probes == 0:
            groups = [(np.arange(len(queries)), 0, len(self.ids))]
        else:
            k = min(probes, len(active))
            scores = queries @ self.centers[active].T
            ranks = np.argsort(-scores, axis=1, kind="stable")[:, :k]
            routed = active[ranks]
            groups = [(np.flatnonzero(np.any(routed == cluster, axis=1)),
                       int(self.offsets[cluster]), int(self.offsets[cluster + 1]))
                      for cluster in np.unique(routed)]
        best = np.full(len(queries), -np.inf, dtype=np.float32)
        ids = np.full(len(queries), -1, dtype=np.int32)
        scanned = np.zeros(len(queries), dtype=np.int64)
        maximum = 0
        for group, lo, hi in groups:
            scanned[group] += hi - lo
            for start in range(lo, hi, self.block_rows):
                stop = min(start + self.block_rows, hi)
                block = unpack_int4(self.codes[start:stop], self.width)
                original_ids = self.ids[start:stop]
                maximum = max(maximum, len(block))
                for j in range(0, len(group), 128):
                    rows = group[j:j + 128]
                    scores = queries[rows] @ block.T
                    values = scores.max(axis=1)
                    # argmax tie can occur with quantization, including duplicates.
                    candidates = np.where(scores == values[:, None],
                                          original_ids[None, :], np.iinfo(np.int32).max)
                    winners = candidates.min(axis=1)
                    take = (values > best[rows]) | ((values == best[rows]) & (winners < ids[rows]))
                    best[rows[take]] = values[take]
                    ids[rows[take]] = winners[take]
        if np.any(ids < 0) or not np.isfinite(best).all():
            raise RuntimeError("empty/nonfinite retrieval result")
        return SearchResult(ids, best, scanned, maximum)
