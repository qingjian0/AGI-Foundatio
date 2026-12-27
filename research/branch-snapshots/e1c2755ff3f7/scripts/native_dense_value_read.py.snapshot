"""Inference-only nearest-vector value lookup smoke, not model integration."""
import unittest

import numpy as np

from native_dense_search import DenseFP32Search


class DenseValueRead:
    """Read the payload of the nearest key by FP32 dot product.

    This intentionally does not infer whether a query is present: every finite
    query with finite scores returns the nearest key. Values never score keys.
    No neural attention, training, external service, or automatic batching.
    """

    def __init__(self, keys, values, **search_options):
        keys = np.asarray(keys)
        values = np.asarray(values)
        if (keys.ndim != 2 or values.ndim < 1 or len(values) != len(keys)
                or values.dtype.kind not in "biufSU"):
            raise ValueError("values must be one non-object payload row per key")
        self._index = DenseFP32Search(keys, **search_options)
        self._values = np.array(values, copy=True, order="C")
        self._values.flags.writeable = False

    def read(self, queries):
        """Return (IDs, payloads), preserving caller row order and payload shape."""
        ids = self._index.search(queries)
        values = self._values[ids]
        return ids, values.copy() if isinstance(values,np.ndarray) else values


class DemoTests(unittest.TestCase):
    def test_heldout_near_ties_and_independent_payload(self):
        r=np.random.default_rng(173)
        keys=r.standard_normal((4096,32),dtype=np.float32)
        keys/=np.linalg.norm(keys,axis=1,keepdims=True)
        q=r.standard_normal((35,32),dtype=np.float32)
        top=np.argpartition(-(q@keys.T),1,axis=1)[:,:2]
        delta=keys[top[:,0]]-keys[top[:,1]]
        delta/=np.linalg.norm(delta,axis=1,keepdims=True)
        ties=q-(q*delta).sum(axis=1,keepdims=True)*delta+1e-7*delta
        queries=np.concatenate([q,ties])[r.permutation(70)]
        # Independent payload generator, not derived from the key geometry.
        payload_rng=np.random.default_rng(347)
        values=payload_rng.integers(0,10000,size=(len(keys),2,3),dtype=np.int32)
        expected=np.array([int((keys@row).argmax()) for row in queries])
        reader=DenseValueRead(keys,values,tile=127)
        ids,out=reader.read(queries)
        assert out.shape==(70,2,3)
        np.testing.assert_array_equal(ids,expected)
        np.testing.assert_array_equal(out,values[expected])
        new_values=values[::-1].copy()
        new_ids,new_out=DenseValueRead(keys,new_values,tile=127).read(queries)
        np.testing.assert_array_equal(new_ids,ids)
        np.testing.assert_array_equal(new_out,new_values[expected])
        self.assertGreater(np.count_nonzero(np.any(out!=new_out,axis=(1,2))),0)
        print("held-out nearest IDs and independent payloads: 70/70; reordered payloads keep IDs")

    def test_tie_order_single_empty_and_payload_ownership(self):
        keys=np.array([[1.,0.],[0.,1.],[1.,0.]],dtype=np.float32)
        values=np.array([["first"],["second"],["later"]])
        reader=DenseValueRead(keys,values,tile=2,batch_threshold=2)
        values[:]="wrong"
        for query,expected in [(keys[0],0),(keys[1],1)]:
            row,data=reader.read(query)
            self.assertEqual(row,expected)
            self.assertEqual(data.shape,(1,))
            data[0]="changed"
        ids,payload=reader.read(keys[[1,0,1]])
        np.testing.assert_array_equal(ids,[1,0,1])
        np.testing.assert_array_equal(payload,[["second"],["first"],["second"]])
        ids,values=reader.read(keys[:0])
        self.assertEqual(ids.shape,(0,))
        self.assertEqual(values.shape,(0,1))

    def test_invalid_metadata_and_query(self):
        keys=np.eye(2,dtype=np.float32)
        for value in (np.array(3),np.arange(1),np.empty(2,dtype=object)):
            with self.assertRaises(ValueError):
                DenseValueRead(keys,value)
        with self.assertRaises(ValueError):
            DenseValueRead(keys,np.arange(2)).read(np.array([np.inf,0.],dtype=np.float32))


if __name__=="__main__":
    unittest.main(verbosity=2)
