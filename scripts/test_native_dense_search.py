import unittest
from unittest.mock import patch

import numpy as np

from native_dense_search import DenseFP32Search


def oracle(k,q):
    return np.array([int((k@x).argmax()) for x in q],dtype=np.int64)


class SearchTests(unittest.TestCase):
    def test_dispatch_and_arbitrary_sizes(self):
        r=np.random.default_rng(42)
        k=r.normal(size=(205,19)).astype('f')
        q=r.normal(size=(52,19)).astype('f')[::2]
        search=DenseFP32Search(k,tile=11,batch_threshold=4)
        for b in (0,1,3,4,7,13,26):
            expected=oracle(k,q[:b])
            with patch.object(search,'_batch',wraps=search._batch) as batched:
                np.testing.assert_array_equal(search.search(q[:b]),expected)
                self.assertEqual(batched.call_count,int(b>=4))
        self.assertEqual(search.search(q[0]),int(oracle(k,q[:1])[0]))

    def test_capped_subbatches_and_partial_final_chunk(self):
        r=np.random.default_rng(53)
        k=r.normal(size=(103,7)).astype('f')
        q=r.normal(size=(72,7)).astype('f')[::2]
        search=DenseFP32Search(k,tile=11,batch_threshold=4,max_query_batch=8)
        for b,calls in ((3,[]),(4,[4]),(8,[8]),(9,[8]),(12,[8,4]),(19,[8,8]),(29,[8,8,8,5])):
            with patch.object(search,'_batch',wraps=search._batch) as batched:
                np.testing.assert_array_equal(search.search(q[:b]),oracle(k,q[:b]))
                self.assertEqual([len(x.args[0]) for x in batched.call_args_list],calls)
        q[-1,0]=np.nan
        with self.assertRaises(ValueError):
            search.search(q)

    def test_ties_and_replay_across_subbatches(self):
        k=np.array([[-1.,0.],[1.,0.],[0.,1.],[1.,0.],[0.,1.]],dtype='f')
        q=np.tile(np.eye(2,dtype='f'),(5,1))
        search=DenseFP32Search(k,tile=2,batch_threshold=2,max_query_batch=3)
        with patch.object(search,'_matvec',wraps=search._matvec) as matvec:
            np.testing.assert_array_equal(search.search(q),np.tile([1,2],5))
            self.assertEqual(matvec.call_count,len(q))

    def test_boundary_tie_and_close_scores_fall_back(self):
        k=np.array([[-1.,0.], [0.,1.], [1.,0.], [0.,0.], [1.,0.],
                    [np.nextafter(np.float32(1),np.float32(0)),0.]],dtype='f')
        q=np.array([[1.,0.], [0.,1.]],dtype='f')
        search=DenseFP32Search(k,tile=3,batch_threshold=2)
        with patch.object(search,'_matvec',wraps=search._matvec) as matvec:
            np.testing.assert_array_equal(search.search(q),[2,1])
            self.assertEqual(matvec.call_count,1)
        search=DenseFP32Search(k[[0,1,2,3,5]],tile=3,batch_threshold=2)
        with patch.object(search,'_matvec',wraps=search._matvec) as matvec:
            np.testing.assert_array_equal(search.search(q),[2,1])
            self.assertEqual(matvec.call_count,1)

    def test_100k_diffuse_and_deliberate_near_tie(self):
        r=np.random.default_rng(151)
        k=r.normal(size=(100000,64)).astype('f')
        k/=np.linalg.norm(k,axis=1,keepdims=True)
        q=r.normal(size=(32,64)).astype('f')
        q/=np.linalg.norm(q,axis=1,keepdims=True)
        top=np.argpartition(-(q@k.T),1,axis=1)[:,:2]
        delta=k[top[:,0]]-k[top[:,1]]
        delta/=np.linalg.norm(delta,axis=1,keepdims=True)
        q_tie=q-(q*delta).sum(1,keepdims=True)*delta+1e-7*delta
        rows=np.concatenate([q,q_tie])
        search=DenseFP32Search(k,tile=8192,batch_threshold=8)
        with patch.object(search,'_matvec',wraps=search._matvec) as matvec:
            np.testing.assert_array_equal(search.search(rows),oracle(k,rows))
            self.assertGreaterEqual(matvec.call_count,24)
            self.assertLess(matvec.call_count,64)
            print(f"100k: {len(rows)}/64 agree; {matvec.call_count} ambiguous rows replayed")

    def test_index_copies_input(self):
        k=np.eye(2,dtype='f')
        search=DenseFP32Search(k)
        k[:]=0
        self.assertEqual(search.search(np.array([0,1],dtype='f')),1)

    def test_invalid_inputs_and_fail_closed(self):
        for k in (np.zeros((0,3),dtype='f'),np.zeros((3,0),dtype='f'),np.ones(3,dtype='f'),
                  np.ones((3,3)),np.full((3,3),np.nan,dtype='f')):
            with self.assertRaises(ValueError):
                DenseFP32Search(k)
        for bad in (0,True,1.5):
            with self.assertRaises(ValueError):
                DenseFP32Search(np.eye(2,dtype='f'),tile=bad)
        for bad in (0,True,1.5,4):
            with self.assertRaises(ValueError):
                DenseFP32Search(np.eye(2,dtype='f'),max_query_batch=bad)
        search=DenseFP32Search(np.eye(2,dtype='f'))
        for q in (np.ones(2),np.ones(3,dtype='f'),np.array([np.inf,1.],dtype='f')):
            with self.assertRaises(ValueError):
                search.search(q)
        search=DenseFP32Search(np.full((2,2),np.finfo(np.float32).max,dtype='f'),batch_threshold=1)
        with self.assertRaises(FloatingPointError):
            search.search(np.full((2,2),2,dtype='f'))


if __name__=='__main__':
    unittest.main(verbosity=2)
