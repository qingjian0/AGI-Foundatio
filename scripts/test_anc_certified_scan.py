import json
import platform
import time
import unittest

import numpy as np
from anc_certified_scan import adjoint, affine_scan, serial, serial_grad, solve


def example(T,q,seed,B=2,G=3,D=4):
    r=np.random.default_rng(seed)
    x=r.normal(0,.65,(T,B,G,D))
    w=r.normal(size=x.shape+(D,))
    w*=q/np.max(np.sum(np.abs(w),axis=-1),axis=-1)[...,None,None]
    h0=r.normal(size=x.shape[1:])
    g=r.normal(size=x.shape)
    return x,w,h0,g

def sweep():
    out=[]
    for T in (1,17,128,512,4096):
        for q in (.3,.85,1.05,1.4):
            for seed in (13,79,20261220):
                x,w,h0,g=example(T,q,seed)
                t=time.perf_counter()
                f=solve(x,w,h0)
                a=adjoint(x,w,h0,g,f)
                elapsed=time.perf_counter()-t
                h=serial(x,w,h0)
                refs=serial_grad(h,w,h0,g)
                fe=np.max(np.abs(f.h-h))
                ge=[float(np.max(np.abs(v-r))) for v,r in zip((a.dx,a.dw,a.dh0),refs)]
                # Small FP allowance is only for the empirical comparison,
                # not a directed-rounding proof.
                assert np.all(np.abs(f.h-h)<=f.error+2e-12)
                for v,r,b in zip((a.dx,a.dw,a.dh0),refs,a.bounds):
                    assert np.all(np.abs(v-r)<=b+2e-12)
                assert max(ge)<=1e-8+2e-12
                assert fe<=1e-10+2e-12
                out.append({'T': T,'q': q,'seed': seed,'forward_accepted': f.accepted,
                    'gradient_accepted': a.accepted,'iterations': f.iterations,
                    'state_error': float(fe),'gradient_error': max(ge),
                    'state_bound': float(np.max(f.error)),
                    'gradient_bound': float(max(np.max(b) for b in a.bounds)),
                    'seconds': elapsed})
    return out

class Tests(unittest.TestCase):
    def test_scan_order(self):
        r=np.random.default_rng(9)
        a=r.normal(size=(13,2,3,3))*.1
        b=r.normal(size=(13,2,3)); h0=r.normal(size=(2,3))
        h=h0; expected=[]
        for A,v in zip(a,b):
            h=np.einsum('...ij,...j->...i',A,h)+v; expected.append(h)
        np.testing.assert_allclose(affine_scan(a,b,h0),expected,rtol=1e-13,atol=1e-13)
    def test_scan_ragged_and_empty(self):
        # Noncommuting matrices, nonzero initial state, arbitrary lengths.
        rng = np.random.default_rng(20261220)
        for n in (0,1,2,3,4,5,7,8,9,16,17,63,64,65,513):
            a = rng.normal(size=(n,2,3,3)) * .2
            b = rng.normal(size=(n,2,3))
            h = rng.normal(size=(2,3))
            h0 = h.copy()
            expected = np.empty_like(b)
            for i in range(n):
                h = np.einsum("...ij,...j->...i", a[i], h) + b[i]
                expected[i] = h
            ac, bc = a.copy(), b.copy()
            np.testing.assert_allclose(affine_scan(a,b,h0),expected,
                                       rtol=1e-13,atol=1e-13)
            np.testing.assert_array_equal(a,ac)
            np.testing.assert_array_equal(b,bc)

    def test_budget_fallback(self):
        x,w,h0,g=example(17,1.4,8)
        f=solve(x,w,h0,max_iter=0)
        self.assertFalse(f.accepted)
        np.testing.assert_array_equal(f.h,serial(x,w,h0))
        a=adjoint(x,w,h0,g,f)
        self.assertFalse(a.accepted)
        for v,r in zip((a.dx,a.dw,a.dh0),serial_grad(f.h,w,h0,g)):
            np.testing.assert_array_equal(v,r)
    def test_gradient_replay(self):
        x,w,h0,g=example(17,.85,17)
        f=solve(x,w,h0)
        self.assertTrue(f.accepted)
        a=adjoint(x,w,h0,g,f,tol=0.)
        self.assertFalse(a.accepted)
    def test_finite_difference(self):
        x,w,h0,g=example(5,.85,11,B=1,G=1,D=2)
        f=solve(x,w,h0); a=adjoint(x,w,h0,g,f)
        for arg,grad in zip((x,w,h0),(a.dx,a.dw,a.dh0)):
            for i in np.ndindex(arg.shape):
                old=arg[i]; step=1e-5
                arg[i]=old+step; plus=np.sum(serial(x,w,h0)*g)
                arg[i]=old-step; minus=np.sum(serial(x,w,h0)*g)
                arg[i]=old
                self.assertAlmostEqual((plus-minus)/(2*step),grad[i],places=8)
    def test_chunking(self):
        x,w,h0,_g=example(47,.85,7)
        h=h0; parts=[]
        for start,end in ((0,1),(1,9),(9,31),(31,47)):
            f=solve(x[start:end],w[start:end],h)
            parts.append(f.h); h=f.h[-1]
        np.testing.assert_allclose(np.concatenate(parts),serial(x,w,h0),rtol=0,atol=1e-9)
    def test_saturated_noncontracting(self):
        # Global |W| scan overflows for this long saturated recurrence.
        T=2048
        x=np.full((T,1,1,1),6.)
        w=np.full((T,1,1,1,1),2.)
        h0=np.ones((1,1,1)); g=np.ones_like(x)
        f=solve(x,w,h0)
        a=adjoint(x,w,h0,g,f)
        self.assertTrue(f.accepted)
        self.assertTrue(a.accepted)
        np.testing.assert_allclose(f.h,serial(x,w,h0),atol=1e-10,rtol=0)
        for v,r in zip((a.dx,a.dw,a.dh0),serial_grad(serial(x,w,h0),w,h0,g)):
            np.testing.assert_allclose(v,r,atol=1e-8,rtol=0)
    def test_bad_inputs(self):
        x,w,h0,_g=example(2,.85,4)
        with self.assertRaises(ValueError): solve(x.astype(np.float32),w,h0)
        with self.assertRaises(ValueError): solve(x,w,h0,tol=float('nan'))
    def test_sweep(self):
        rows=sweep()
        self.assertEqual(len(rows),60)
        self.assertTrue(any(r['gradient_accepted'] for r in rows))
        self.assertTrue(any(not r['gradient_accepted'] for r in rows))
        with open('anc_certified_scan_results.json','w') as file:
            json.dump({'python': platform.python_version(),'numpy': np.__version__,
              'device': 'CPU','rows': rows},file,indent=2)

if __name__=='__main__':
    unittest.main(verbosity=2)

