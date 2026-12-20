"""Independent NumPy audit of slot_sparse_scan (commit f9abb699...).

Implements the submitted stable-sort suffix recurrence without torch and
compares against a sequential forward and analytic reverse-mode reference.
Finite differences use the polynomial extension at beta=0 and beta=1,
rather than clipping perturbations to [0,1].
"""
from __future__ import annotations

import json
import numpy as np


def sparse(ids, values, beta, initial):
    if ids.shape[1] == 0:
        return initial.copy()
    order = np.argsort(ids, axis=1, kind="stable")
    ids = np.take_along_axis(ids, order, axis=1)
    b = np.take_along_axis(beta[..., 0], order, axis=1)
    product = 1-b
    step = 1
    while step < ids.shape[1]:
        same = ids[:, :-step] == ids[:, step:]
        combined = product[:, :-step]*np.where(same, product[:, step:], np.ones_like(product[:, step:]))
        product = np.concatenate([combined, product[:, -step:]], axis=1)
        step *= 2
    same_next = ids[:, :-1] == ids[:, 1:]
    suffix = np.concatenate([np.where(same_next,product[:, 1:],np.ones_like(product[:, 1:])),np.ones_like(product[:, :1])], axis=1)
    first = np.concatenate([np.ones_like(ids[:, :1],dtype=bool),~same_next],axis=1)
    retained=np.zeros_like(initial[:,:,0])
    rows = np.arange(len(ids))[:, None]
    np.add.at(retained, (rows,ids), np.where(first,product,np.zeros_like(product)))
    touched=np.zeros_like(retained,dtype=bool)
    touched[rows,ids]=True
    retention=np.where(touched,retained,np.ones_like(retained))
    ordered_values=np.take_along_axis(values,order[...,None],axis=1)
    additions=np.zeros_like(initial)
    np.add.at(additions,(rows,ids),(b*suffix)[...,None]*ordered_values)
    return retention[...,None]*initial+additions


def sequential(ids,values,beta,initial,cotangent=None):
    s=initial.copy()
    rows=np.arange(len(ids))
    before=[]
    for t in range(ids.shape[1]):
        i=ids[:,t]
        prev=s[rows,i].copy()
        if cotangent is not None:
            before.append(prev)
        s[rows,i]=prev+beta[:,t]*(values[:,t]-prev)
    if cotangent is None:
        return s
    gs=cotangent.copy()
    gv=np.empty_like(values)
    gb=np.empty_like(beta)
    for t in range(ids.shape[1]-1,-1,-1):
        i=ids[:,t]
        g=gs[rows,i].copy()
        gv[:,t]=beta[:,t]*g
        gb[:,t,0]=np.sum(g*(values[:,t]-before[t]),axis=-1)
        gs[rows,i]=(1-beta[:,t])*g
    return s,(gv,gb,gs)


def finite_difference(ids,args,cotangent,eps=1e-5):
    out=[]
    for a in args:
        grad=np.empty_like(a)
        for pos in np.ndindex(a.shape):
            old=a[pos]
            a[pos]=old+eps
            plus=np.sum(sparse(ids,*args)*cotangent)
            a[pos]=old-eps
            minus=np.sum(sparse(ids,*args)*cotangent)
            a[pos]=old
            grad[pos]=(plus-minus)/(2*eps)
        out.append(grad)
    return out


def run():
    results=[]
    for seed in (17,29,43):
        rng=np.random.default_rng(seed)
        for slots,t,pattern in [(5,0,"empty"),(6,1,"beta0"),(6,1,"beta1"),(5,3,"repeat"),
                                (7,5,"interleave"),(8,9,"random"),(8,17,"collision")]:
            idx=rng.integers(0,slots,size=(2,t))
            v=rng.normal(size=(2,t,3))
            beta=rng.uniform(size=(2,t,1))
            init=rng.normal(size=(2,slots,3))
            if pattern in ("repeat","collision"):
                idx.fill(0)
            elif pattern=="interleave":
                idx[:]=np.arange(t)%2
            if pattern=="beta0":
                beta.fill(0)
            elif pattern=="beta1":
                beta.fill(1)
            else:
                beta[:,::3]=1
                beta[:,1::3]=0
            g=rng.normal(size=init.shape)
            y,grads=sequential(idx,v,beta,init,g)
            z=sparse(idx,v,beta,init)
            args=(v.copy(),beta.copy(),init.copy())
            fd=finite_difference(idx,args,g)
            flat=[float(np.max(np.abs(a-b))) if a.size else 0. for a,b in zip(grads,fd)]
            ye=float(np.max(np.abs(y-z)))
            assert ye<=1e-12, (seed,t,pattern,ye)
            assert max(flat)<=1e-8,(seed,t,pattern,flat)
            for row in range(len(idx)):
                absent=np.setdiff1d(np.arange(slots),idx[row])
                assert np.array_equal(z[row,absent],init[row,absent])
                assert np.array_equal(grads[2][row,absent],g[row,absent])
            results.append(dict(seed=seed,length=t,slots=slots,pattern=pattern,
                output_error=ye,fd_value_error=flat[0],fd_beta_error=flat[1],fd_initial_error=flat[2],
                fd_checks=sum(a.size for a in args)))
    wide=[]
    rng=np.random.default_rng(7303)
    for slots,t in [(4,129),(16,257),(512,1025),(1,4097)]:
        idx=rng.integers(0,slots,size=(2,t)); v=rng.normal(size=(2,t,4)); beta=rng.uniform(size=(2,t,1)); init=rng.normal(size=(2,slots,4))
        beta[:,::7]=1;beta[:,1::7]=0
        error=float(np.max(np.abs(sequential(idx,v,beta,init)-sparse(idx,v,beta,init))))
        assert error<=1e-12
        wide.append(dict(slots=slots,length=t,output_error=error))
    low_precision=[]
    # Diagnostic of rounding in 1-beta and repeated scatter accumulation.
    # NumPy low precision emulation, not PyTorch GPU execution.
    idx=np.zeros((1,8193),dtype=np.int64)
    v=np.ones((1,8193,1),dtype=np.float64)
    for dt, b in [(np.float16,1e-4),(np.float32,1e-8),(np.float64,1e-4)]:
        beta=np.full((1,8193,1),b,dtype=dt)
        init=np.zeros((1,1,1),dtype=dt)
        ref=sequential(idx,v,beta.astype(np.float64),init.astype(np.float64)).item()
        seq=sequential(idx,v.astype(dt),beta,init).item()
        scan=sparse(idx,v.astype(dt),beta,init).item()
        low_precision.append(dict(dtype=dt.__name__,beta=float(beta[0,0,0]),length=8193,
                                  rounded_factor=float((1-beta)[0,0,0]),
                                  sequential=seq,sparse=scan,float64_ref=ref,
                                  sequential_error=abs(seq-ref),sparse_error=abs(scan-ref)))
    print(json.dumps(dict(numpy=np.__version__,passed=True,finite_difference_cases=results,
                          max_fd_error=max(max(r["fd_value_error"],r["fd_beta_error"],r["fd_initial_error"]) for r in results),
                          finite_differences=sum(r["fd_checks"] for r in results),
                          long_forward_cases=wide,low_precision_diagnostic=low_precision),indent=2))


if __name__=="__main__":
    run()
