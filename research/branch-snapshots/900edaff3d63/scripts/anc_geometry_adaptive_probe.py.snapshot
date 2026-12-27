"""Online geometry-only spectral-budget calibration for repeated Delta writes.

All rows are matched synthetic diagnostics. The cap policies receive only the
current normalized key, aggregate prior key covariance, dimension, and history
count; no future keys, target values, held-out labels or true capacity labels.
"""
from __future__ import annotations

import argparse
import json
import numpy as np

try:
    from anc_geometry_edit_probe import dataset
except ModuleNotFoundError as exc:
    # Local research workspace uses the unprefixed sibling filename.
    if exc.name != "anc_geometry_edit_probe":
        raise
    from geometry_edit_probe import dataset

ATOL = 1e-9
POLICIES = ("fixed_1.05", "fixed_1.2", "online_local", "online_global")
METHODS = ("delta",) + tuple(f"{kind}_{policy}" for kind in ("clip", "trust") for policy in POLICIES)


def cap_from_online_geometry(c, k, count, ridge):
    """All cap rules are fixed before evaluation and independent of values."""
    b, d = k.shape
    caps = [np.full(b, 1.05), np.full(b, 1.2)]
    if count == 0:
        return np.stack(caps+[np.ones(b), np.ones(b)])
    h = c - ridge*np.eye(d)
    local = (np.einsum("bi,bij,bj->b", k, h, k)/count - 1/d)/(1-1/d)
    # Expected squared projection under a uniformly selected historical key,
    # after subtracting the isotropic reference. No use of a test key ID.
    local = np.clip(local, 0, 1)
    # Isotropy-corrected normalized squared Frobenius measure.
    # For a rank-one history it is one; isotropic history gives zero.
    global_score = np.clip((np.sum(h*h, axis=(1,2))/(count*count)-1/d)/(1-1/d),0,1)
    warmup = count/(count+d)
    caps.extend([1+0.2*local*warmup, 1+0.2*global_score*warmup])
    return np.stack(caps)


def trust_and_clip(c, k, caps):
    """Compute all cap-constrained true optima and radial clips together.

    For beta=1, ||I-u k^T||_2 = ||u|| when k^T u=1 and d>=2.
    The exact quadratic KKT solution uses (C+mu I)^(-1)k and a monotone
    bisection in nonnegative mu. Feasible high endpoints are returned.
    """
    eigenvalues, eigenvectors = np.linalg.eigh(c)
    projections = np.einsum("bji,bj->bi", eigenvectors, k)

    def coefficients(mu):
        raw = projections[None] / (eigenvalues[None] + mu[...,None])
        return raw / np.sum(projections[None]*raw, axis=-1, keepdims=True)

    def norm2(mu):
        return np.sum(coefficients(mu)**2, axis=-1)

    lo = np.zeros_like(caps)
    full = np.einsum("bij,bj->bi", eigenvectors, coefficients(lo)[0])
    z = full-k
    scales = np.minimum(1, np.sqrt(np.maximum(caps*caps-1,0))/np.maximum(np.linalg.norm(z,axis=-1),1e-30)[None])
    clips = k[None]+scales[...,None]*z[None]
    exact_one = caps <= 1+1e-15
    active = (norm2(lo)>caps*caps)&~exact_one
    hi = np.broadcast_to(np.maximum(1,eigenvalues[:,-1]),caps.shape).copy()
    for _ in range(64):
        bad = active&(norm2(hi)>caps*caps)
        if not np.any(bad):
            break
        hi[bad] *= 2
    else:
        raise AssertionError("failed to bracket trust multiplier")
    for _ in range(40):
        mid = (lo+hi)/2
        bad = norm2(mid)>caps*caps
        lo=np.where(active&bad,mid,lo)
        hi=np.where(active&~bad,mid,hi)
    coeff = coefficients(np.where(active,hi,0))
    trusts = np.einsum("bij,mbj->mbi",eigenvectors,coeff)
    trusts=np.where(exact_one[...,None],k[None],trusts)
    return np.concatenate([k[None],clips,trusts],axis=0)


def run(seed,rho,n,d,batch,vdim,edits,ridge):
    x, initial, indices, updates = dataset(seed,rho,batch,n,d,vdim,edits)
    m=len(METHODS)
    s=np.zeros((m,batch,d,vdim))
    c=np.broadcast_to(ridge*np.eye(d),(batch,d,d)).copy()
    target=initial.copy()
    rows=np.arange(batch)
    maxerr=np.zeros(m)
    peak=np.ones(m)
    maxviolation=np.zeros(m)
    sumcap=np.zeros(m)
    sumspec=np.zeros(m)
    maxsvd=np.zeros(m)
    caps_log=[]
    for t in range(n+edits):
        i=np.full(batch,t) if t<n else indices[:,t-n]
        k=x[rows,i];v=initial[rows,i] if t<n else updates[:,t-n]
        target[rows,i]=v
        # Cap selection is prior to observing the correction residual.
        p=cap_from_online_geometry(c,k,t,ridge)
        u=trust_and_clip(c,k,p)
        caps=np.concatenate([np.ones((1,batch)),p,p],axis=0)
        caps_log.append(caps)
        projection=np.sum(u*k[None],axis=-1)
        np.testing.assert_allclose(projection,1,rtol=0,atol=ATOL)
        # Current state transition bound: test every step for every table.
        spec=np.sqrt(1+np.sum((u-k[None])**2,axis=-1))
        assert np.all(spec<=caps+ATOL)
        peak=np.maximum(peak,spec.max(axis=1))
        maxviolation=np.maximum(maxviolation,(spec-caps).max(axis=1))
        sumcap+=caps.sum(axis=1)
        sumspec+=spec.sum(axis=1)
        # True trust solution must dominate corresponding feasible line clip
        # for the instantaneous quadratic; no hard assertion on future MSE.
        cost=np.einsum("mbi,bij,mbj->mb",u,c,u)
        assert np.all(cost<=cost[:1]+ATOL)
        assert np.all(cost[1+len(POLICIES):]<=cost[1:1+len(POLICIES)]+ATOL)
        if t in (0,n-1,n+edits-1):
            A=np.eye(d)-u[...,None]*k[None,:,None,:]
            svd=np.linalg.svd(A,compute_uv=False)[...,0]
            maxsvd=np.maximum(maxsvd,np.max(np.abs(svd-spec),axis=1))
            np.testing.assert_allclose(svd,spec,rtol=0,atol=ATOL)
        error=v[None]-np.einsum("bd,mbdv->mbv",k,s)
        s+=u[...,None]*error[:,:,None,:]
        current=np.einsum("bd,mbdv->mbv",k,s)
        maxerr=np.maximum(maxerr,np.max(np.abs(current-v[None]),axis=(1,2)))
        np.testing.assert_allclose(current,np.broadcast_to(v,current.shape),rtol=0,atol=ATOL)
        assert np.isfinite(s).all()
        c+=k[...,None]*k[:,None,:]
    pred=np.einsum("bnd,mbdv->mbnv",x,s)
    diff=(pred-target[None])**2
    cap_array=np.stack(caps_log,axis=1).reshape(m,-1)
    total=(n+edits)*batch
    return [dict(seed=seed,rho=rho,keys=n,key_dim=d,load=n/d,method=method,
                 current_checks=total,max_current_error=float(maxerr[i]),
                 all_mse=float(diff[i].mean()), untouched_mse=float(diff[i,:,n//2:].mean()),
                 edited_set_mse=float(diff[i,:,:n//2].mean()),
                 max_step_spectral_norm=float(peak[i]),max_cap_violation=float(maxviolation[i]),
                 max_svd_formula_error=float(maxsvd[i]),mean_cap=float(sumcap[i]/total),
                 mean_step_norm=float(sumspec[i]/total),p95_cap=float(np.quantile(cap_array[i],.95)))
            for i,method in enumerate(METHODS)]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--keys",type=int,nargs="+",default=[8,16,24,48])
    p.add_argument("--dim",type=int,default=16)
    p.add_argument("--batch",type=int,default=32)
    p.add_argument("--value-dim",type=int,default=8)
    p.add_argument("--edits",type=int,default=128)
    p.add_argument("--ridge",type=float,default=.1)
    p.add_argument("--rhos",type=float,nargs="+",default=[0,.5,.9])
    p.add_argument("--seeds",type=int,nargs="+",default=[17,29,43])
    args=p.parse_args()
    if min(args.keys)<4 or args.dim<2 or min(args.batch,args.value_dim,args.edits)<1 or args.ridge<=0 or any(not 0<=r<1 for r in args.rhos):
        p.error("invalid configuration")
    runs=[]
    for n in args.keys:
        for rho in args.rhos:
            for seed in args.seeds:
                # Same seed streams within each cell, never tune on outputs.
                runs.extend(run(seed,rho,n,args.dim,args.batch,args.value_dim,args.edits,args.ridge))
    summary=[]
    for n in args.keys:
        for rho in args.rhos:
            for method in METHODS:
                group=[r for r in runs if r["keys"]==n and r["rho"]==rho and r["method"]==method]
                summary.append(dict(keys=n,load=n/args.dim,rho=rho,method=method,
                    **{k:float(np.mean([r[k] for r in group])) for k in ("all_mse","untouched_mse","edited_set_mse","mean_cap","p95_cap","mean_step_norm")},
                    max_step_spectral_norm=max(r["max_step_spectral_norm"] for r in group)))
    print(json.dumps(dict(numpy=np.__version__,config=vars(args),passed=True,
                        current_checks=sum(r["current_checks"] for r in runs),
                        max_current_error=max(r["max_current_error"] for r in runs),
                        max_cap_violation=max(r["max_cap_violation"] for r in runs),
                        max_svd_formula_error=max(r["max_svd_formula_error"] for r in runs),
                        rows=runs,summary=summary),indent=2))


if __name__=="__main__":
    main()
