"""Exact chunked rank-one memory scan, including zero decay."""
import torch


def chunked_memory_scan(k,q,d,w,b,state,block=32):
    if block < 1:
        raise ValueError("block must be positive")
    if k.shape[1] == 0:
        return w,state
    outputs=[]
    for K,Q,D,W,B in zip(*(x.split(block,1) for x in (k,q,d,w,b))):
        n=K.shape[1]
        i=torch.arange(n,device=K.device)
        mask=i[:,None]>=i[None,:]
        factors=torch.where(i[None,:,None]>i[:,None,None],D[:,None,:,:],1.)
        P=factors.cumprod(2).transpose(1,2)*mask[None,:,:,None]
        G=P*K[:,None,:,:]
        prefix=D.cumprod(1)
        L=torch.eye(n,device=K.device,dtype=K.dtype)+(torch.einsum("bik,bijk->bij",K,G)*B).tril(-1)
        rhs=W-B*torch.einsum("bik,bkv->biv",K*prefix,state)
        u=torch.linalg.solve_triangular(L,rhs,upper=False,unitriangular=True)
        reads=torch.einsum("bik,bkv->biv",Q*prefix,state)+torch.einsum("bij,bjv->biv",torch.einsum("bik,bijk->bij",Q,G).tril(),u)
        state=prefix[:,-1,:,None]*state+torch.einsum("bjk,bjv->bkv",G[:,-1],u)
        outputs.append(reads)
    return torch.cat(outputs,1),state
