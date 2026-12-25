"""Block affine upper bounds for nonnegative recurrences in real arithmetic."""
import torch

from .anc_matrix_scan import matrix_prefix


@torch.no_grad()
def block_upper(a,b,upper,block_size):
    """Refine a supplied valid upper bound; all inputs must be nonnegative."""
    d=b.shape[-1]
    if block_size<=0 or d%block_size:
        raise ValueError("block size must divide state dimension")
    if a.shape!=(*b.shape,d) or upper.shape!=b.shape:
        raise ValueError("incompatible shapes")
    if not all(torch.isfinite(v).all() and (v>=0).all() for v in (a,b,upper)):
        raise ValueError("expected finite nonnegative inputs")
    prev=torch.cat((torch.zeros_like(upper[:,:1]),upper[:,:-1]),1)
    pieces=[]
    for i in range(0,d,block_size):
        j=i+block_size
        rhs=b[...,i:j].clone()
        if i:
            rhs=rhs+(a[...,i:j,:i]@prev[...,:i,None]).squeeze(-1)
        if j<d:
            rhs=rhs+(a[...,i:j,j:]@prev[...,j:,None]).squeeze(-1)
        pieces.append(matrix_prefix(a[...,i:j,i:j],rhs))
    return torch.minimum(upper,torch.cat(pieces,-1))
