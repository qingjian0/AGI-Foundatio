"""Experimental ridge-regression memory; no slot oracle or matrix inverse per write."""
import torch

def rls_step(memory, precision, key, value):
    """Unit-weight observation update; precision starts at I / ridge."""
    key = key.to(precision.dtype)
    value = value.to(precision.dtype)
    p = (precision @ key.unsqueeze(-1)).squeeze(-1)
    denominator = 1 + (key * p).sum(-1, keepdim=True)
    gain = p / denominator
    residual = value - (key.unsqueeze(-2) @ memory).squeeze(-2)
    memory = memory + gain.unsqueeze(-1) * residual.unsqueeze(-2)
    # Expand Joseph form using rank-one products instead of dense matmuls.
    precision = (precision - gain.unsqueeze(-1) * p.unsqueeze(-2)
                 - p.unsqueeze(-1) * gain.unsqueeze(-2)
                 + denominator.unsqueeze(-1) * gain.unsqueeze(-1) * gain.unsqueeze(-2))
    precision = (precision + precision.transpose(-1,-2)) * 0.5
    return memory, precision

def rls_scan(keys, values, queries, state=None, ridge=0.1):
    if ridge <= 0:
        raise ValueError("ridge must be positive")
    if state is None:
        b, _, k = keys.shape
        memory = keys.new_zeros(b,k,values.shape[-1],dtype=torch.float64)
        precision = torch.eye(k,device=keys.device,dtype=torch.float64).expand(b,k,k) / ridge
    else:
        memory, precision = state
    reads = []
    for key,value,query in zip(keys.unbind(1),values.unbind(1),queries.unbind(1),strict=True):
        memory,precision = rls_step(memory,precision,key,value)
        reads.append((query.to(memory.dtype).unsqueeze(-2) @ memory).squeeze(-2).to(values.dtype))
    return (torch.stack(reads,1) if reads else values[:, :0]), (memory,precision)

def diagonal_ridge_scan(keys, values, queries, state=None, ridge=0.1):
    """Differentiable diagonal covariance baseline; exact for diagonal Gram."""
    if ridge <= 0:
        raise ValueError("ridge must be positive")
    if state is None:
        b, _, d = keys.shape
        cross = keys.new_zeros(b,d,values.shape[-1],dtype=torch.float64)
        diagonal = keys.new_full((b,d),ridge,dtype=torch.float64)
    else:
        cross, diagonal = state
    reads = []
    for k,v,q in zip(keys.unbind(1),values.unbind(1),queries.unbind(1),strict=True):
        k,v,q = k.double(),v.double(),q.double()
        diagonal = diagonal + k.square()
        cross = cross + k.unsqueeze(-1)*v.unsqueeze(-2)
        reads.append(((q/diagonal).unsqueeze(-2) @ cross).squeeze(-2).to(values.dtype))
    return (torch.stack(reads,1) if reads else values[:,:0]), (cross,diagonal)
