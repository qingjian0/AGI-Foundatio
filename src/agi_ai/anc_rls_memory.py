"""Experimental ridge-regression memory; no slot oracle or matrix inverse per write."""
import torch

def rls_step(memory, precision, key, value):
    """Unit-weight observation update; precision starts at I / ridge."""
    p = (precision @ key.unsqueeze(-1)).squeeze(-1)
    denominator = 1 + (key * p).sum(-1, keepdim=True)
    gain = p / denominator
    residual = value - (key.unsqueeze(-2) @ memory).squeeze(-2)
    memory = memory + gain.unsqueeze(-1) * residual.unsqueeze(-2)
    precision = precision - gain.unsqueeze(-1) * p.unsqueeze(-2)
    precision = (precision + precision.transpose(-1,-2)) * 0.5
    return memory, precision

def rls_scan(keys, values, queries, state=None, ridge=0.1):
    if ridge <= 0:
        raise ValueError("ridge must be positive")
    if state is None:
        b, _, k = keys.shape
        memory = keys.new_zeros(b,k,values.shape[-1])
        precision = torch.eye(k,device=keys.device,dtype=keys.dtype).expand(b,k,k) / ridge
    else:
        memory, precision = state
    reads = []
    for key,value,query in zip(keys.unbind(1),values.unbind(1),queries.unbind(1),strict=True):
        memory,precision = rls_step(memory,precision,key,value)
        reads.append((query.unsqueeze(-2) @ memory).squeeze(-2))
    return (torch.stack(reads,1) if reads else values[:, :0]), (memory,precision)
