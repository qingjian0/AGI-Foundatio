"""Componentwise finite-horizon bounds in real arithmetic."""
import torch
from .anc_matrix_scan import matrix_prefix
from .anc_local_state_bounds import local_bidirectional_bounds, local_state_bounds, local_state_bounds

@torch.no_grad()
def channel_bounds(x,w,h0,h,g,dx, *, intersect=True, parallel=False, forward_parallel=False, forward_parallel=False):
    prev=torch.cat((h0[:,None],h[:,:-1]),1)
    z=x+torch.einsum("gij,btgj->btgi",w,prev)
    r=(z.tanh()-h).abs()
    m=w.abs()
    if forward_parallel:
        eh=local_state_bounds(x,w,h0,h)[...,None].expand_as(h)
        for _ in range(2):
            ep=torch.cat((torch.zeros_like(eh[:,:1]),eh[:,:-1]),1)
            radius=torch.einsum("gij,btgj->btgi",m,ep)
            slope=1-(z.abs()-radius).clamp_min(0).tanh().square()
            eh=torch.minimum(eh,matrix_prefix(slope.unsqueeze(-1)*m,r))
        ep=torch.cat((torch.zeros_like(eh[:,:1]),eh[:,:-1]),1)
        radius=torch.einsum("gij,btgj->btgi",m,ep)
        slope=1-(z.abs()-radius).clamp_min(0).tanh().square()
    else:
        if forward_parallel:
        eh=local_state_bounds(x,w,h0,h)[...,None].expand_as(h)
        for _ in range(2):
            ep=torch.cat((torch.zeros_like(eh[:,:1]),eh[:,:-1]),1)
            radius=torch.einsum("gij,btgj->btgi",m,ep)
            slope=1-(z.abs()-radius).clamp_min(0).tanh().square()
            eh=torch.minimum(eh,matrix_prefix(slope.unsqueeze(-1)*m,r))
        ep=torch.cat((torch.zeros_like(eh[:,:1]),eh[:,:-1]),1)
        radius=torch.einsum("gij,btgj->btgi",m,ep)
        slope=1-(z.abs()-radius).clamp_min(0).tanh().square()
    else:
        e=torch.zeros_like(h0)
            es=[]
            slopes=[]
            for t in range(h.shape[1]):
                radius=torch.einsum("gij,bgj->bgi",m,e)
                slope=1-(z[:,t].abs()-radius).clamp_min(0).tanh().square()
                e=r[:,t]+slope*radius
                es.append(e)
                slopes.append(slope)
            eh=torch.stack(es,1)
            slope=torch.stack(slopes,1)
    nxt=torch.cat((dx[:,1:],torch.zeros_like(dx[:,:1])),1)
    a=g+torch.einsum("gji,btgj->btgi",w,nxt)
    rd=(dx-(1-h.square())*a).abs()
    if parallel:
        matrix=slope.unsqueeze(-1)*m.transpose(-1,-2)
        ed=matrix_prefix(matrix.flip(1),(rd+2*eh*a.abs()).flip(1)).flip(1)
    else:
        d=torch.zeros_like(h0)
        ds=[]
        for t in reversed(range(h.shape[1])):
            d=rd[:,t]+2*eh[:,t]*a[:,t].abs()+slope[:,t]*torch.einsum("gji,bgj->bgi",m,d)
            ds.append(d)
        ed=torch.stack(ds[::-1],1)
    ep=torch.cat((torch.zeros_like(eh[:,:1]),eh[:,:-1]),1)
    ew=(torch.einsum("btgi,btgj->gij",ed,prev.abs())+
        torch.einsum("btgi,btgj->gij",dx.abs()+ed,ep)).amax((-1,-2))
    eh0=torch.einsum("gji,bgj->bgi",m,ed[:,0]).abs().sum(-1)
    valid=torch.isfinite(eh).all((1,3))&torch.isfinite(ed).all((1,3))&(h.abs().amax((1,3))<=1)
    raw = (torch.where(valid,eh.amax((1,3)),float("inf")),
            torch.where(valid,ed.sum(-1).amax(1),float("inf")),
            torch.where(valid.all(0)&torch.isfinite(ew),ew,float("inf")),
            torch.where(valid&torch.isfinite(eh0),eh0,float("inf")))

    # Both independently valid certificates bound the same norms.
    if not intersect:
        return raw
    scalar = local_bidirectional_bounds(x,w,h0,h,g,dx)
    return tuple(torch.minimum(a,b) for a,b in zip(raw,scalar))
