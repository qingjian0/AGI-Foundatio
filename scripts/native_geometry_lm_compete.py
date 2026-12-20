import hashlib
import json
import math
import time
from pathlib import Path

import torch
from native_gated_fcp import chunk
from native_gated_lm_compete import LM
from native_geometry_scan import parallel
from torch.nn import functional as F


def bounded_write(k, u, b, a):
    """Unit keys and k.u=1. Bound ||a(I-b u k^T)||_2 by one."""
    z = u - k
    # Work with a times the shear, avoiding division by tiny retention.
    rad = (1 - a.square()) * (1 - (a * (1 - b)).square())
    # Avoid infinite sqrt gradients at saturated sigmoid gates.
    limit = torch.where(rad > 0, rad.clamp_min(1e-30).sqrt(), 0.)
    shear = a * b * z.norm(dim=-1)
    return k + (limit / shear.clamp_min(1e-12)).clamp(max=1).unsqueeze(-1) * z


def check_bound():
    g = torch.Generator().manual_seed(2026)
    def sample(*shape):
        return torch.rand(*shape, generator=g, dtype=torch.float64)
    k = F.normalize(sample(128, 8) - .5, dim=-1)
    raw = k / (.01 + sample(*k.shape))
    u = raw / (k * raw).sum(-1, keepdim=True)
    a, b = sample(128), sample(128)
    a[:3] = torch.tensor([1., 0., 1.])
    b[:3] = torch.tensor([1., 1., 0.])
    a.requires_grad_()
    b.requires_grad_()
    w = bounded_write(k, u, b, a)
    op = a[:, None, None] * (torch.eye(8, dtype=k.dtype) -
         b[:, None, None] * w[:, :, None] * k[:, None, :])
    assert torch.linalg.matrix_norm(op, ord=2).max() <= 1 + 1e-10
    torch.testing.assert_close((k * w).sum(-1), torch.ones_like(a))
    w.square().sum().backward()
    assert torch.isfinite(a.grad).all() and torch.isfinite(b.grad).all()


class GeometryLM(LM):
    def __init__(self,geometry):
        super().__init__(True)
        self.geometry=geometry
    def forward(self,x):
        x=self.emb(x)
        n,t,d=x.shape
        h=self.h;p=d//h
        for l in self.blocks:
            q,k,v,b,a=l["proj"](l["norm"](x)).split((d,d,d,h,h),-1)
            def pack(z):return z.reshape(n,t,h,p).transpose(1,2).reshape(n*h,t,p)
            q,k,v=map(pack,(q,k,v))
            q,k=F.normalize(q,dim=-1),F.normalize(k,dim=-1)
            b=b.sigmoid().transpose(1,2).reshape(n*h,t)
            a=(-F.softplus(a-4)).exp().transpose(1,2).reshape(n*h,t)
            s=x.new_zeros(n*h,p,p)
            if not self.geometry:y,_=chunk(q,k,v,b,a,s,32)
            else:
                stat=parallel(k,a,torch.zeros_like(k[:,0]))
                u=k/(stat+.1)
                u=u/(k*u).sum(-1,keepdim=True).clamp_min(1e-8)
                if self.geometry == "bounded":
                    u = bounded_write(k, u, b, a)
                ys=[]
                for i in range(0,t,32):
                    Q,K,U,V=q[:,i:i+32],k[:,i:i+32],u[:,i:i+32],v[:,i:i+32]
                    B=b[:,i:i+32,None]
                    log=a[:,i:i+32].log().cumsum(-1)
                    P=log.exp()
                    R=(log[:,:,None]-log[:,None,:]).clamp_max(0).exp().tril()
                    L=torch.eye(Q.shape[1],device=x.device,dtype=x.dtype)+torch.tril(B*(K@U.transpose(-1,-2))*R,-1)
                    E=torch.linalg.solve_triangular(L,B*(V-P[:,:,None]*(K@s)),upper=False,unitriangular=True)
                    ys.append(P[:,:,None]*(Q@s)+((Q@U.transpose(-1,-2))*R)@E)
                    s=P[:,-1,None,None]*s+U.transpose(-1,-2)@(R[:,-1,:,None]*E)
                y=torch.cat(ys,1)
            x=x+l["out"](y.reshape(n,h,t,p).transpose(1,2).reshape(n,t,d))
            x=x+l["ff"](x)
        return self.norm(x)@self.emb.weight.T

def main():
    torch.set_num_threads(1)
    check_bound()
    root=Path(__file__).resolve().parents[1]
    paths=sorted((p for p in root.rglob("*.md") if ".git" not in p.parts and p.stat().st_size>=512),key=lambda p:hashlib.sha256(p.relative_to(root).as_posix().encode()).hexdigest())
    cut=max(1,len(paths)//5)
    groups=[b"\n".join(p.read_bytes() for p in ps) for ps in (paths[cut:],paths[:cut])]
    print(json.dumps({"corpus_sha": [hashlib.sha256(x).hexdigest() for x in groups],"corpus_bytes": list(map(len,groups))}),flush=True)
    tr,te=[torch.tensor(list(x)) for x in groups]
    def batch(data,g,t):
        i=torch.randint(len(data)-t,(256//t,),generator=g)[:,None]+torch.arange(t+1)
        z=data[i];return z[:,:-1],z[:,1:]
    for seed in (17,29,43):
        for geo in (False,True,"bounded"):
            torch.manual_seed(seed)
            m=GeometryLM(geo)
            x=torch.randint(256,(2,65))
            with torch.no_grad():torch.testing.assert_close(m(x)[:,:33],m(x[:,:33]),atol=1e-4,rtol=1e-4)
            opt=torch.optim.AdamW(m.parameters(),lr=.002)
            g=torch.Generator().manual_seed(seed)
            start=time.perf_counter()
            for step in range(1,601):
                x,y=batch(tr,g,128)
                loss=F.cross_entropy(m(x).reshape(-1,256),y.flatten())
                assert torch.isfinite(loss)
                opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
                if step in (200,600):
                    elapsed=time.perf_counter()-start
                    with torch.no_grad():
                        for t in (32,128,256):
                            eg=torch.Generator().manual_seed(2026)
                            losses=[]
                            for _ in range(16):
                                x,y=batch(te,eg,t)
                                losses.append(float(F.cross_entropy(m(x).reshape(-1,256),y.flatten())))
                            print(json.dumps({"seed": seed,"geometry": geo,"step": step,"length": t,"params": sum(p.numel() for p in m.parameters()),"bpb": sum(losses)/len(losses)/math.log(2),"seconds": elapsed}),flush=True)
if __name__=="__main__":main()
