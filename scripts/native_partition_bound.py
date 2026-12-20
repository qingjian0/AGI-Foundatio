import time

import torch
from torch.nn.functional import normalize


def search(q,k,groups,axis,angle,radius,center,mode):
    if mode=="ball":
        upper=q@center.T+radius
    else:
        phi=(q@axis.T).clamp(-1,1).acos()
        upper=(phi-angle).clamp_min(0).cos()
    order=upper.argsort(descending=True)
    best=-float("inf");idx=-1;count=0
    for j in order.tolist():
        if float(upper[j])+1e-5<best:break
        ids=groups[j]
        v=k[ids]@q
        val,pos=v.max(0)
        candidate=int(ids[pos])
        if float(val)>best or (float(val)==best and candidate<idx):
            best=float(val);idx=candidate
        count+=len(ids)
    return idx,count

def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        for n in (4096,65536):
            for spread in (.03,.15,.6):
                g=torch.Generator().manual_seed(seed)
                centers=normalize(torch.randn(64,64,generator=g),dim=-1)
                k=normalize(centers.repeat_interleave(n//64,0)+spread*torch.randn(n,64,generator=g),dim=-1)
                # Assign by observed geometry, not generator labels.
                labels=(k@centers.T).argmax(-1)
                groups=[torch.where(labels==j)[0] for j in range(64)]
                groups=[ids for ids in groups if len(ids)]
                center=torch.stack([k[ids].mean(0) for ids in groups])
                axis=normalize(center,dim=-1)
                radius=torch.stack([(k[ids]-c).norm(dim=-1).max() for ids,c in zip(groups,center)])
                angle=torch.stack([(k[ids]@a).clamp(-1,1).acos().max() for ids,a in zip(groups,axis)])
                q=normalize(k[torch.randint(n,(64,),generator=g)]+.1*torch.randn(64,64,generator=g),dim=-1)
                ref=(q@k.T).argmax(-1)
                for mode in ("ball","cone"):
                    start=time.perf_counter()
                    out=[search(x,k,groups,axis,angle,radius,center,mode) for x in q]
                    elapsed=time.perf_counter()-start
                    pred,count=zip(*out)
                    assert torch.equal(torch.tensor(pred),ref)
                    print({"seed": seed,"n": n,"spread": spread,"mode": mode,"recall": 1.,"fraction": sum(count)/(64*n),"seconds": elapsed},flush=True)
if __name__=="__main__":main()
