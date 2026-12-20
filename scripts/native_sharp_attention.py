import math

import torch
from torch import nn


def sparsemax(z):
    s=z.sort(-1,descending=True).values
    k=torch.arange(1,z.size(-1)+1,device=z.device)
    c=s.cumsum(-1)-1
    r=(s*k>c).sum(-1,keepdim=True).clamp_min(1)
    return (z-c.gather(-1,r-1)/r).clamp_min(0)
def weights(z,mode):
    if mode=="softmax":return z.softmax(-1)
    if mode=="scaled":return (z*math.log(z.size(-1))/math.log(32)).softmax(-1)
    if mode=="sparse":return sparsemax(z)
    return nn.functional.one_hot(z.argmax(-1),z.size(-1)).float()
def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        for n in (32,256,2048,16384):
            for gap in (2.,4.,8.):
                g=torch.Generator().manual_seed(seed)
                z=torch.randn(128,n,generator=g)
                idx=torch.randint(n,(128,1),generator=g)
                z.scatter_(1,idx,gap)
                for mode in ("softmax","scaled","sparse","hard"):
                    p=weights(z,mode)
                    torch.testing.assert_close(p.sum(-1),torch.ones(128),atol=1e-5,rtol=1e-5)
                    print({"seed": seed,"n": n,"gap": gap,"mode": mode,"accuracy": float((p.argmax(-1)==idx[:,0]).float().mean()),"mass": float(p.gather(1,idx).mean()),"support": float((p>0).float().sum(-1).mean())},flush=True)
if __name__=="__main__":main()
