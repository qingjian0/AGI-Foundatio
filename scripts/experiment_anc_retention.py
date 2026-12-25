"""Train from scratch on delayed key/value recall; compare retention initializations."""
import argparse
import copy
import json

import torch

from agi_ai.anc_scalable import ScalableANC


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--steps",type=int,default=300)
    p.add_argument("--seeds",nargs="+",type=int,default=[0,1,2])
    p.add_argument("--facts",nargs="+",type=int,default=[4,16,32])
    p.add_argument("--curriculum",action="store_true")
    a=p.parse_args()
    torch.set_num_threads(1)
    def batch(g,n,b=16):
        keys=torch.rand(b,32,generator=g).argsort(dim=1)[:,:n]
        vals=torch.randint(32,(b,n),generator=g)
        query=torch.randint(n,(b,1),generator=g)
        x=torch.stack((keys,vals+32),dim=-1).flatten(1)
        x=torch.cat((x,torch.full((b,16),64),keys.gather(1,query)),dim=1)
        return x,vals.gather(1,query).squeeze(1)+32
    for seed in a.seeds:
        torch.manual_seed(seed)
        base=ScalableANC(width=32,layers=2,group_dim=8,memory_dim=16,vocab=65)
        for n in a.facts:
            if not 1<=n<=32:
                raise ValueError("facts must be 1..32")
            for mode in ("default","multiscale"):
                model=copy.deepcopy(base).use_memory_backend("chunked",32)
                if mode=="multiscale":
                    model.initialize_memory_retention(2,1024)
                opt=torch.optim.AdamW(model.parameters(),lr=0.003)
                g=torch.Generator().manual_seed(seed+1000)
                for step in range(a.steps):
                    stage=min(n, 2**min(5, (step*6)//max(1,a.steps))) if a.curriculum else n
                    x,y=batch(g,stage)
                    opt.zero_grad(set_to_none=True)
                    logits,_=model(x)
                    loss=torch.nn.functional.cross_entropy(logits[:,-1],y)
                    loss.backward()
                    opt.step()
                g=torch.Generator().manual_seed(seed+2000)
                correct=0
                with torch.no_grad():
                    for _ in range(16):
                        x,y=batch(g,n)
                        logits,_=model(x)
                        correct+=(logits[:,-1].argmax(-1)==y).sum().item()
                print(json.dumps({"seed": seed,"facts": n,"mode": mode,"steps": a.steps,"curriculum": a.curriculum,"accuracy": correct/256}),flush=True)
if __name__=="__main__":
    main()
