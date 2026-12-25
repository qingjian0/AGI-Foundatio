"""CPU reference competition; input files must be independently reviewed."""
import argparse
import json
import math
import time
from pathlib import Path

import torch

from agi_ai.anc_ridge_model import RidgeANC
from agi_ai.anc_scalable import ScalableANC


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--train",required=True)
    p.add_argument("--heldout",required=True)
    p.add_argument("--steps",type=int,default=500)
    p.add_argument("--length",type=int,default=32)
    p.add_argument("--output",required=True)
    args=p.parse_args()
    torch.set_num_threads(1)
    train,dev=[torch.tensor(list(Path(f).read_bytes()),dtype=torch.long) for f in (args.train,args.heldout)]
    if min(len(train),len(dev))<=args.length or torch.equal(train,dev):
        raise ValueError("invalid corpus split")
    out=Path(args.output)
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for seed in (17,29,53):
        gen=torch.Generator().manual_seed(seed)
        starts=torch.randint(len(train)-args.length,(args.steps,2),generator=gen)
        for name,cls,dim in (("recurrent",ScalableANC,0),("delta",ScalableANC,8),("ridge",RidgeANC,8)):
            torch.manual_seed(seed)
            model=cls(width=32,layers=2,group_dim=8,memory_dim=dim)
            opt=torch.optim.AdamW(model.parameters(),lr=.001)
            def loss(batch, model=model):
                return torch.nn.functional.cross_entropy(model(batch[:,:-1])[0].flatten(0,1),batch[:,1:].flatten())
            t=time.perf_counter()
            for offsets in starts:
                batch=torch.stack([train[i:i+args.length+1] for i in offsets])
                opt.zero_grad()
                l=loss(batch)
                l.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                opt.step()
            elapsed=time.perf_counter()-t
            model.eval()
            with torch.no_grad():
                batches=dev.unfold(0,args.length+1,args.length)
                bpb=sum(loss(b[None]).item() for b in batches)/len(batches)/math.log(2)
            row={"model": name,"seed": seed,"parameters": sum(p.numel() for p in model.parameters()),"heldout_bpb": bpb,"seconds": elapsed,"training_bytes": args.steps*2*args.length}
            rows.append(row)
            torch.save({"model": model.state_dict(),"optimizer": opt.state_dict(),"metrics": row},out/f"{name}-{seed}.pt")
            print(json.dumps(row),flush=True)
    (out/"results.json").write_text(json.dumps(rows,indent=2))

if __name__=="__main__":
    main()
