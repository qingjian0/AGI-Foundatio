import hashlib
import json
import math
import time
from pathlib import Path

import torch
from native_dhm_chunk import chunk
from native_dhm_compete import LM
from torch.nn import functional as F


def main():
    torch.set_num_threads(1)
    root=Path(__file__).resolve().parents[1]
    paths=sorted((p for p in root.rglob("*.md") if ".git" not in p.parts and p.stat().st_size>=512),key=lambda p:hashlib.sha256(p.relative_to(root).as_posix().encode()).hexdigest())
    cut=max(1,len(paths)//5)
    tr,te=[torch.tensor(list(b"\n".join(p.read_bytes() for p in group))) for group in (paths[cut:],paths[:cut])]
    def batch(data,g,t):
        idx=torch.randint(len(data)-t,(256//t,),generator=g)[:,None]+torch.arange(t+1)
        z=data[idx];return z[:,:-1],z[:,1:]
    def logits(m,x):
        y=m(x);return y[0] if isinstance(y,tuple) else y
    for seed in (17,29,43):
        for t in (32,128):
            torch.manual_seed(seed)
            base=LM(4,True)
            import copy
            for size in (0,16,32):
                m=copy.deepcopy(base)
                if size:
                    for block in m.blocks:
                        mem=block.mem
                        mem.forward=lambda x,state=None,mem=mem:chunk(mem,x,state,size)  # noqa: B023
                x,_=batch(te,torch.Generator().manual_seed(99),t)
                torch.testing.assert_close(logits(m,x),logits(base,x),atol=2e-4,rtol=2e-4)
                opt=torch.optim.AdamW(m.parameters(),lr=.002)
                g=torch.Generator().manual_seed(seed)
                start=time.perf_counter()
                for step in range(200):
                    x,y=batch(tr,g,t)
                    loss=F.cross_entropy(logits(m,x).reshape(-1,256),y.flatten())
                    opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
                elapsed=time.perf_counter()-start
                eg=torch.Generator().manual_seed(2026)
                with torch.no_grad():
                    losses=[]
                    for _ in range(16):
                        x,y=batch(te,eg,t)
                        losses.append(float(F.cross_entropy(logits(m,x).reshape(-1,256),y.flatten())))
                print(json.dumps({"seed": seed,"length": t,"chunk": size,"bpb": sum(losses)/len(losses)/math.log(2),"seconds": elapsed,"bytes_seen": 51200}),flush=True)
if __name__=="__main__":main()
