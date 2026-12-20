import hashlib
import json
import math
import time
from pathlib import Path

import torch
from native_mqar_compete import Attention
from native_scale_compete import ScaledLM
from torch.nn import functional as F


def main():
    torch.set_num_threads(1)
    root=Path(__file__).resolve().parents[1]
    paths=sorted(p for p in root.rglob("*.md") if ".git" not in p.parts and p.stat().st_size>=512)
    assert len(paths)>=2
    docs=[(p.relative_to(root).as_posix(),p.read_bytes()) for p in paths]
    docs.sort(key=lambda x:hashlib.sha256(x[0].encode()).hexdigest())
    cut=max(1,len(docs)//5)
    train=b"\n".join(v for _,v in docs[cut:])
    test=b"\n".join(v for _,v in docs[:cut])
    assert min(len(train),len(test))>128
    print(json.dumps({"train_bytes": len(train),"test_bytes": len(test),"train_sha": hashlib.sha256(train).hexdigest(),"test_sha": hashlib.sha256(test).hexdigest(),"test_paths": [p for p,_ in docs[:cut]]}),flush=True)
    tr=torch.tensor(list(train));te=torch.tensor(list(test))
    def batch(data,g,n=8,t=32):
        idx=torch.randint(len(data)-t,(n,),generator=g)[:,None]+torch.arange(t+1)
        z=data[idx];return z[:,:-1],z[:,1:]
    def logits(m,x):
        y=m(x)
        return y[0] if isinstance(y,tuple) else y
    for seed in (17,29,43):
        target=sum(p.numel() for p in ScaledLM(32,2,False).parameters())
        width=min(range(16,81,4),key=lambda d:abs(sum(p.numel() for p in Attention(d).parameters())-target))
        for mode in ("attention","fixed","adaptive"):
            torch.manual_seed(seed)
            m=Attention(width) if mode=="attention" else ScaledLM(32,2,mode=="adaptive")
            opt=torch.optim.AdamW(m.parameters(),lr=.002)
            g=torch.Generator().manual_seed(seed)
            start=time.perf_counter()
            for step in range(1,401):
                x,y=batch(tr,g)
                loss=F.cross_entropy(logits(m,x).reshape(-1,256),y.flatten())
                opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
                if step in (100,200,400):
                    eg=torch.Generator().manual_seed(2026)
                    with torch.no_grad():
                        losses=[]
                        for _ in range(16):
                            x,y=batch(te,eg)
                            losses.append(float(F.cross_entropy(logits(m,x).reshape(-1,256),y.flatten())))
                    print(json.dumps({"seed": seed,"mode": mode,"step": step,"params": sum(p.numel() for p in m.parameters()),"heldout_bpb": sum(losses)/len(losses)/math.log(2),"train_bytes_seen": step*256,"seconds": time.perf_counter()-start}),flush=True)
if __name__=="__main__":main()
