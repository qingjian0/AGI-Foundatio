"""Non-formal pinned real-text CPU study of the trainer's opt-in backend.

No release validator or production checkpoint is bypassed; this separate study
only imports the model builder and shared optimizer. No weights are published.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import resource
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from scripts import evaluate_anc_omega_byte as evaluator
from scripts import train_agi_100m_linear_attention as trainer

CONTEXT = 1024
UPDATES = 6
SEED = 5723
REMAT = 128
TRAIN = ("controlflow.rst", "fresh-python.rst")
HOLD = ("fresh-julia.md", "fresh-rust.md")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def grams(data: bytes) -> set[bytes]:
    return {data[i:i+32] for i in range(len(data)-31)}


def plan(directory, pins):
    docs = {}
    for item in json.loads(pins.read_text()):
        if item["file"] not in TRAIN+HOLD:
            continue
        b = (directory/item["file"]).read_bytes()
        blob = hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()
        assert sha(b) == item["sha256"] and blob == item["blob"]
        docs[item["file"]] = b
    assert set(docs) == set(TRAIN+HOLD)
    train_grams = set().union(*(grams(docs[n]) for n in TRAIN))
    held_grams = set().union(*(grams(docs[n]) for n in HOLD))
    schedule = []
    for i in range(3):
        for n in TRAIN:
            start = next(j for j in range(128+i*(CONTEXT+32),len(docs[n])-CONTEXT)
                         if not grams(docs[n][j:j+CONTEXT+1]) & held_grams
                         and all(j>=off+CONTEXT+1 or j+CONTEXT+1<=off
                                 for name,off,_ in schedule if name==n))
            schedule.append((n,start,docs[n][start:start+CONTEXT+1]))
    panels = []
    for n in HOLD:
        start = next(j for j in range(len(docs[n])-CONTEXT)
                     if not grams(docs[n][j:j+CONTEXT+1]) & train_grams)
        panels.append((n,start,docs[n][start:start+CONTEXT+1]))
    assert len(schedule) == UPDATES
    return schedule,panels


def tensor_hash(t):
    y=t.detach().contiguous()
    return sha(bytes(y.reshape(-1).view(torch.uint8).numpy()))


def state_hash(model,opt):
    # Check all named parameters and optimizer moment tensors, exactly.
    weights = {k:tensor_hash(v) for k,v in model.state_dict().items()}
    optimizer = {name:{k:tensor_hash(v) if torch.is_tensor(v) else v
                       for k,v in opt.state[p].items()}
                 for name,p in model.named_parameters()}
    return {"weights":weights,"optimizer":optimizer,"rng":tensor_hash(torch.get_rng_state())}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm",choices=("serial","reference_order"))
    p.add_argument("--data-dir",type=Path,required=True)
    p.add_argument("--pins",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    os.umask(0o077)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    seq,panels=plan(a.data_dir,a.pins)
    _,candidate=trainer.load_model_candidate(evaluator.MANIFEST)
    model=trainer.build_training_model(candidate,activation_checkpoint_chunk_size=REMAT,
                    reference_order_adjoint=a.arm=="reference_order")
    assert model.count_parameters()==99_807_776
    init={k:tensor_hash(v) for k,v in model.state_dict().items()}
    opt=trainer.optimizer_for(model,3e-5,.1)
    def score():
        model.eval()
        return {n:evaluator._score_bytes(model,w,CONTEXT,torch.device("cpu"))["bits_per_byte"]
                for n,_,w in panels}
    before=score()
    rows=[]
    for step,(n,offset,w) in enumerate(seq):
        model.train()
        lr=trainer.scheduled_learning_rate(step,UPDATES,3e-5,.20)
        for g in opt.param_groups:g["lr"]=lr
        ids=torch.tensor(list(w))[None]
        start=time.perf_counter()
        opt.zero_grad(set_to_none=True)
        z=model(ids[:,:-1])
        loss=F.cross_entropy(z.reshape(-1,256),ids[:,1:].flatten())
        forward=time.perf_counter()-start
        start=time.perf_counter()
        loss.backward()
        backward=time.perf_counter()-start
        start=time.perf_counter()
        assert all(q.grad is not None and torch.isfinite(q.grad).all() for q in model.parameters())
        grad_norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        update=time.perf_counter()-start
        value=float(loss.detach())
        assert math.isfinite(value)
        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        grad_hash={name:tensor_hash(q.grad) for name,q in model.named_parameters()}
        row=dict(step=step+1,source=n,offset=offset,window_sha=sha(w),lr=lr,
                 nats=value,grad_norm=float(grad_norm),forward=forward,backward=backward,
                 update=update,peak_kib=peak,grad_hash=grad_hash)
        rows.append(row)
        print(a.arm,step+1,value,forward,backward,update,peak,flush=True)
    after=score()
    result=dict(arm=a.arm,study_only=True,formal_release=False,
                model_parameters=model.count_parameters(),seed=SEED,context=CONTEXT,
                updates=UPDATES,processed_bytes=UPDATES*CONTEXT,unique_target_positions=UPDATES*CONTEXT,
                remat=REMAT,threads=2,precision="float32",torch=str(torch.__version__),
                backend=model.parameter_manifest()["solution"]["backend"],init=init,
                rows=rows,before=before,after=after,
                final=state_hash(model,opt),
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                rate=UPDATES*CONTEXT/sum(r["forward"]+r["backward"]+r["update"] for r in rows),
                held=[dict(source=n,offset=i,sha=sha(w)) for n,i,w in panels])
    a.out.write_text(json.dumps(result,indent=2,allow_nan=False))
    print(a.arm,"done",before,after,result["rate"],result["peak_kib"],flush=True)


if __name__=="__main__":
    main()
