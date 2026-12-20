import math

import torch
from native_scale_compete import ScaledLM
from native_uncertainty_stream import stream


def dataset(train):
    return torch.tensor([list(f"{a:02d}+{b:02d}={a+b:03d}".encode()) for a in range(100) for b in range(100) if ((min(a,b)*101+max(a,b))%7!=0)==train])
@torch.no_grad()
def evaluate(m,z):
    logits,state=stream(m,z[:,:6])
    out=[]
    for i in range(3):
        token=logits[:,-1:].argmax(-1);out.append(token)
        if i<2:logits,state=stream(m,token,state)
    pred=torch.cat(out,1)
    return float((pred==z[:,6:]).all(-1).float().mean())
def main():
    torch.set_num_threads(1)
    train,val=dataset(True),dataset(False)
    val=val[torch.randperm(len(val),generator=torch.Generator().manual_seed(999))[:256]]
    for seed in (17,29,43):
        for adaptive in (False,True):
            torch.manual_seed(seed);m=ScaledLM(32,2,adaptive)
            opt=torch.optim.AdamW(m.parameters(),lr=.002)
            g=torch.Generator().manual_seed(seed+100)
            for step in range(1,601):
                x=train[torch.randint(len(train),(16,),generator=g)]
                y=m(x[:,:-1])[0]
                loss=torch.nn.functional.cross_entropy(y[:,5:].flatten(0,1),x[:,6:].reshape(-1))
                opt.zero_grad();loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
                if step in (1,100,300,600):
                    m.eval()
                    with torch.no_grad():
                        a=m(val[:,:-1])[0][:,5:]
                        tf=float((a.argmax(-1)==val[:,6:]).all(-1).float().mean())
                        nll=float(torch.nn.functional.cross_entropy(a.flatten(0,1),val[:,6:].reshape(-1)))
                        free=evaluate(m,val)
                    m.train()
                    print({"seed": seed,"adaptive": adaptive,"step": step,"teacher_exact": tf,"free_exact": free,"answer_bpb": nll/math.log(2)},flush=True)
if __name__=='__main__':main()
