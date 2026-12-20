"""CALM-inspired independent recursive supervision objective."""
import torch
from native_omega_core import OmegaLM
from torch.nn import functional as F


def objective(model,tokens):
    x=model.emb(tokens[:,:-1])
    aux=[]
    anchor=x
    for i,block in enumerate(model.blocks):
        if i:
            x=x+model.cross[i-1].tanh()*anchor
        x,a=block(x)
        if i==0:
            anchor=x
        aux.append(a)
    logits,gates=[],[]
    for _ in range(model.steps):
        x=x+model.refine(x)
        logits.append(model.norm(x)@model.emb.weight.T)
        gates.append(model.halt(x).squeeze(-1))
    target=tokens[:,1:]
    teacher=logits[-1].detach()
    loss=F.cross_entropy(logits[-1].flatten(0,1),target.flatten())
    for y,g in zip(logits[:-1],gates[:-1]):
        ce=F.cross_entropy(y.flatten(0,1),target.flatten())
        kl=F.kl_div(F.log_softmax(y.float(),-1),teacher.float().softmax(-1),reduction="sum")/target.numel()
        agree=(y.detach().argmax(-1)==teacher.argmax(-1)).float()
        loss=loss+(ce+.5*kl+F.binary_cross_entropy_with_logits(g,agree))/max(1,model.steps-1)
    return loss+.01*torch.stack(aux).mean()

def smoke():
    torch.manual_seed(17)
    torch.set_num_threads(1)
    m=OmegaLM()
    opt=torch.optim.AdamW(m.parameters(),lr=.001)
    for _ in range(3):
        x=torch.randint(256,(2,17))
        opt.zero_grad()
        loss=objective(m,x)
        assert loss.isfinite()
        loss.backward()
        assert m.halt.weight.grad.isfinite().all()
        assert m.halt.weight.grad.abs().sum()>0
        opt.step()
    print("PASS exit supervision",float(loss.detach()))
if __name__=="__main__":
    smoke()
