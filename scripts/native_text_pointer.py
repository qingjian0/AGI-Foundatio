import torch
from native_scale_compete import ScaledLM
from native_uncertainty_stream import stream


def batch(g,b,n,depth,family):
    if family=="permutation":
        e=torch.rand(b,n,generator=g).argsort(-1)
    elif family=="functional":
        e=torch.randint(n,(b,n),generator=g)
    else:
        order=torch.rand(b,n,generator=g).argsort(-1)
        e=torch.empty_like(order).scatter_(1,order,order.roll(-1,1))
    s=torch.randint(n,(b,),generator=g)
    x=s
    for _ in range(depth):x=e.gather(1,x[:,None]).squeeze(1)
    rows=[]
    for i in range(b):
        order=torch.randperm(n,generator=g)
        text="".join(f"{int(j):02d}>{int(e[i,j]):02d};" for j in order)
        text+=f"Q{int(s[i]):02d}/{depth:02d}={int(x[i]):02d}"
        rows.append(list(text.encode()))
    return torch.tensor(rows)

@torch.no_grad()
def evaluate(m,z):
    logits,state=stream(m,z[:,:-2])
    a=logits[:,-1:].argmax(-1)
    logits,state=stream(m,a,state)
    p=torch.cat((a,logits[:,-1:].argmax(-1)),1)
    return float((p==z[:,-2:]).all(-1).float().mean())

def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        for adaptive in (False,True):
            torch.manual_seed(seed)
            m=ScaledLM(32,2,adaptive)
            opt=torch.optim.AdamW(m.parameters(),lr=.002)
            g=torch.Generator().manual_seed(seed+100)
            for step in range(1,301):
                z=batch(g,8,4,1+step%2,"permutation")
                y=m(z[:,:-1])[0][:,-2:]
                loss=torch.nn.functional.cross_entropy(y.flatten(0,1),z[:,-2:].reshape(-1))
                opt.zero_grad();loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
            m.eval()
            for family in ("permutation","functional","cycle"):
                for n in (4,8,16):
                    for depth in (1,2,4):
                        z=batch(torch.Generator().manual_seed(999),64,n,depth,family)
                        print({"seed": seed,"adaptive": adaptive,"family": family,"n": n,"depth": depth,"free_exact": evaluate(m,z)},flush=True)
if __name__=="__main__":main()
