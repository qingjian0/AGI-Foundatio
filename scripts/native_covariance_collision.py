import torch
from torch.nn.functional import normalize


def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        for rho in (.5,.9,.98):
            g=torch.Generator().manual_seed(seed)
            k=normalize(torch.randn(64,64,generator=g),dim=-1)
            z=torch.randn(64,64,generator=g)
            z=normalize(z-(z*k).sum(-1,keepdim=True)*k,dim=-1)
            other=rho*k+(1-rho*rho)**.5*z
            v=torch.randn(64,32,generator=g)
            w=torch.randn(64,32,generator=g)
            for mode in ("delta","diagonal","dense"):
                d=32 if mode=="dense" else 64
                a=normalize(k[:,:d],dim=-1)
                b=normalize(other[:,:d],dim=-1)
                s=torch.zeros(64,d,32)
                p=torch.eye(d).expand(64,d,d).clone() if mode=="dense" else torch.ones(64,d)
                for i in range(66):
                    q,y=(a,v) if i in (0,65) else (b,w)
                    err=y-(q[:,None]@s).squeeze(1)
                    if mode=="delta":u=q
                    else:
                        u=(p@q[:,:,None]).squeeze(-1) if mode=="dense" else p*q
                        den=(u*q).sum(-1,keepdim=True)+.01
                        if mode=="dense":p=p-u[:,:,None]*u[:,None,:]/den[:,:,None]
                        else:p=(p-u.square()/den).clamp_min(1e-8)
                        u=u/den
                    s=s+u[:,:,None]*err[:,None,:]
                    if i in (1,8,32,64,65):
                        ea=((a[:,None]@s).squeeze(1)-v).square().mean()
                        eb=((b[:,None]@s).squeeze(1)-w).square().mean()
                        print({"seed": seed,"rho": rho,"mode": mode,"step": i,"target_mse": float(ea),"distractor_mse": float(eb),"state_elements": d*32+(d*d if mode=="dense" else d if mode=="diagonal" else 0)},flush=True)
if __name__=="__main__":main()
