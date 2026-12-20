import torch
from torch.nn.functional import normalize


def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        for rho in (.5,.9,.98):
            g=torch.Generator().manual_seed(seed)
            a=normalize(torch.randn(32,32,generator=g),dim=-1)
            z=torch.randn(32,32,generator=g)
            z=normalize(z-(z*a).sum(-1,keepdim=True)*a,dim=-1)
            b=rho*a+(1-rho*rho)**.5*z
            v,w=[torch.randn(32,32,generator=g) for _ in range(2)]
            for rank in (0,1,2,4,8,32):
                s=torch.zeros(32,32,32)
                B=torch.zeros(32,rank,32)
                for i in range(66):
                    k,y=(a,v) if i in (0,65) else (b,w)
                    if rank:
                        rhs=B@k[:,:,None]
                        eye=torch.eye(rank)
                        u=k-(B.transpose(-1,-2)@torch.linalg.solve(eye+B@B.transpose(-1,-2),rhs)).squeeze(-1)
                    else:u=k
                    e=y-(k[:,None]@s).squeeze(1)
                    s=s+(u/((u*k).sum(-1,keepdim=True)+.01))[:,:,None]*e[:,None,:]
                    if rank:
                        _,sv,vh=torch.linalg.svd(torch.cat((B,k[:,None]*10),1),full_matrices=False)
                        B=sv[:,:rank,None]*vh[:,:rank]
                    if i in (64,65):
                        print({"seed": seed,"rho": rho,"rank": rank,"step": i,"target_mse": float(((a[:,None]@s).squeeze(1)-v).square().mean()),"distractor_mse": float(((b[:,None]@s).squeeze(1)-w).square().mean()),"state_elements": 1024+32*rank},flush=True)
if __name__=="__main__":main()
