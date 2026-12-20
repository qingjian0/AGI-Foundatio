import time

import torch
from torch.nn.functional import normalize


def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        for latent in (4,16,64):
            g=torch.Generator().manual_seed(seed)
            basis=torch.linalg.qr(torch.randn(64,latent,generator=g,dtype=torch.float64)).Q
            k=normalize(torch.randn(256,latent,generator=g,dtype=torch.float64)@basis.T+.03*torch.randn(256,64,generator=g,dtype=torch.float64),dim=-1)
            v=torch.randn(256,16,generator=g,dtype=torch.float64)
            eye=torch.eye(64,dtype=k.dtype)
            C=k.T@k
            cross=k.T@v
            reg=.1
            exact=torch.linalg.solve(C+reg*eye,cross)
            for rank in (4,8,16,32,64):
                for mode in ("truncate","fd"):
                    B=torch.zeros(rank,64,dtype=k.dtype)
                    delta=0.
                    start=time.perf_counter()
                    for row in k:
                        _,s,V=torch.linalg.svd(torch.cat((B,row[None]),0),full_matrices=False)
                        loss=s[rank].square() if rank<len(s) else s.new_zeros(())
                        if mode=="fd":
                            delta+=float(loss)
                            B=(s[:rank].square()-loss).clamp_min(0).sqrt()[:,None]*V[:rank]
                        else:B=s[:rank,None]*V[:rank]
                    E=C-B.T@B
                    eig=torch.linalg.eigvalsh(E)
                    if mode=="fd":
                        assert eig.min()>-1e-8 and eig.max()<=delta+1e-8
                    alpha=reg+(delta/2 if mode=="fd" else 0)
                    W=(cross-B.T@torch.linalg.solve(alpha*torch.eye(rank,dtype=k.dtype)+B@B.T,B@cross))/alpha
                    print({"seed": seed,"latent": latent,"rank": rank,"mode": mode,"spectral_error": float(eig.abs().max()),"prediction_error": float((k@(W-exact)).square().mean()),"ridge_error": float((W-exact).norm()/exact.norm()),"state_elements": rank*64+64*16+1,"seconds": time.perf_counter()-start},flush=True)
if __name__=="__main__":main()
