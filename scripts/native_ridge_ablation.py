import torch
from torch.nn.functional import normalize


def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        for latent in (4,16,64):
            g=torch.Generator().manual_seed(seed)
            basis=torch.linalg.qr(torch.randn(64,latent,generator=g,dtype=torch.float64)).Q
            k,q=[normalize(torch.randn(n,latent,generator=g,dtype=torch.float64)@basis.T+.03*torch.randn(n,64,generator=g,dtype=torch.float64),dim=-1) for n in (256,128)]
            truth=torch.randn(64,16,generator=g,dtype=k.dtype)
            v=k@truth+.1*torch.randn(256,16,generator=g,dtype=k.dtype)
            C,F=k.T@k,k.T@v
            I=torch.eye(64,dtype=k.dtype)
            exact=torch.linalg.solve(C+.1*I,F)
            for rank in (4,8,16,32):
                for mode in ("truncate","fd"):
                    B=torch.zeros(rank,64,dtype=k.dtype)
                    delta=0.
                    for row in k:
                        _,s,V=torch.linalg.svd(torch.cat((B,row[None]),0),full_matrices=False)
                        loss=s[rank].square()
                        delta+=float(loss)
                        B=(s[:rank].square()-(loss if mode=="fd" else 0)).clamp_min(0).sqrt()[:,None]*V[:rank]
                    E=C-B.T@B
                    assert torch.linalg.eigvalsh(E).min()>-1e-8
                    assert torch.linalg.eigvalsh(E).max()<=delta+1e-8
                    for correction in (0.,.5,1.):
                        W=torch.linalg.solve(B.T@B+(.1+correction*delta)*I,F)
                        print({"seed": seed,"latent": latent,"rank": rank,"mode": mode,"correction": correction,"heldout_mse": float((q@(W-truth)).square().mean()),"reference_mse": float((q@(exact-truth)).square().mean()),"approximation_mse": float((q@(W-exact)).square().mean())},flush=True)
if __name__=="__main__":main()
