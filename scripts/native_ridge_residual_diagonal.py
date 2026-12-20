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
            torch.eye(64,dtype=k.dtype)
            for rank in (4,8,16,32):
                B=torch.zeros(rank,64,dtype=k.dtype)
                diag=torch.zeros(64,dtype=k.dtype)
                delta=0.
                for row in k:
                    A=torch.cat((B,row[None]),0)
                    _,s,V=torch.linalg.svd(A,full_matrices=False)
                    loss=s[rank].square()
                    delta+=float(loss)
                    B=(s[:rank].square()-loss).clamp_min(0).sqrt()[:,None]*V[:rank]
                    diag+=A.square().sum(0)-B.square().sum(0)
                torch.testing.assert_close(diag,(C-B.T@B).diag(),atol=1e-8,rtol=1e-8)
                for mode in ("isotropic","diagonal","blend"):
                    D=torch.full_like(diag,delta/2) if mode=="isotropic" else diag if mode=="diagonal" else .5*diag+delta/4
                    D=D.clamp_min(0)+.1
                    Z=B/D
                    W=F/D[:,None]-Z.T@torch.linalg.solve(torch.eye(rank,dtype=k.dtype)+Z@B.T,Z@F)
                    torch.testing.assert_close(W,torch.linalg.solve(B.T@B+torch.diag(D),F),atol=1e-8,rtol=1e-8)
                    print({"seed": seed,"latent": latent,"rank": rank,"mode": mode,"mse": float((q@(W-truth)).square().mean()),"state_elements": rank*64+1024+65},flush=True)
if __name__=="__main__":main()
