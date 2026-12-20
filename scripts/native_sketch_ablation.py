import torch
from torch.nn.functional import normalize


def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        for latent in (4,16,64):
            g=torch.Generator().manual_seed(seed)
            basis=torch.linalg.qr(torch.randn(64,latent,generator=g,dtype=torch.float64)).Q
            def sample(n):
                return normalize(torch.randn(n,latent,generator=g,dtype=torch.float64)@basis.T+.03*torch.randn(n,64,generator=g,dtype=torch.float64),dim=-1)  # noqa: B023
            k,q=sample(256),sample(128)
            teacher=torch.randn(64,16,generator=g,dtype=k.dtype)
            v=k@teacher+.1*torch.randn(256,16,generator=g,dtype=k.dtype)
            target=q@teacher
            C=k.T@k; F=k.T@v; I=torch.eye(64,dtype=k.dtype)
            exact=torch.linalg.solve(C+.1*I,F)
            for rank in (4,8,16,32,64):
                for mode in ("truncate","fd"):
                    B=torch.zeros(rank,64,dtype=k.dtype); delta=0.
                    for row in k:
                        _,s,V=torch.linalg.svd(torch.cat((B,row[None])),full_matrices=False)
                        loss=s[rank].square() if rank<len(s) else s.new_zeros(())
                        delta+=float(loss)
                        B=((s[:rank].square()-loss).clamp_min(0).sqrt() if mode=="fd" else s[:rank])[:,None]*V[:rank]
                    for correction in (False,True):
                        alpha=.1+(delta/2 if correction else 0.)
                        W=(F-B.T@torch.linalg.solve(alpha*torch.eye(rank,dtype=k.dtype)+B@B.T,B@F))/alpha
                        error=float((q@(W-exact)).square().mean())
                        mse=float((q@W-target).square().mean())
                        bound=delta/(.2 if correction else .1)*float(W.norm())
                        assert float((W-exact).norm())<=bound+1e-8
                        print({"seed": seed,"latent": latent,"rank": rank,"mode": mode,"correction": int(correction),"heldout_error": error,"teacher_mse": mse,"exact_mse": float((q@exact-target).square().mean())},flush=True)
if __name__=="__main__":main()
