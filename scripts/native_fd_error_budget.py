import torch
from native_sketch_memory import compress


def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        torch.manual_seed(seed)
        for d in (32,64):
            for rank in (4,16,d):
                k=torch.randn(256,rank,dtype=torch.float64)@torch.randn(rank,d,dtype=torch.float64)
                k=torch.nn.functional.normalize(k,dim=-1)
                v=torch.randn_like(k)
                a=k.T@k
                z=k.T@v
                eye=torch.eye(d,dtype=k.dtype)
                ref=torch.linalg.solve(a+.1*eye,z)
                for m in (4,8,16):
                    b=torch.zeros(m,d,dtype=k.dtype)
                    for x in k: b=compress(b,x)
                    c=b.T@b
                    e=torch.linalg.eigvalsh(a-c)
                    delta=(a.trace()-c.trace())/(m+1)
                    assert e.min()>-1e-8 and e.max()<=delta+1e-8
                    for correction in (0.,.5,1.):
                        s=torch.linalg.solve(c+(.1+correction*delta)*eye,z)
                        print({"seed": seed,"d": d,"rank": rank,"m": m,"correction": correction,"bound": float(delta),"error": float((s-ref).norm()/ref.norm())},flush=True)
if __name__=="__main__": main()
