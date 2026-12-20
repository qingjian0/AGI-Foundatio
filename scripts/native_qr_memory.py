"""Block QR square-root information memory reference."""
import torch


def update(r,z,k,v):
    q,rnew=torch.linalg.qr(torch.cat((r,k),0),mode="reduced")
    return rnew,q.T@torch.cat((z,v),0)

def smoke():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        torch.manual_seed(seed)
        for d in (16,32,64):
            k=torch.randn(1024,d,dtype=torch.float64)
            k[:,1]=k[:,0]+1e-4*k[:,1]
            v=torch.randn_like(k)
            eye=torch.eye(d,dtype=k.dtype)
            ref=torch.linalg.lstsq(torch.cat((.01*eye,k)),torch.cat((torch.zeros_like(eye),v))).solution
            for block in (1,16,64):
                r=.01*eye
                z=torch.zeros_like(eye)
                for a,b in zip(k.split(block),v.split(block)):
                    r,z=update(r,z,a,b)
                s=torch.linalg.solve_triangular(r,z,upper=True)
                torch.testing.assert_close(s,ref,atol=1e-6,rtol=1e-6)
                print({"seed": seed,"d": d,"block": block,"error": float((s-ref).abs().max())},flush=True)
if __name__=="__main__": smoke()
