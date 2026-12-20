import torch


def compose(A,Z,g,s):
    for j in range(A.shape[1]):
        w=g[:,j,None,None]
        s=s+w*(A[:,j]@s+Z[:,j]-s)
    return s

def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        torch.manual_seed(seed)
        for n in (4,16,64):
            b,d=2,16
            k=torch.nn.functional.normalize(torch.randn(b,n,d),dim=-1)
            A=torch.eye(d)-.5*k[...,None]*k[...,None,:]
            Z=k[...,None]*torch.randn(b,n,1,d)
            s=torch.randn(b,d,d)
            q=torch.randn(b,d,requires_grad=True)
            g=(k*q[:,None]).sum(-1).sigmoid()
            out=compose(A,Z,g,s)
            full=compose(A,Z,torch.ones_like(g),s)
            ref=s
            for j in range(n):ref=A[:,j]@ref+Z[:,j]
            torch.testing.assert_close(full,ref,atol=2e-5,rtol=2e-5)
            torch.testing.assert_close(compose(A,Z,torch.zeros_like(g),s),s)
            torch.testing.assert_close(compose(A,Z,g,s),compose(A[:,n//2:],Z[:,n//2:],g[:,n//2:],compose(A[:,:n//2],Z[:,:n//2],g[:,:n//2],s)))
            grad=torch.autograd.grad(out.square().mean(),q)[0]
            assert torch.isfinite(grad).all()
            print({"seed": seed,"chunks": n,"gradient_norm": float(grad.norm())},flush=True)
if __name__=="__main__":main()
