import torch
from torch.autograd import Function


class Solve(Function):
    @staticmethod
    def forward(ctx,L,R):
        E=torch.linalg.solve_triangular(L,R,upper=False,unitriangular=True)
        ctx.save_for_backward(L,E)
        return E
    @staticmethod
    def backward(ctx,G):
        L,E=ctx.saved_tensors
        H=torch.linalg.solve_triangular(L.transpose(-1,-2),G,upper=True,unitriangular=True)
        return -torch.tril(H@E.transpose(-1,-2),diagonal=-1),H

def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        torch.manual_seed(seed)
        for c in (8,32,64):
            for d in (16,64):
                k=torch.nn.functional.normalize(torch.randn(2,c,d,dtype=torch.float64),dim=-1)
                b=torch.rand(2,c,1,dtype=k.dtype)
                L=(torch.eye(c,dtype=k.dtype)+torch.tril(b*(k@k.transpose(-1,-2)),-1)).requires_grad_()
                R=torch.randn(2,c,d,dtype=k.dtype,requires_grad=True)
                G=torch.randn_like(R)
                ref=torch.linalg.solve_triangular(L,R,upper=False,unitriangular=True)
                out=Solve.apply(L,R)
                rg=torch.autograd.grad(ref,(L,R),G)
                ag=torch.autograd.grad(out,(L,R),G)
                torch.testing.assert_close(out,ref,atol=1e-9,rtol=1e-9)
                for x,y in zip(ag,rg):torch.testing.assert_close(x,y,atol=1e-9,rtol=1e-9)
                print({"seed": seed,"chunk": c,"dimension": d,"passed": True},flush=True)
if __name__=="__main__":main()
