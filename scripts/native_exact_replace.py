import torch
from torch.nn.functional import normalize


def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        torch.manual_seed(seed)
        for d in (32,64,128):
            for n in (64,128,256):
                k=normalize(torch.randn(n,d,dtype=torch.float64),dim=-1)
                v=normalize(torch.randn_like(k),dim=-1)
                a=k.T@k+.1*torch.eye(d,dtype=k.dtype)
                p=torch.linalg.inv(a)
                s=p@k.T@v
                c=s.clone();q=p.clone();target=v.clone()
                for i in torch.randint(n,(n//2,)):
                    x=k[i];y=normalize(torch.randn_like(x),dim=0)
                    s=s+(p@x)[:,None]*(y-target[i])[None,:]
                    target[i]=y
                    u=q@x
                    c=c+(u/(1+x@u))[:,None]*(y-x@c)[None,:]
                    q=q-u[:,None]*u[None,:]/(1+x@u)
                torch.testing.assert_close(s,torch.linalg.solve(a,k.T@target),atol=1e-9,rtol=1e-8)
                changed=(target!=v).any(-1)
                for mode,m in [('replace',s),('append',c)]:
                    pred=k@m
                    ok=(normalize(pred,dim=-1)@target.T).argmax(-1)==torch.arange(n)
                    print({'seed': seed,'d': d,'n': n,'mode': mode,'latest': float(ok[changed].double().mean()),'retained': float(ok[~changed].double().mean()),'mse': float((pred-target).square().mean())},flush=True)
if __name__=='__main__':main()
