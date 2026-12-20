import torch
from torch.nn.functional import normalize


def gain(b,k,alpha=.1):
    eye=torch.eye(b.size(0),dtype=b.dtype,device=b.device)
    u=(k-b.T@torch.linalg.solve(alpha*eye+b@b.T,b@k))/alpha
    return u/(1+k@u)
def compress(b,k):
    _,s,v=torch.linalg.svd(torch.cat((b,k[None])),full_matrices=False)
    return (s[:-1].square()-s[-1].square()).clamp_min(0).sqrt()[:,None]*v[:-1]
def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        torch.manual_seed(seed)
        for d in (32,64):
            for n in (64,256):
                k=normalize(torch.randn(n,d,dtype=torch.float64),dim=-1)
                v=normalize(torch.randn_like(k),dim=-1)
                for m in (0,4,8,16,d):
                    s=torch.zeros(d,d,dtype=k.dtype)
                    p=torch.eye(d,dtype=k.dtype)*10
                    b=torch.zeros(m,d,dtype=k.dtype)
                    for x,y in zip(k,v):
                        if m==0: g=x
                        elif m==d:
                            u=p@x
                            g=u/(1+x@u)
                            p=p-g[:,None]*u[None,:]
                        else:
                            g=gain(b,x)
                            ref=torch.linalg.solve(.1*torch.eye(d,dtype=k.dtype)+b.T@b,x)
                            torch.testing.assert_close(g,ref/(1+x@ref),atol=1e-9,rtol=1e-9)
                            b=compress(b,x)
                        s=s+g[:,None]*(y-x@s)[None,:]
                    pred=k@s
                    print({"seed": seed,"d": d,"n": n,"rank": m,"accuracy": float(((normalize(pred,dim=-1)@v.T).argmax(-1)==torch.arange(n)).double().mean()),"mse": float((pred-v).square().mean())},flush=True)
if __name__=="__main__": main()
