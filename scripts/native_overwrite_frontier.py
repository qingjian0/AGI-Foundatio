import torch
from torch.nn.functional import normalize


def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        torch.manual_seed(seed)
        for d in (32,64):
            for n in (128,256):
                k=normalize(torch.randn(n,d,dtype=torch.float64),dim=-1)
                v=normalize(torch.randn_like(k),dim=-1)
                new=normalize(torch.randn_like(v[:n//4]),dim=-1)
                target=torch.cat((new,v[n//4:]))
                for alpha in (0.,.01,.03,.1,.3,1.):
                    p=torch.eye(d,dtype=k.dtype)*10
                    s=torch.zeros_like(p)
                    for x,y in zip(torch.cat((k,k[:n//4])),torch.cat((v,new))):
                        u=p@x
                        den=x@u
                        s=s+(u/(alpha+den))[:,None]*(y-x@s)[None,:]
                        p=p-u[:,None]*u[None,:]/(1+den)
                    pred=k@s
                    acc=(normalize(pred,dim=-1)@target.T).argmax(-1).eq(torch.arange(n))
                    latest=float(acc[:n//4].double().mean())
                    retained=float(acc[n//4:].double().mean())
                    print({'seed': seed,'d': d,'n': n,'alpha': alpha,'latest': latest,'retained': retained,'harmonic': 2*latest*retained/max(1e-12,latest+retained)},flush=True)
if __name__=='__main__':main()
