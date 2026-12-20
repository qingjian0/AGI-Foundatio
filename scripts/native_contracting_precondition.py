import torch
from torch.nn.functional import normalize


def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        torch.manual_seed(seed)
        for d in (32,64):
            k=normalize(torch.randn(512,d,dtype=torch.float64)*torch.logspace(-2,0,d),dim=-1)
            k[256:]=k[256:].flip(-1)
            v=normalize(torch.randn_like(k),dim=-1)
            for mode in ('delta','diag','hyper','hyper_forget'):
                s=torch.zeros(d,d,dtype=k.dtype)
                c=torch.ones(d,dtype=k.dtype)
                errors=[]
                for x,y in zip(k,v):
                    e=y-x@s
                    if mode=='delta': u=x
                    elif mode=='diag':
                        c=.99*c+.01*x.square()
                        u=x/c.sqrt()
                    else:
                        if mode=='hyper_forget': c=.99*c+.01
                        c=(c+.5*(1-.5*(c*x.square()).sum())*x.square()).clamp(.01,100)
                        u=c*x
                    u=u/(x@u).clamp_min(1e-12)
                    s=s+.8*u[:,None]*e[None,:]
                    torch.testing.assert_close(y-x@s,.2*e,atol=1e-9,rtol=1e-8)
                    errors.append(float(e.square().sum()))
                for start,end in ((0,256),(256,512)):
                    acc=(normalize(k[start:end]@s,dim=-1)@v.T).argmax(-1).eq(torch.arange(start,end)).double().mean()
                    print({'seed': seed,'d': d,'mode': mode,'start': start,'accuracy': float(acc),'pre_error': sum(errors[start:end])/(end-start)},flush=True)
if __name__=='__main__':main()
