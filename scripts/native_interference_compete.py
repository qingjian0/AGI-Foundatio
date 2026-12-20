import torch
from torch.nn.functional import normalize


def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        torch.manual_seed(seed)
        for d in (32,64):
            for n in (32,128,256):
                k=normalize(torch.randn(n,d,dtype=torch.float64),dim=-1)
                v=normalize(torch.randn(n,d,dtype=k.dtype),dim=-1)
                new=normalize(torch.randn_like(v[:n//4]),dim=-1)
                for b in (1,8,d):
                    for mode in ('normalized','ridge'):
                        p=torch.eye(b,dtype=k.dtype).repeat(d//b,1,1)*10
                        s=torch.zeros(d,d,dtype=k.dtype)
                        for x,y in zip(torch.cat((k,k[:n//4])),torch.cat((v,new))):
                            a=x.reshape(-1,b)
                            u=(p@a[...,None]).squeeze(-1)
                            den=(a*u).sum()
                            g=u.flatten()/(den if mode=='normalized' else 1+den)
                            s=s+g[:,None]*(y-x@s)[None,:]
                            p=p-u[:,:,None]*u[:,None,:]/(1+(a*u).sum(-1))[:,None,None]
                        target=torch.cat((new,v[n//4:]))
                        pred=k@s
                        acc=(normalize(pred,dim=-1)@target.T).argmax(-1).eq(torch.arange(n))
                        print({'seed': seed,'d': d,'n': n,'block': b,'mode': mode,'latest': float(acc[:n//4].double().mean()),'retained': float(acc[n//4:].double().mean()),'mse': float((pred-target).square().mean()),'state': d*d+d*b},flush=True)
if __name__=='__main__':main()
