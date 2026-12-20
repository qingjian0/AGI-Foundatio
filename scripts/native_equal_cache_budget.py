import torch
from torch.nn.functional import normalize


def main():
    torch.set_num_threads(1)
    for seed in (17,29,43):
        torch.manual_seed(seed)
        d=64;n=256;budget=8192
        k=normalize(torch.randn(n,d,dtype=torch.float64),dim=-1)
        v=normalize(torch.randn_like(k),dim=-1)
        ids=torch.cat((torch.arange(n),torch.randint(n,(1024,))))
        vals=torch.cat((v,normalize(torch.randn(1024,d,dtype=k.dtype),dim=-1)))
        for r in (0,16,32,48,64):
            cap=(budget-r*r-r*d)//(2*d+2)
            p=torch.eye(r,dtype=k.dtype)*10
            s=torch.zeros(r,d,dtype=k.dtype)
            cache={}
            target=v.clone()
            for i,y in zip(ids.tolist(),vals):
                x=k[i];a=x[:r]
                u=p@a
                if i in cache:
                    s+=u[:,None]*(y-cache.pop(i))[None,:]
                else:
                    q=a@u
                    s+=u[:,None]*(y-a@s)[None,:]/(1+q)
                    p-=u[:,None]*u[None,:]/(1+q)
                if cap:
                    cache[i]=y.clone()
                    if len(cache)>cap:del cache[next(iter(cache))]
                target[i]=y
            pred=k[:,:r]@s
            for i,y in cache.items():pred[i]=y
            ok=(normalize(pred,dim=-1)@target.T).argmax(-1)==torch.arange(n)
            print({'seed': seed,'rank': r,'cap': cap,'accuracy': float(ok.double().mean()),'budget': r*r+r*d+cap*(2*d+2)},flush=True)
if __name__=='__main__':main()
